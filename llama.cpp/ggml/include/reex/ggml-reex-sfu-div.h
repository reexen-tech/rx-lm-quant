#pragma once

// 基于 DSP SFU 倒数初值实现正确舍入的 FP32 除法。
//
// 这是 CPU 数值模型和 CUDA kernel 共用的硬件对齐算术核心。有限数路径不执行原生
// 浮点除法：先把两个操作数归一化到尾数域，使用 DSP SFU 产生倒数初值，再执行一次
// Newton-Raphson 补偿，最后通过整数精确中点比较选择 RN（nearest-even）结果。
//
// 下列舍入点属于算法数值协议，硬件实现不能在不重新验证误差界的情况下改变：
//   1. NR1 的两次 FMA 均按 FP32 RN 只舍入一次；
//   2. 商候选使用 FP32 MUL.RN；
//   3. 指数恢复使用整数 RNE pack，不依赖可能开启 FTZ 的浮点缩放；
//   4. 最终只允许在候选及其一个相邻 FP32 值之间进行精确选择。

#include "ggml-reex-sfu-lut.h"

#include <cstdint>

#if !defined(__CUDA_ARCH__)
#include <cmath>
#endif

#if defined(__CUDACC__)
#define GGML_REEX_SFU_DIV_FN static __device__ __forceinline__
#else
#define GGML_REEX_SFU_DIV_FN static inline
#endif

struct ggml_reex_sfu_div_dyadic {
    // magnitude = significand * 2^exponent；只表示非负有限 FP32 数。
    uint32_t significand;
    int exponent;
};

// 显式指定 FP32 FMA.RN，避免 CUDA 编译选项把表达式拆分或改变中间舍入。
GGML_REEX_SFU_DIV_FN float ggml_reex_sfu_div_fma_rn(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    float result;
    asm("fma.rn.f32 %0, %1, %2, %3;"
        : "=f"(result) : "f"(a), "f"(b), "f"(c));
    return result;
#else
    return std::fma(a, b, c);
#endif
}

// 显式指定 FP32 MUL.RN。该次舍入产生 exact-select 使用的商候选。
GGML_REEX_SFU_DIV_FN float ggml_reex_sfu_div_mul_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
    float result;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
#else
    volatile float lhs = a;
    volatile float rhs = b;
    volatile float result = lhs * rhs;
    return result;
#endif
}

// 将非零有限 FP32 幅值拆成 mantissa * 2^exponent，其中 mantissa 位于 [1, 2)。
// normal 只需补隐含位；subnormal 通过 CLZ 左移到相同尾数域，并同步修正指数。
GGML_REEX_SFU_DIV_FN void ggml_reex_sfu_div_normalize(
        uint32_t magnitude_bits, float * mantissa, int * exponent) {
    const uint32_t exponent_bits = (magnitude_bits >> 23) & 0xffU;
    uint32_t fraction_bits = magnitude_bits & 0x007fffffU;
    if (exponent_bits != 0) {
        *mantissa = ggml_reex_sfu_bits_to_f32(0x3f800000U | fraction_bits);
        *exponent = (int) exponent_bits - 127;
        return;
    }

    // 此处分数一定非零。64-bit CLZ 的结果减 40，可将 bit[22:0] 中的最高有效 1
    // 移到 FP32 隐含位 bit 23 的位置。
    const int shift = ggml_reex_sfu_clz64(fraction_bits) - 40;
    fraction_bits = (fraction_bits << shift) & 0x007fffffU;
    *mantissa = ggml_reex_sfu_bits_to_f32(0x3f800000U | fraction_bits);
    *exponent = -126 - shift;
}

// 将已经按 FP32 RN 生成的正尾数 magnitude 乘以 2^exponent_delta，并重新编码为
// FP32 幅值。normal 直接重写指数；subnormal 使用 guard/halfway/LSB 执行 RNE。
// 该实现绕过浮点 ldexp，从而不受 CUDA -use_fast_math 的 FTZ 行为影响。
GGML_REEX_SFU_DIV_FN uint32_t ggml_reex_sfu_div_pack_scaled_rne(
        float magnitude, int exponent_delta) {
    const uint32_t magnitude_bits =
        ggml_reex_sfu_f32_to_bits(magnitude) & 0x7fffffffU;
    const uint32_t exponent_bits = (magnitude_bits >> 23) & 0xffU;
    if (magnitude_bits == 0 || exponent_bits == 0xffU) {
        return magnitude_bits;
    }

    const uint32_t significand =
        0x00800000U | (magnitude_bits & 0x007fffffU);
    const int scaled_exponent = (int) exponent_bits - 127 + exponent_delta;
    if (scaled_exponent > 127) {
        return 0x7f800000U;
    }
    if (scaled_exponent >= -126) {
        return ((uint32_t) (scaled_exponent + 127) << 23) |
               (significand & 0x007fffffU);
    }

    const int shift = -126 - scaled_exponent;
    if (shift > 24) {
        return 0;
    }

    uint32_t rounded = significand >> shift;
    const uint32_t remainder = significand & ((1U << shift) - 1U);
    const uint32_t halfway = 1U << (shift - 1);
    if (remainder > halfway ||
        (remainder == halfway && (rounded & 1U) != 0)) {
        ++rounded;
    }
    // rounded 等于 0x00800000 时，其位模式自然编码为最小 normal，无需单独分支。
    return rounded;
}

// 把 FP32 幅值转换为精确二进制定点数，供后续整数比较使用。
GGML_REEX_SFU_DIV_FN ggml_reex_sfu_div_dyadic
ggml_reex_sfu_div_unpack(uint32_t magnitude_bits) {
    const uint32_t exponent_bits = (magnitude_bits >> 23) & 0xffU;
    const uint32_t fraction_bits = magnitude_bits & 0x007fffffU;
    if (exponent_bits == 0) {
        return { fraction_bits, -149 };
    }
    return {
        0x00800000U | fraction_bits,
        (int) exponent_bits - 127 - 23,
    };
}

// 精确比较 lhs * 2^lhs_exponent 与 rhs * 2^rhs_exponent。
// 先比较最高有效位所在的真实指数，仅在指数相同时做有限范围左移，因此不会丢位。
GGML_REEX_SFU_DIV_FN int ggml_reex_sfu_div_compare_scaled_u64(
        uint64_t lhs, int lhs_exponent,
        uint64_t rhs, int rhs_exponent) {
    const int lhs_msb = 63 - ggml_reex_sfu_clz64(lhs);
    const int rhs_msb = 63 - ggml_reex_sfu_clz64(rhs);
    const int lhs_top = lhs_msb + lhs_exponent;
    const int rhs_top = rhs_msb + rhs_exponent;
    if (lhs_top != rhs_top) {
        return lhs_top < rhs_top ? -1 : 1;
    }

    if (lhs_exponent > rhs_exponent) {
        lhs <<= lhs_exponent - rhs_exponent;
    } else if (rhs_exponent > lhs_exponent) {
        rhs <<= rhs_exponent - lhs_exponent;
    }
    return lhs == rhs ? 0 : (lhs < rhs ? -1 : 1);
}

// 精确比较真实商 |a|/|b| 与 dyadic_significand * 2^dyadic_exponent。
// 通过交叉相乘消除除法：Sa ? Sb * Sm；Sb 最多 24 bit，Sm 最多 25 bit，
// 乘积不超过 49 bit，可由 uint64_t 无损保存。
GGML_REEX_SFU_DIV_FN int ggml_reex_sfu_div_compare_quotient_to_dyadic(
        uint32_t numerator_magnitude,
        uint32_t denominator_magnitude,
        uint64_t dyadic_significand,
        int dyadic_exponent) {
    const ggml_reex_sfu_div_dyadic numerator =
        ggml_reex_sfu_div_unpack(numerator_magnitude);
    const ggml_reex_sfu_div_dyadic denominator =
        ggml_reex_sfu_div_unpack(denominator_magnitude);
    return ggml_reex_sfu_div_compare_scaled_u64(
        numerator.significand, numerator.exponent - denominator.exponent,
        (uint64_t) denominator.significand * dyadic_significand,
        dyadic_exponent);
}

// 构造 candidate 与指定方向相邻 FP32 值之间的精确中点。
// midpoint_significand 最多 25 bit，midpoint_exponent 给出对应的二进制指数。
GGML_REEX_SFU_DIV_FN void ggml_reex_sfu_div_adjacent_midpoint(
        uint32_t candidate_bits, bool upward,
        uint64_t * midpoint_significand, int * midpoint_exponent) {
    const uint32_t exponent_bits = (candidate_bits >> 23) & 0xffU;
    if (exponent_bits == 0) {
        const uint64_t doubled =
            2ULL * (candidate_bits & 0x007fffffU);
        *midpoint_significand = upward ? doubled + 1ULL : doubled - 1ULL;
        *midpoint_exponent = -150;
        return;
    }

    const uint64_t significand =
        0x00800000ULL | (candidate_bits & 0x007fffffU);
    const int exponent = (int) exponent_bits - 127 - 23;
    if (upward || significand != 0x00800000ULL) {
        const uint64_t doubled = 2ULL * significand;
        *midpoint_significand = upward ? doubled + 1ULL : doubled - 1ULL;
        *midpoint_exponent = exponent - 1;
        return;
    }

    if (exponent_bits == 1) {
        // 最小 normal 与最大 subnormal 的间距相同。这是唯一不能套用普通 2 的幂
        // 下边界“下方 ULP 减半”规则的位置。
        *midpoint_significand = 2ULL * significand - 1ULL;
        *midpoint_exponent = exponent - 1;
        return;
    }

    *midpoint_significand = 4ULL * significand - 1ULL;
    *midpoint_exponent = exponent - 2;
}

// 使用原始 |a|、|b| 对候选执行一次精确相邻值修正。
// 前置 NR1 误差界保证 candidate 与正确 RN 结果最多相差 1 ULP，因此无需循环搜索。
GGML_REEX_SFU_DIV_FN uint32_t ggml_reex_sfu_div_correct_candidate_once(
        uint32_t numerator_magnitude,
        uint32_t denominator_magnitude,
        uint32_t candidate_bits) {
    if (candidate_bits == 0) {
        const int comparison = ggml_reex_sfu_div_compare_quotient_to_dyadic(
            numerator_magnitude, denominator_magnitude, 1, -150);
        // 精确值等于 0.5 * min-subnormal 时，ties-to-even 选择偶数编码 zero。
        return comparison > 0 ? 1U : 0U;
    }
    if (candidate_bits >= 0x7f800000U) {
        // max-finite 与 Inf 的舍入边界使用专用中点，不能对 Inf 做普通相邻位加减。
        const int comparison = ggml_reex_sfu_div_compare_quotient_to_dyadic(
            numerator_magnitude, denominator_magnitude, 0x01ffffffU, 103);
        return comparison >= 0 ? 0x7f800000U : 0x7f7fffffU;
    }

    const ggml_reex_sfu_div_dyadic candidate =
        ggml_reex_sfu_div_unpack(candidate_bits);
    const int candidate_comparison =
        ggml_reex_sfu_div_compare_quotient_to_dyadic(
            numerator_magnitude, denominator_magnitude,
            candidate.significand, candidate.exponent);
    if (candidate_comparison == 0) {
        // 真实商恰好等于候选，无需继续构造中点。
        return candidate_bits;
    }

    const bool upward = candidate_comparison > 0;
    uint64_t midpoint_significand;
    int midpoint_exponent;
    ggml_reex_sfu_div_adjacent_midpoint(
        candidate_bits, upward, &midpoint_significand, &midpoint_exponent);
    const int midpoint_comparison =
        ggml_reex_sfu_div_compare_quotient_to_dyadic(
            numerator_magnitude, denominator_magnitude,
            midpoint_significand, midpoint_exponent);
    const bool candidate_is_odd = (candidate_bits & 1U) != 0;
    // 真值落在中点另一侧时选择相邻值；真值恰好位于中点时选择最低位为偶数者。
    if (upward) {
        return midpoint_comparison > 0 ||
               (midpoint_comparison == 0 && candidate_is_odd) ?
            candidate_bits + 1U : candidate_bits;
    }
    return midpoint_comparison < 0 ||
           (midpoint_comparison == 0 && candidate_is_odd) ?
        candidate_bits - 1U : candidate_bits;
}

// 高精度除法主函数。输入和输出均为 IEEE-754 binary32 位语义；NaN 统一规范为
// canonical qNaN。有限数主路径严格按照 classify/normalize -> SFU -> NR1 ->
// MUL.RN -> RNE pack -> exact-select-once 的顺序执行。
GGML_REEX_SFU_DIV_FN float ggml_reex_sfu_div_rn_f32(
        float numerator, float denominator) {
    const uint32_t numerator_bits = ggml_reex_sfu_f32_to_bits(numerator);
    const uint32_t denominator_bits = ggml_reex_sfu_f32_to_bits(denominator);
    const uint32_t numerator_magnitude = numerator_bits & 0x7fffffffU;
    const uint32_t denominator_magnitude = denominator_bits & 0x7fffffffU;
    const uint32_t result_sign =
        (numerator_bits ^ denominator_bits) & 0x80000000U;

    // 先完成特殊值分类。特殊值不得进入 NR，否则 0、Inf 的中间运算可能生成错误 NaN。
    const bool numerator_nan = numerator_magnitude > 0x7f800000U;
    const bool denominator_nan = denominator_magnitude > 0x7f800000U;
    const bool numerator_inf = numerator_magnitude == 0x7f800000U;
    const bool denominator_inf = denominator_magnitude == 0x7f800000U;
    const bool numerator_zero = numerator_magnitude == 0;
    const bool denominator_zero = denominator_magnitude == 0;

    if (numerator_nan || denominator_nan ||
        (numerator_zero && denominator_zero) ||
        (numerator_inf && denominator_inf)) {
        return ggml_reex_sfu_bits_to_f32(0x7fc00000U);
    }
    if (numerator_inf || denominator_zero) {
        return ggml_reex_sfu_bits_to_f32(result_sign | 0x7f800000U);
    }
    if (numerator_zero || denominator_inf) {
        return ggml_reex_sfu_bits_to_f32(result_sign);
    }

    // 有限非零输入统一进入 [1, 2) 尾数域。原始指数仅在最后恢复，避免极端指数使
    // reciprocal seed 在 NR 前提前溢出、下溢或被 FTZ 清零。
    float numerator_mantissa;
    float denominator_mantissa;
    int numerator_exponent;
    int denominator_exponent;
    ggml_reex_sfu_div_normalize(
        numerator_magnitude, &numerator_mantissa, &numerator_exponent);
    ggml_reex_sfu_div_normalize(
        denominator_magnitude, &denominator_mantissa, &denominator_exponent);

    // DSP SFU 只接收归一化分母尾数。一次 NR 使用两次 FMA.RN：先计算残差，
    // 再更新倒数。当前固定 SFU 表经该步骤后可保证商候选最多偏离 1 ULP。
    const float reciprocal_seed = ggml_reex_sfu_rcpf(denominator_mantissa);
    const float residual = ggml_reex_sfu_div_fma_rn(
        -denominator_mantissa, reciprocal_seed, 1.0f);
    const float reciprocal = ggml_reex_sfu_div_fma_rn(
        reciprocal_seed, residual, reciprocal_seed);
    const float quotient_candidate = ggml_reex_sfu_div_mul_rn(
        numerator_mantissa, reciprocal);

    // 先用整数逻辑恢复指数并得到最终 FP32 格式的候选，再用原始输入精确决定是否
    // 移动到一个相邻值。最后附加 sign，保证 signed zero 和 Inf 的符号正确。
    const uint32_t packed_candidate = ggml_reex_sfu_div_pack_scaled_rne(
        quotient_candidate, numerator_exponent - denominator_exponent);
    const uint32_t corrected = ggml_reex_sfu_div_correct_candidate_once(
        numerator_magnitude, denominator_magnitude, packed_candidate);
    return ggml_reex_sfu_bits_to_f32(result_sign | corrected);
}

#undef GGML_REEX_SFU_DIV_FN
