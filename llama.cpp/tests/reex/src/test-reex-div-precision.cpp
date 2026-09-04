// REEX DIV 单算子精度实验。
//
// 这是诊断程序，不是简单的 pass/fail 一致性测试。程序会运行 production
// GGML_OP_DIV 路径以及仅供实验使用的 NR/商补偿变体，并以 host IEEE FP32 除法
// 为参考输出聚合精度指标。

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include "reex/reex_lut.h"
#include "reex/reex_div.h"
#include "reex/reex_lut_normalized.h"

#ifdef GGML_CUDA
#include "ggml-cuda.h"
#include "reex_lut_test.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct experiment_data {
    std::vector<float> numerator;
    std::vector<float> denominator;
    std::vector<float> reference;
};

struct experiment_metrics {
    long double cosine_similarity;
    long double cosine_distance;
    long double mse;
    long double mae;
    long double mean_ulp;
    uint64_t ulp_p50;
    uint64_t ulp_p90;
    uint64_t ulp_p99;
    uint64_t ulp_p999;
    uint64_t max_ulp;
    uint64_t finite_pairs;
    uint64_t finite_exact;
    uint64_t nonfinite_pairs;
    uint64_t nonfinite_matches;
    uint64_t bit_exact;
    uint64_t semantic_exact;
    uint64_t reference_normal;
    uint64_t reference_normal_exact;
    uint64_t reference_subnormal;
    uint64_t reference_subnormal_exact;
    uint64_t reference_zero;
    uint64_t reference_zero_exact;
    uint64_t reference_nonfinite;
    uint64_t reference_nonfinite_matches;
};

struct experiment_variant {
    const char * name;
    int nr_steps;
    int quotient_compensation_steps;
    bool normalized_full_range;
    enum normalized_rn_strategy {
        NORMALIZED_RN_F32,
        NORMALIZED_RN_F32X2,
        NORMALIZED_RN_F64,
        NORMALIZED_RN_EXACT_SELECT,
        NORMALIZED_RN_EXACT_SELECT_ONCE,
        PRODUCTION_INTERFACE,
    } rn_strategy;
#ifdef GGML_CUDA
    ggml_cuda_reex_div_test_mode cuda_mode;
#endif
};

static const experiment_variant experiment_variants[] = {
    { "production", 0, 0, false, experiment_variant::PRODUCTION_INTERFACE,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_PRODUCTION
#endif
    },
    { "fast",       0, 0, false, experiment_variant::NORMALIZED_RN_F32,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_FAST
#endif
    },
    { "nr1",        1, 0, false, experiment_variant::NORMALIZED_RN_F32,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_NR1
#endif
    },
    { "nr2",        2, 0, false, experiment_variant::NORMALIZED_RN_F32,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_NR2
#endif
    },
    { "nr1_qcomp",  1, 1, false, experiment_variant::NORMALIZED_RN_F32,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_NR1_QCOMP
#endif
    },
    { "nr2_qcomp",  2, 1, false, experiment_variant::NORMALIZED_RN_F32,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_NR2_QCOMP
#endif
    },
    { "norm_fast",  0, 0, true, experiment_variant::NORMALIZED_RN_F32,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_NORM_FAST
#endif
    },
    { "norm_nr1",  1, 0, true, experiment_variant::NORMALIZED_RN_F32,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_NORM_NR1
#endif
    },
    { "norm_nr1_qcomp",  1, 1, true, experiment_variant::NORMALIZED_RN_F32,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP
#endif
    },
    { "norm_nr1_qcomp2",  1, 2, true, experiment_variant::NORMALIZED_RN_F32,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP2
#endif
    },
    { "norm_nr2_qcomp",  2, 1, true, experiment_variant::NORMALIZED_RN_F32,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_NORM_NR2_QCOMP
#endif
    },
    { "norm_nr1_qcomp_f32x2", 1, 1, true, experiment_variant::NORMALIZED_RN_F32X2,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP_F32X2
#endif
    },
    { "norm_nr1_qcomp_f64", 1, 1, true, experiment_variant::NORMALIZED_RN_F64,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP_F64
#endif
    },
    { "norm_nr1_exact", 1, 0, true, experiment_variant::NORMALIZED_RN_EXACT_SELECT,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_NORM_NR1_EXACT
#endif
    },
    { "norm_nr1_qcomp_exact", 1, 1, true, experiment_variant::NORMALIZED_RN_EXACT_SELECT,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP_EXACT
#endif
    },
    { "norm_nr1_exact1", 1, 0, true, experiment_variant::NORMALIZED_RN_EXACT_SELECT_ONCE,
#ifdef GGML_CUDA
      GGML_CUDA_REEX_DIV_TEST_NORM_NR1_EXACT_ONCE
#endif
    },
};

static uint64_t splitmix64(uint64_t & state) {
    uint64_t value = (state += 0x9e3779b97f4a7c15ULL);
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

static float f32_from_bits(uint32_t bits) {
    float value;
    static_assert(sizeof(value) == sizeof(bits), "unexpected float width");
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint32_t f32_bits(float value) {
    uint32_t bits;
    static_assert(sizeof(value) == sizeof(bits), "unexpected float width");
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static uint64_t f64_bits(double value) {
    uint64_t bits;
    static_assert(sizeof(value) == sizeof(bits), "unexpected double width");
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static uint32_t ordered_f32_bits(float value) {
    const uint32_t bits = f32_bits(value);
    return (bits & 0x80000000U) != 0 ? ~bits : bits | 0x80000000U;
}

static uint64_t ulp_distance(float lhs, float rhs) {
    const uint32_t lhs_ordered = ordered_f32_bits(lhs);
    const uint32_t rhs_ordered = ordered_f32_bits(rhs);
    return lhs_ordered >= rhs_ordered ?
        (uint64_t) lhs_ordered - rhs_ordered :
        (uint64_t) rhs_ordered - lhs_ordered;
}

static float ieee_f32_div(float numerator, float denominator) {
    // volatile 强制 host 实际执行一次 FP32 除法，避免编译器将参考路径折叠为
    // reciprocal 乘法或在编译期直接求值。
    volatile float lhs = numerator;
    volatile float rhs = denominator;
    return lhs / rhs;
}

static experiment_data make_normalized_data(size_t count) {
    experiment_data data;
    data.numerator.resize(count);
    data.denominator.resize(count);
    data.reference.resize(count);

    uint64_t random_state = 0x6a09e667f3bcc909ULL;
    for (size_t index = 0; index < count; ++index) {
        // [1, 2) 内的正归一化数，用于隔离尾数/LUT 误差，并让 Cosine、MSE、MAE
        // 保持在容易解释的数值尺度。
        const uint32_t numerator_bits =
            0x3f800000U | (uint32_t) (splitmix64(random_state) & 0x007fffffU);
        const uint32_t denominator_bits =
            0x3f800000U | (uint32_t) (splitmix64(random_state) & 0x007fffffU);
        data.numerator[index] = f32_from_bits(numerator_bits);
        data.denominator[index] = f32_from_bits(denominator_bits);
        data.reference[index] = ieee_f32_div(data.numerator[index], data.denominator[index]);
    }

    // 每轮都保留一个已知对双重舍入敏感的样例。
    if (count > 0) {
        data.numerator[0] = 10.0f;
        data.denominator[0] = 3.0f;
        data.reference[0] = ieee_f32_div(data.numerator[0], data.denominator[0]);
    }
    return data;
}

static float make_random_normal(uint64_t & random_state) {
    const uint64_t random = splitmix64(random_state);
    const uint32_t sign = (uint32_t) (random >> 32) & 0x80000000U;
    const uint32_t exponent = 1U + (uint32_t) ((random >> 23) % 254U);
    const uint32_t mantissa = (uint32_t) random & 0x007fffffU;
    return f32_from_bits(sign | (exponent << 23) | mantissa);
}

static float make_random_normal_with_exponent(uint64_t & random_state, int exponent) {
    const uint64_t random = splitmix64(random_state);
    const uint32_t sign = (uint32_t) (random >> 32) & 0x80000000U;
    const uint32_t exponent_bits = (uint32_t) (exponent + 127);
    const uint32_t mantissa = (uint32_t) random & 0x007fffffU;
    return f32_from_bits(sign | (exponent_bits << 23) | mantissa);
}

static experiment_data make_safe_wide_data(size_t count) {
    experiment_data data;
    data.numerator.resize(count);
    data.denominator.resize(count);
    data.reference.resize(count);

    uint64_t random_state = 0x3c6ef372fe94f82bULL;
    for (size_t index = 0; index < count; ++index) {
        const uint64_t exponents = splitmix64(random_state);
        const int denominator_exponent = (int) (exponents % 121U) - 60;
        const int quotient_exponent = (int) ((exponents >> 16) % 121U) - 60;
        const int numerator_exponent = denominator_exponent + quotient_exponent;

        // 输入、倒数中间值和参考商均保持 normal 且有限；符号、尾数和宽指数范围仍然
        // 随机变化，从而在不混入 overflow/underflow 策略的情况下验证指数恢复。
        data.numerator[index] =
            make_random_normal_with_exponent(random_state, numerator_exponent);
        data.denominator[index] =
            make_random_normal_with_exponent(random_state, denominator_exponent);
        data.reference[index] = ieee_f32_div(data.numerator[index], data.denominator[index]);
    }
    return data;
}

static experiment_data make_wide_normal_data(size_t count) {
    experiment_data data;
    data.numerator.resize(count);
    data.denominator.resize(count);
    data.reference.resize(count);

    uint64_t random_state = 0xbb67ae8584caa73bULL;
    for (size_t index = 0; index < count; ++index) {
        // 独立采样符号、全部 254 种 normal 指数编码和完整尾数。IEEE 参考商允许为
        // normal、subnormal、zero 或 Inf，以便主动覆盖完整范围边界。
        data.numerator[index] = make_random_normal(random_state);
        data.denominator[index] = make_random_normal(random_state);
        data.reference[index] = ieee_f32_div(data.numerator[index], data.denominator[index]);
    }
    return data;
}

static experiment_data make_quotient_exponent_focus_data(
        size_t count, int minimum_delta, int maximum_delta,
        uint64_t random_seed) {
    experiment_data data;
    data.numerator.resize(count);
    data.denominator.resize(count);
    data.reference.resize(count);

    uint64_t random_state = random_seed;
    for (size_t index = 0; index < count; ++index) {
        const int exponent_delta = minimum_delta +
            (int) (splitmix64(random_state) %
                   (uint64_t) (maximum_delta - minimum_delta + 1));
        const int minimum_denominator_exponent =
            std::max(-126, -126 - exponent_delta);
        const int maximum_denominator_exponent =
            std::min(127, 127 - exponent_delta);
        const int denominator_exponent = minimum_denominator_exponent +
            (int) (splitmix64(random_state) %
                   (uint64_t) (maximum_denominator_exponent -
                               minimum_denominator_exponent + 1));
        const int numerator_exponent = denominator_exponent + exponent_delta;

        data.numerator[index] =
            make_random_normal_with_exponent(random_state, numerator_exponent);
        data.denominator[index] =
            make_random_normal_with_exponent(random_state, denominator_exponent);
        data.reference[index] = ieee_f32_div(
            data.numerator[index], data.denominator[index]);
    }
    return data;
}

static experiment_data make_full_finite_data(size_t count) {
    experiment_data data;
    data.numerator.resize(count);
    data.denominator.resize(count);
    data.reference.resize(count);

    uint64_t random_state = 0xa54ff53a5f1d36f1ULL;
    for (size_t index = 0; index < count; ++index) {
        uint64_t random = splitmix64(random_state);
        const uint32_t numerator_sign = (uint32_t) (random >> 32) & 0x80000000U;
        const uint32_t numerator_exponent = (uint32_t) ((random >> 23) % 255U);
        uint32_t numerator_fraction = (uint32_t) random & 0x007fffffU;
        if (numerator_exponent == 0 && numerator_fraction == 0) {
            numerator_fraction = 1;
        }

        random = splitmix64(random_state);
        const uint32_t denominator_sign = (uint32_t) (random >> 32) & 0x80000000U;
        const uint32_t denominator_exponent = (uint32_t) ((random >> 23) % 255U);
        uint32_t denominator_fraction = (uint32_t) random & 0x007fffffU;
        if (denominator_exponent == 0 && denominator_fraction == 0) {
            denominator_fraction = 1;
        }

        data.numerator[index] = f32_from_bits(
            numerator_sign | (numerator_exponent << 23) | numerator_fraction);
        data.denominator[index] = f32_from_bits(
            denominator_sign | (denominator_exponent << 23) | denominator_fraction);
        data.reference[index] = ieee_f32_div(
            data.numerator[index], data.denominator[index]);
    }
    return data;
}

static experiment_data make_edge_data() {
    static const uint32_t values[] = {
        0x00000000U, 0x80000000U, // 正负 zero
        0x00000001U, 0x80000001U, // 正负最小 subnormal
        0x00400000U, 0x80400000U, // 正负中间 subnormal
        0x007fffffU, 0x807fffffU, // 正负最大 subnormal
        0x00800000U, 0x80800000U, // 正负最小 normal
        0x00800001U, 0x80800001U, // 紧邻最小 normal 上方的值
        0x3f000000U, 0xbf000000U, // +/- 0.5
        0x3f7fffffU, 0xbf7fffffU, // 紧邻正负 1 下方的值
        0x3f800000U, 0xbf800000U, // +/- 1
        0x40000000U, 0xc0000000U, // +/- 2
        0x7f000000U, 0xff000000U, // 大幅值有限数
        0x7f7fffffU, 0xff7fffffU, // 正负最大有限数
        0x7f800000U, 0xff800000U, // 正负 Inf
        0x7fc00001U, 0xffc00001U, // 带符号 quiet NaN
    };

    experiment_data data;
    const size_t value_count = sizeof(values) / sizeof(values[0]);
    data.numerator.reserve(value_count * value_count);
    data.denominator.reserve(value_count * value_count);
    data.reference.reserve(value_count * value_count);
    for (uint32_t numerator_bits : values) {
        for (uint32_t denominator_bits : values) {
            const float numerator = f32_from_bits(numerator_bits);
            const float denominator = f32_from_bits(denominator_bits);
            data.numerator.push_back(numerator);
            data.denominator.push_back(denominator);
            data.reference.push_back(ieee_f32_div(numerator, denominator));
        }
    }
    return data;
}

static experiment_data make_rn_boundary_data() {
    struct input_pair {
        uint32_t numerator;
        uint32_t denominator;
    };
    static const input_pair pairs[] = {
        // 0.5 * min-subnormal 附近；精确 halfway 必须舍入到 signed zero。
        { 0x007fffffU, 0x4b800000U },
        { 0x00800000U, 0x4b800000U },
        { 0x00800001U, 0x4b800000U },
        // min-subnormal 的精确奇数半整数倍；halfway 根据目标 subnormal 尾数 LSB
        // 交替向两侧舍入，以验证 ties-to-even。
        { 0x01400000U, 0x4b800000U }, // 1.5 * min-subnormal
        { 0x01a00000U, 0x4b800000U }, // 2.5 * min-subnormal
        { 0x01e00000U, 0x4b800000U }, // 3.5 * min-subnormal
        { 0x02100000U, 0x4b800000U }, // 4.5 * min-subnormal
        // max-subnormal 与 min-normal 的中点及中点两侧。
        { 0x3ffffffeU, 0x7f000000U },
        { 0x3fffffffU, 0x7f000000U },
        { 0x40000000U, 0x7f000000U },
        // normal binade 跳变处的精确值和相邻值。
        { 0x3f7fffffU, 0x3f000000U },
        { 0x3f800000U, 0x3f000000U },
        { 0x3f800001U, 0x3f000000U },
    };

    experiment_data data;
    for (const input_pair & pair : pairs) {
        for (uint32_t numerator_sign : { 0U, 0x80000000U }) {
            for (uint32_t denominator_sign : { 0U, 0x80000000U }) {
                const float numerator =
                    f32_from_bits(numerator_sign | pair.numerator);
                const float denominator =
                    f32_from_bits(denominator_sign | pair.denominator);
                data.numerator.push_back(numerator);
                data.denominator.push_back(denominator);
                data.reference.push_back(ieee_f32_div(numerator, denominator));
            }
        }
    }
    return data;
}

static experiment_data make_experiment_data(const std::string & suite, size_t count) {
    if (suite == "normalized") {
        return make_normalized_data(count);
    }
    if (suite == "safe-wide") {
        return make_safe_wide_data(count);
    }
    if (suite == "wide") {
        return make_wide_normal_data(count);
    }
    if (suite == "subnormal-focus") {
        return make_quotient_exponent_focus_data(
            count, -151, -125, 0x510e527fade682d1ULL);
    }
    if (suite == "overflow-focus") {
        return make_quotient_exponent_focus_data(
            count, 126, 129, 0x9b05688c2b3e6c1fULL);
    }
    if (suite == "full-finite") {
        return make_full_finite_data(count);
    }
    if (suite == "edge") {
        return make_edge_data();
    }
    if (suite == "rn-boundary") {
        return make_rn_boundary_data();
    }
    throw std::runtime_error("unknown experiment suite: " + suite);
}

static std::vector<float> compute_div(
        ggml_backend_t backend,
        const experiment_data & data) {
    ggml_init_params params = { 2 * 1024 * 1024, nullptr, true };
    ggml_context * context = ggml_init(params);
    if (context == nullptr) {
        throw std::runtime_error("cannot initialize ggml context");
    }

    ggml_tensor * numerator =
        ggml_new_tensor_1d(context, GGML_TYPE_F32, (int64_t) data.numerator.size());
    ggml_tensor * denominator =
        ggml_new_tensor_1d(context, GGML_TYPE_F32, (int64_t) data.denominator.size());
    ggml_tensor * quotient = ggml_div(context, numerator, denominator);
    ggml_cgraph * graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, quotient);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (buffer == nullptr) {
        ggml_free(context);
        throw std::runtime_error("cannot allocate backend tensors");
    }

    ggml_backend_tensor_set(
        numerator, data.numerator.data(), 0, data.numerator.size() * sizeof(float));
    ggml_backend_tensor_set(
        denominator, data.denominator.data(), 0, data.denominator.size() * sizeof(float));

    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
        throw std::runtime_error("backend graph compute failed");
    }

    std::vector<float> output(data.reference.size());
    ggml_backend_tensor_get(quotient, output.data(), 0, output.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    return output;
}

static float refine_reciprocal(float denominator, float reciprocal) {
    const float residual = std::fma(-denominator, reciprocal, 1.0f);
    return std::fma(reciprocal, residual, reciprocal);
}

static void normalize_f32_magnitude(
        uint32_t magnitude_bits, float * mantissa, int * exponent) {
    const uint32_t exponent_bits = (magnitude_bits >> 23) & 0xffU;
    uint32_t fraction_bits = magnitude_bits & 0x007fffffU;
    if (exponent_bits != 0) {
        *mantissa = f32_from_bits(0x3f800000U | fraction_bits);
        *exponent = (int) exponent_bits - 127;
        return;
    }

    const int shift = __builtin_clz(fraction_bits) - 8;
    fraction_bits = (fraction_bits << shift) & 0x007fffffU;
    *mantissa = f32_from_bits(0x3f800000U | fraction_bits);
    *exponent = -126 - shift;
}

static float pack_scaled_f32_rne(float magnitude, int exponent_delta, uint32_t sign_bits) {
    const uint32_t bits = f32_bits(magnitude);
    const uint32_t magnitude_bits = bits & 0x7fffffffU;
    const uint32_t exponent_bits = (magnitude_bits >> 23) & 0xffU;
    if (magnitude_bits == 0) {
        return f32_from_bits(sign_bits);
    }
    if (exponent_bits == 0xffU) {
        return f32_from_bits(sign_bits | magnitude_bits);
    }

    // 归一化除法路径先让商尾数保持 normal，再仅通过位编码和整数舍入恢复指数，
    // 因而不会有浮点操作将最终 subnormal 结果 FTZ 清零。
    const uint32_t significand = 0x00800000U | (magnitude_bits & 0x007fffffU);
    const int scaled_exponent = (int) exponent_bits - 127 + exponent_delta;
    if (scaled_exponent > 127) {
        return f32_from_bits(sign_bits | 0x7f800000U);
    }
    if (scaled_exponent >= -126) {
        return f32_from_bits(
            sign_bits | ((uint32_t) (scaled_exponent + 127) << 23) |
            (significand & 0x007fffffU));
    }

    const int shift = -126 - scaled_exponent;
    if (shift > 24) {
        return f32_from_bits(sign_bits);
    }

    uint32_t rounded = significand >> shift;
    const uint32_t mask = (1U << shift) - 1U;
    const uint32_t remainder = significand & mask;
    const uint32_t halfway = 1U << (shift - 1);
    if (remainder > halfway || (remainder == halfway && (rounded & 1U) != 0)) {
        ++rounded;
    }
    // rounded == 0x00800000 时自然编码为最小 normal。
    return f32_from_bits(sign_bits | rounded);
}

static float add_f32_rn(float lhs, float rhs) {
    volatile float lhs_rounded = lhs;
    volatile float rhs_rounded = rhs;
    volatile float result = lhs_rounded + rhs_rounded;
    return result;
}

static float mul_f32_rn(float lhs, float rhs) {
    volatile float lhs_rounded = lhs;
    volatile float rhs_rounded = rhs;
    volatile float result = lhs_rounded * rhs_rounded;
    return result;
}

struct f32_expansion {
    float hi;
    float lo;
};

static f32_expansion quotient_compensation_f32x2(
        float quotient, float reciprocal, float remainder) {
    const float product_hi = mul_f32_rn(reciprocal, remainder);
    const float product_lo = std::fma(reciprocal, remainder, -product_hi);

    const float sum = add_f32_rn(quotient, product_hi);
    const float virtual_product = add_f32_rn(sum, -quotient);
    const float sum_error = add_f32_rn(
        add_f32_rn(quotient, -add_f32_rn(sum, -virtual_product)),
        add_f32_rn(product_hi, -virtual_product));
    const float expansion_tail = add_f32_rn(sum_error, product_lo);

    // expansion 以只舍入一次的 FMA 结果为 hi，使 |lo| 至多约为 hi 的半个 ULP；
    // 尾项只供最终 pack 判断 halfway 使用。
    const float hi = std::fma(reciprocal, remainder, quotient);
    const float lo = add_f32_rn(add_f32_rn(sum, -hi), expansion_tail);
    return { hi, lo };
}

static float pack_scaled_f32x2_rne(
        float magnitude_hi, float magnitude_lo,
        int exponent_delta, uint32_t sign_bits) {
    const uint32_t magnitude_bits = f32_bits(magnitude_hi) & 0x7fffffffU;
    const uint32_t exponent_bits = (magnitude_bits >> 23) & 0xffU;
    if (magnitude_bits == 0 || exponent_bits == 0xffU) {
        return pack_scaled_f32_rne(magnitude_hi, exponent_delta, sign_bits);
    }

    const uint32_t significand = 0x00800000U | (magnitude_bits & 0x007fffffU);
    const int scaled_exponent = (int) exponent_bits - 127 + exponent_delta;
    if (scaled_exponent >= -126 || scaled_exponent < -150) {
        return pack_scaled_f32_rne(magnitude_hi, exponent_delta, sign_bits);
    }

    const int shift = -126 - scaled_exponent;
    uint32_t rounded = significand >> shift;
    const uint32_t mask = (1U << shift) - 1U;
    const uint32_t discarded = significand & mask;
    const uint32_t halfway = 1U << (shift - 1);
    if (discarded > halfway ||
        (discarded == halfway &&
         (magnitude_lo > 0.0f ||
          (magnitude_lo == 0.0f && (rounded & 1U) != 0)))) {
        ++rounded;
    }
    return f32_from_bits(sign_bits | rounded);
}

static float pack_scaled_f64_rne(
        double magnitude, int exponent_delta, uint32_t sign_bits) {
    const uint64_t bits = f64_bits(magnitude) & 0x7fffffffffffffffULL;
    const uint32_t exponent_bits = (uint32_t) (bits >> 52);
    if (bits == 0 || exponent_bits == 0x7ffU) {
        volatile float rounded = (float) magnitude;
        return f32_from_bits(sign_bits | (f32_bits(rounded) & 0x7fffffffU));
    }

    const uint64_t significand =
        0x0010000000000000ULL | (bits & 0x000fffffffffffffULL);
    int scaled_exponent = (int) exponent_bits - 1023 + exponent_delta;
    if (scaled_exponent > 127) {
        return f32_from_bits(sign_bits | 0x7f800000U);
    }

    int shift;
    if (scaled_exponent >= -126) {
        shift = 52 - 23;
    } else {
        shift = 52 - scaled_exponent - 149;
        if (shift > 53) {
            return f32_from_bits(sign_bits);
        }
    }

    uint64_t rounded = significand >> shift;
    const uint64_t mask = (1ULL << shift) - 1ULL;
    const uint64_t discarded = significand & mask;
    const uint64_t halfway = 1ULL << (shift - 1);
    if (discarded > halfway ||
        (discarded == halfway && (rounded & 1ULL) != 0)) {
        ++rounded;
    }

    if (scaled_exponent >= -126) {
        if (rounded == 0x01000000ULL) {
            rounded >>= 1;
            ++scaled_exponent;
            if (scaled_exponent > 127) {
                return f32_from_bits(sign_bits | 0x7f800000U);
            }
        }
        return f32_from_bits(
            sign_bits | ((uint32_t) (scaled_exponent + 127) << 23) |
            ((uint32_t) rounded & 0x007fffffU));
    }
    return f32_from_bits(sign_bits | (uint32_t) rounded);
}

struct exact_dyadic {
    uint32_t significand;
    int exponent;
};

static exact_dyadic unpack_positive_f32_exact(uint32_t magnitude_bits) {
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

static int compare_scaled_u64(
        uint64_t lhs, int lhs_exponent,
        uint64_t rhs, int rhs_exponent) {
    const int lhs_msb = 63 - __builtin_clzll(lhs);
    const int rhs_msb = 63 - __builtin_clzll(rhs);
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

static int compare_positive_quotient_to_dyadic(
        uint32_t numerator_magnitude,
        uint32_t denominator_magnitude,
        uint64_t dyadic_significand,
        int dyadic_exponent) {
    const exact_dyadic numerator =
        unpack_positive_f32_exact(numerator_magnitude);
    const exact_dyadic denominator =
        unpack_positive_f32_exact(denominator_magnitude);
    return compare_scaled_u64(
        numerator.significand, numerator.exponent - denominator.exponent,
        (uint64_t) denominator.significand * dyadic_significand,
        dyadic_exponent);
}

static void adjacent_midpoint(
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
        // 最小 normal 与最大 subnormal 的 ULP 相同。这是唯一一个下方 binade
        // 间距不会减半的精确 2 的幂边界。
        *midpoint_significand = 2ULL * significand - 1ULL;
        *midpoint_exponent = exponent - 1;
        return;
    }

    // 普通 2 的幂下方相邻值的 ULP 会减半，因此需要先把两个值对齐到更细的 binade。
    *midpoint_significand = 4ULL * significand - 1ULL;
    *midpoint_exponent = exponent - 2;
}

static uint32_t correct_rn_candidate_once(
        uint32_t numerator_magnitude,
        uint32_t denominator_magnitude,
        uint32_t candidate_bits) {
    if (candidate_bits == 0) {
        const int midpoint_comparison = compare_positive_quotient_to_dyadic(
            numerator_magnitude, denominator_magnitude, 1, -150);
        return midpoint_comparison > 0 ? 1U : 0U;
    }
    if (candidate_bits >= 0x7f800000U) {
        // max-finite 与 RN 下第一个舍入为 Inf 的精确值之间的中点：
        // (2^25 - 1) * 2^103。
        const int midpoint_comparison = compare_positive_quotient_to_dyadic(
            numerator_magnitude, denominator_magnitude, 0x01ffffffU, 103);
        return midpoint_comparison >= 0 ? 0x7f800000U : 0x7f7fffffU;
    }

    const exact_dyadic candidate = unpack_positive_f32_exact(candidate_bits);
    const int candidate_comparison = compare_positive_quotient_to_dyadic(
        numerator_magnitude, denominator_magnitude,
        candidate.significand, candidate.exponent);
    if (candidate_comparison == 0) {
        return candidate_bits;
    }

    const bool upward = candidate_comparison > 0;
    uint64_t midpoint_significand;
    int midpoint_exponent;
    adjacent_midpoint(
        candidate_bits, upward, &midpoint_significand, &midpoint_exponent);
    const int midpoint_comparison = compare_positive_quotient_to_dyadic(
        numerator_magnitude, denominator_magnitude,
        midpoint_significand, midpoint_exponent);
    const bool candidate_is_odd = (candidate_bits & 1U) != 0;
    if (upward) {
        return midpoint_comparison > 0 ||
               (midpoint_comparison == 0 && candidate_is_odd) ?
            candidate_bits + 1U : candidate_bits;
    }
    return midpoint_comparison < 0 ||
           (midpoint_comparison == 0 && candidate_is_odd) ?
        candidate_bits - 1U : candidate_bits;
}

static uint32_t correct_rn_candidate(
        uint32_t numerator_magnitude,
        uint32_t denominator_magnitude,
        uint32_t candidate_bits) {
    // 当前 NR1 候选在已测 suite 中最多相差 1 ULP。诊断 helper 保留一个很小的固定
    // 修正上限，以兼容初值略弱的新 LUT，同时仍避免原生整数除法。
    for (int step = 0; step < 16; ++step) {
        const uint32_t corrected = correct_rn_candidate_once(
            numerator_magnitude, denominator_magnitude, candidate_bits);
        if (corrected == candidate_bits) {
            break;
        }
        candidate_bits = corrected;
    }
    return candidate_bits;
}

static float compute_normalized_div_variant_cpu(
        float numerator, float denominator,
        const experiment_variant & variant) {
    const uint32_t numerator_bits = f32_bits(numerator);
    const uint32_t denominator_bits = f32_bits(denominator);
    const uint32_t numerator_magnitude = numerator_bits & 0x7fffffffU;
    const uint32_t denominator_magnitude = denominator_bits & 0x7fffffffU;
    const uint32_t result_sign =
        (numerator_bits ^ denominator_bits) & 0x80000000U;

    const bool numerator_nan = numerator_magnitude > 0x7f800000U;
    const bool denominator_nan = denominator_magnitude > 0x7f800000U;
    const bool numerator_inf = numerator_magnitude == 0x7f800000U;
    const bool denominator_inf = denominator_magnitude == 0x7f800000U;
    const bool numerator_zero = numerator_magnitude == 0;
    const bool denominator_zero = denominator_magnitude == 0;

    if (numerator_nan || denominator_nan ||
        (numerator_zero && denominator_zero) ||
        (numerator_inf && denominator_inf)) {
        return f32_from_bits(0x7fc00000U);
    }
    if (numerator_inf || denominator_zero) {
        return f32_from_bits(result_sign | 0x7f800000U);
    }
    if (numerator_zero || denominator_inf) {
        return f32_from_bits(result_sign);
    }

    float numerator_mantissa;
    float denominator_mantissa;
    int numerator_exponent;
    int denominator_exponent;
    normalize_f32_magnitude(
        numerator_magnitude, &numerator_mantissa, &numerator_exponent);
    normalize_f32_magnitude(
        denominator_magnitude, &denominator_mantissa, &denominator_exponent);

    float reciprocal =
        ggml_reciprocal_lut_mixed_fp16_f32_REEX(denominator_mantissa);
    for (int step = 0; step < variant.nr_steps; ++step) {
        reciprocal = refine_reciprocal(denominator_mantissa, reciprocal);
    }

    if (variant.rn_strategy == experiment_variant::NORMALIZED_RN_F64) {
        const double quotient_product =
            (double) numerator_mantissa * (double) reciprocal;
        const double remainder = std::fma(
            -(double) denominator_mantissa,
            quotient_product,
            (double) numerator_mantissa);
        const double quotient = std::fma(
            (double) reciprocal, remainder, quotient_product);
        return pack_scaled_f64_rne(
            quotient, numerator_exponent - denominator_exponent, result_sign);
    }

    volatile float quotient_product = mul_f32_rn(numerator_mantissa, reciprocal);
    float quotient = quotient_product;
    float quotient_tail = 0.0f;
    for (int step = 0; step < variant.quotient_compensation_steps; ++step) {
        const float remainder =
            std::fma(-denominator_mantissa, quotient, numerator_mantissa);
        if (variant.rn_strategy == experiment_variant::NORMALIZED_RN_F32X2) {
            const f32_expansion expansion =
                quotient_compensation_f32x2(quotient, reciprocal, remainder);
            quotient = expansion.hi;
            quotient_tail = expansion.lo;
        } else {
            quotient = std::fma(reciprocal, remainder, quotient);
        }
    }

    if (variant.rn_strategy == experiment_variant::NORMALIZED_RN_F32X2) {
        return pack_scaled_f32x2_rne(
            quotient, quotient_tail,
            numerator_exponent - denominator_exponent, result_sign);
    }

    const float packed = pack_scaled_f32_rne(
        quotient, numerator_exponent - denominator_exponent, result_sign);
    if (variant.rn_strategy == experiment_variant::NORMALIZED_RN_EXACT_SELECT ||
        variant.rn_strategy == experiment_variant::NORMALIZED_RN_EXACT_SELECT_ONCE) {
        const uint32_t candidate_magnitude =
            f32_bits(packed) & 0x7fffffffU;
        const uint32_t corrected_magnitude =
            variant.rn_strategy == experiment_variant::NORMALIZED_RN_EXACT_SELECT_ONCE ?
            correct_rn_candidate_once(
                numerator_magnitude, denominator_magnitude, candidate_magnitude) :
            correct_rn_candidate(
                numerator_magnitude, denominator_magnitude, candidate_magnitude);
        return f32_from_bits(result_sign | corrected_magnitude);
    }
    return packed;
}

static std::vector<float> compute_div_variant_cpu(
        const experiment_data & data,
        const experiment_variant & variant) {
    std::vector<float> output(data.reference.size());
    for (size_t index = 0; index < output.size(); ++index) {
        const float a = data.numerator[index];
        const float b = data.denominator[index];
        if (variant.rn_strategy == experiment_variant::PRODUCTION_INTERFACE) {
            output[index] = ggml_div_lut_f32_REEX(a, b);
            continue;
        }
        if (variant.normalized_full_range) {
            output[index] = compute_normalized_div_variant_cpu(a, b, variant);
            continue;
        }

        float reciprocal = ggml_reciprocal_lut_mixed_fp16_f32_REEX(b);
        for (int step = 0; step < variant.nr_steps; ++step) {
            reciprocal = refine_reciprocal(b, reciprocal);
        }

        volatile float quotient_product = a * reciprocal;
        float quotient = quotient_product;
        for (int step = 0; step < variant.quotient_compensation_steps; ++step) {
            const float remainder = std::fma(-b, quotient, a);
            quotient = std::fma(reciprocal, remainder, quotient);
        }
        output[index] = quotient;
    }
    return output;
}

#ifdef GGML_CUDA
static std::vector<float> compute_div_variant_cuda(
        const experiment_data & data,
        const experiment_variant & variant) {
    std::vector<float> output(data.reference.size());
    if (!ggml_cuda_reex_div_test_launch(
            0, variant.cuda_mode,
            data.numerator.data(), data.denominator.data(),
            output.data(), output.size())) {
        throw std::runtime_error("CUDA DIV experiment adapter failed");
    }
    return output;
}
#endif

static void require_graph_adapter_equal(
        const std::vector<float> & lhs,
        const std::vector<float> & rhs,
        const char * description) {
    if (lhs.size() != rhs.size()) {
        throw std::runtime_error(std::string(description) + ": size mismatch");
    }
    for (size_t index = 0; index < lhs.size(); ++index) {
        if (f32_bits(lhs[index]) != f32_bits(rhs[index]) &&
            !(std::isnan(lhs[index]) && std::isnan(rhs[index]))) {
            char message[256];
            std::snprintf(
                message, sizeof(message),
                "%s: mismatch at %zu (%08x != %08x)",
                description, index, f32_bits(lhs[index]), f32_bits(rhs[index]));
            throw std::runtime_error(message);
        }
    }
}

static uint64_t percentile(const std::vector<uint64_t> & sorted, long double probability) {
    if (sorted.empty()) {
        return 0;
    }
    const long double rank = probability * (long double) (sorted.size() - 1);
    return sorted[(size_t) std::ceil(rank)];
}

static experiment_metrics calculate_metrics(
        const std::vector<float> & actual,
        const std::vector<float> & reference) {
    if (actual.size() != reference.size() || actual.empty()) {
        throw std::runtime_error("invalid metric inputs");
    }

    long double dot = 0.0L;
    long double actual_norm2 = 0.0L;
    long double reference_norm2 = 0.0L;
    long double squared_error = 0.0L;
    long double absolute_error = 0.0L;
    long double ulp_sum = 0.0L;
    experiment_metrics metrics = {};
    std::vector<uint64_t> ulps;
    ulps.reserve(actual.size());

    for (size_t index = 0; index < actual.size(); ++index) {
        const uint32_t actual_bits = f32_bits(actual[index]);
        const uint32_t reference_bits = f32_bits(reference[index]);
        const bool bit_exact = actual_bits == reference_bits;
        const bool semantic_exact = bit_exact ||
            (std::isnan(actual[index]) && std::isnan(reference[index]));
        metrics.bit_exact += bit_exact;
        metrics.semantic_exact += semantic_exact;

        switch (std::fpclassify(reference[index])) {
            case FP_NORMAL:
                ++metrics.reference_normal;
                metrics.reference_normal_exact += bit_exact;
                break;
            case FP_SUBNORMAL:
                ++metrics.reference_subnormal;
                metrics.reference_subnormal_exact += bit_exact;
                break;
            case FP_ZERO:
                ++metrics.reference_zero;
                metrics.reference_zero_exact += bit_exact;
                break;
            default:
                ++metrics.reference_nonfinite;
                metrics.reference_nonfinite_matches += semantic_exact;
                break;
        }

        if (!std::isfinite(actual[index]) || !std::isfinite(reference[index])) {
            ++metrics.nonfinite_pairs;
            metrics.nonfinite_matches += semantic_exact;
            continue;
        }

        ++metrics.finite_pairs;
        const long double lhs = actual[index];
        const long double rhs = reference[index];
        const long double error = lhs - rhs;
        dot += lhs * rhs;
        actual_norm2 += lhs * lhs;
        reference_norm2 += rhs * rhs;
        squared_error += error * error;
        absolute_error += std::fabs(error);

        const uint64_t ulp = ulp_distance(actual[index], reference[index]);
        ulps.push_back(ulp);
        ulp_sum += (long double) ulp;
        metrics.finite_exact += ulp == 0;
    }

    std::sort(ulps.begin(), ulps.end());
    if (metrics.finite_pairs == 0) {
        metrics.cosine_similarity = NAN;
        metrics.cosine_distance = NAN;
        metrics.mse = NAN;
        metrics.mae = NAN;
        metrics.mean_ulp = NAN;
        return metrics;
    }

    const long double count = (long double) metrics.finite_pairs;
    if (actual_norm2 == 0.0L || reference_norm2 == 0.0L) {
        metrics.cosine_similarity = actual_norm2 == reference_norm2 ? 1.0L : 0.0L;
    } else {
        metrics.cosine_similarity = dot / std::sqrt(actual_norm2 * reference_norm2);
    }
    metrics.cosine_distance = 1.0L - metrics.cosine_similarity;
    metrics.mse = squared_error / count;
    metrics.mae = absolute_error / count;
    metrics.mean_ulp = ulp_sum / count;
    metrics.ulp_p50 = percentile(ulps, 0.50L);
    metrics.ulp_p90 = percentile(ulps, 0.90L);
    metrics.ulp_p99 = percentile(ulps, 0.99L);
    metrics.ulp_p999 = percentile(ulps, 0.999L);
    metrics.max_ulp = ulps.back();
    return metrics;
}

static void print_metrics(
        const char * label,
        const char * suite,
        const char * variant,
        const char * backend_name,
        size_t count,
        const experiment_metrics & metrics) {
    std::printf(
        "RESULT label=%s suite=%s variant=%s backend=%s samples=%zu "
        "cosine=%.18Lg cosine_distance=%.12Le mse=%.12Le mae=%.12Le "
        "ulp_mean=%.12Lf ulp_p50=%llu ulp_p90=%llu ulp_p99=%llu "
        "ulp_p999=%llu ulp_max=%llu finite_pairs=%llu finite_exact=%llu "
        "nonfinite_pairs=%llu nonfinite_matches=%llu bit_exact=%llu "
        "bit_exact_rate=%.9Lf semantic_exact=%llu semantic_exact_rate=%.9Lf "
        "ref_normal=%llu ref_normal_exact=%llu "
        "ref_subnormal=%llu ref_subnormal_exact=%llu "
        "ref_zero=%llu ref_zero_exact=%llu "
        "ref_nonfinite=%llu ref_nonfinite_matches=%llu\n",
        label,
        suite,
        variant,
        backend_name,
        count,
        metrics.cosine_similarity,
        metrics.cosine_distance,
        metrics.mse,
        metrics.mae,
        metrics.mean_ulp,
        (unsigned long long) metrics.ulp_p50,
        (unsigned long long) metrics.ulp_p90,
        (unsigned long long) metrics.ulp_p99,
        (unsigned long long) metrics.ulp_p999,
        (unsigned long long) metrics.max_ulp,
        (unsigned long long) metrics.finite_pairs,
        (unsigned long long) metrics.finite_exact,
        (unsigned long long) metrics.nonfinite_pairs,
        (unsigned long long) metrics.nonfinite_matches,
        (unsigned long long) metrics.bit_exact,
        100.0L * (long double) metrics.bit_exact / (long double) count,
        (unsigned long long) metrics.semantic_exact,
        100.0L * (long double) metrics.semantic_exact / (long double) count,
        (unsigned long long) metrics.reference_normal,
        (unsigned long long) metrics.reference_normal_exact,
        (unsigned long long) metrics.reference_subnormal,
        (unsigned long long) metrics.reference_subnormal_exact,
        (unsigned long long) metrics.reference_zero,
        (unsigned long long) metrics.reference_zero_exact,
        (unsigned long long) metrics.reference_nonfinite,
        (unsigned long long) metrics.reference_nonfinite_matches);
}

struct reciprocal_bound_metrics {
    uint64_t denominator_count;
    double raw_signed_residual_u24_min;
    double raw_signed_residual_u24_max;
    double raw_abs_residual_u24_max;
    uint32_t raw_worst_denominator_bits;
    uint32_t raw_worst_reciprocal_bits;
    double nr1_signed_residual_u24_min;
    double nr1_signed_residual_u24_max;
    double nr1_abs_residual_u24_max;
    uint32_t nr1_worst_denominator_bits;
    uint32_t nr1_worst_reciprocal_bits;
    uint64_t nr1_abs_residual_ge_half_u;
    uint64_t nr1_abs_residual_ge_one_u;
    uint64_t nr1_reciprocal_nonexact;
    uint64_t nr1_reciprocal_ulp_max;
    uint32_t nr1_ulp_worst_denominator_bits;
    uint32_t nr1_ulp_worst_reciprocal_bits;
    uint32_t nr1_ulp_worst_reference_bits;
};

struct quotient_bound_metrics {
    uint64_t pair_count;
    uint64_t exact_count;
    uint64_t candidate_below;
    uint64_t candidate_above;
    uint64_t candidate_gt_one_ulp;
    uint64_t max_ulp;
    uint32_t worst_numerator_bits;
    uint32_t worst_denominator_bits;
    uint32_t worst_candidate_bits;
    uint32_t worst_reference_bits;
};

static reciprocal_bound_metrics make_reciprocal_bound_metrics() {
    reciprocal_bound_metrics metrics = {};
    metrics.raw_signed_residual_u24_min =
        std::numeric_limits<double>::infinity();
    metrics.raw_signed_residual_u24_max =
        -std::numeric_limits<double>::infinity();
    metrics.nr1_signed_residual_u24_min =
        std::numeric_limits<double>::infinity();
    metrics.nr1_signed_residual_u24_max =
        -std::numeric_limits<double>::infinity();
    return metrics;
}

static void update_reciprocal_bound_metrics(
        reciprocal_bound_metrics * metrics,
        float denominator, float raw_reciprocal, float nr1_reciprocal) {
    const double u24_scale = 0x1p24;
    const double raw_residual_u24 =
        (1.0 - (double) denominator * (double) raw_reciprocal) * u24_scale;
    const double nr1_residual_u24 =
        (1.0 - (double) denominator * (double) nr1_reciprocal) * u24_scale;
    const double raw_abs_residual_u24 = std::fabs(raw_residual_u24);
    const double nr1_abs_residual_u24 = std::fabs(nr1_residual_u24);

    ++metrics->denominator_count;
    metrics->raw_signed_residual_u24_min =
        std::min(metrics->raw_signed_residual_u24_min, raw_residual_u24);
    metrics->raw_signed_residual_u24_max =
        std::max(metrics->raw_signed_residual_u24_max, raw_residual_u24);
    if (raw_abs_residual_u24 > metrics->raw_abs_residual_u24_max) {
        metrics->raw_abs_residual_u24_max = raw_abs_residual_u24;
        metrics->raw_worst_denominator_bits = f32_bits(denominator);
        metrics->raw_worst_reciprocal_bits = f32_bits(raw_reciprocal);
    }

    metrics->nr1_signed_residual_u24_min =
        std::min(metrics->nr1_signed_residual_u24_min, nr1_residual_u24);
    metrics->nr1_signed_residual_u24_max =
        std::max(metrics->nr1_signed_residual_u24_max, nr1_residual_u24);
    if (nr1_abs_residual_u24 > metrics->nr1_abs_residual_u24_max) {
        metrics->nr1_abs_residual_u24_max = nr1_abs_residual_u24;
        metrics->nr1_worst_denominator_bits = f32_bits(denominator);
        metrics->nr1_worst_reciprocal_bits = f32_bits(nr1_reciprocal);
    }
    metrics->nr1_abs_residual_ge_half_u += nr1_abs_residual_u24 >= 0.5;
    metrics->nr1_abs_residual_ge_one_u += nr1_abs_residual_u24 >= 1.0;

    const float reference = ieee_f32_div(1.0f, denominator);
    const uint64_t reciprocal_ulp = ulp_distance(nr1_reciprocal, reference);
    metrics->nr1_reciprocal_nonexact += reciprocal_ulp != 0;
    if (reciprocal_ulp > metrics->nr1_reciprocal_ulp_max) {
        metrics->nr1_reciprocal_ulp_max = reciprocal_ulp;
        metrics->nr1_ulp_worst_denominator_bits = f32_bits(denominator);
        metrics->nr1_ulp_worst_reciprocal_bits = f32_bits(nr1_reciprocal);
        metrics->nr1_ulp_worst_reference_bits = f32_bits(reference);
    }
}

static void update_quotient_bound_metrics(
        quotient_bound_metrics * metrics,
        float numerator, float denominator, float candidate) {
    const float reference = ieee_f32_div(numerator, denominator);
    const uint64_t distance = ulp_distance(candidate, reference);
    ++metrics->pair_count;
    metrics->exact_count += distance == 0;
    metrics->candidate_gt_one_ulp += distance > 1;
    const uint32_t candidate_ordered = ordered_f32_bits(candidate);
    const uint32_t reference_ordered = ordered_f32_bits(reference);
    metrics->candidate_below += candidate_ordered < reference_ordered;
    metrics->candidate_above += candidate_ordered > reference_ordered;
    if (distance > metrics->max_ulp) {
        metrics->max_ulp = distance;
        metrics->worst_numerator_bits = f32_bits(numerator);
        metrics->worst_denominator_bits = f32_bits(denominator);
        metrics->worst_candidate_bits = f32_bits(candidate);
        metrics->worst_reference_bits = f32_bits(reference);
    }
}

static const char * quotient_bound_pattern_names[] = {
    "a_1", "a_1_plus_ulp", "a_1_25", "a_1_5", "a_2_minus_2ulp",
    "a_2_minus_ulp", "a_b_minus_2ulp", "a_b_minus_ulp", "a_b",
    "a_b_plus_ulp", "a_b_plus_2ulp",
};

static constexpr size_t quotient_bound_pattern_count =
    sizeof(quotient_bound_pattern_names) /
    sizeof(quotient_bound_pattern_names[0]);

static uint32_t quotient_bound_numerator_bits(
        size_t pattern, uint32_t denominator_bits) {
    static const uint32_t fixed_bits[] = {
        0x3f800000U, 0x3f800001U, 0x3fa00000U,
        0x3fc00000U, 0x3ffffffeU, 0x3fffffffU,
    };
    if (pattern < sizeof(fixed_bits) / sizeof(fixed_bits[0])) {
        return fixed_bits[pattern];
    }
    const int offset = (int) pattern - 8;
    const int64_t shifted = (int64_t) denominator_bits + offset;
    return (uint32_t) std::max<int64_t>(
        0x3f800000LL, std::min<int64_t>(0x3fffffffLL, shifted));
}

static void print_reciprocal_bound_metrics(
        const char * label, const char * backend,
        const reciprocal_bound_metrics & metrics) {
    std::printf(
        "BOUND_RECIPROCAL label=%s backend=%s denominators=%llu "
        "raw_residual_u24_min=%.12g raw_residual_u24_max=%.12g "
        "raw_abs_residual_u24_max=%.12g raw_worst_b=%08x raw_worst_r=%08x "
        "nr1_residual_u24_min=%.12g nr1_residual_u24_max=%.12g "
        "nr1_abs_residual_u24_max=%.12g nr1_worst_b=%08x nr1_worst_r=%08x "
        "nr1_ge_half_u=%llu nr1_ge_one_u=%llu nr1_recip_nonexact=%llu "
        "nr1_recip_ulp_max=%llu "
        "nr1_ulp_worst_b=%08x nr1_ulp_worst_r=%08x nr1_ulp_worst_ref=%08x\n",
        label, backend,
        (unsigned long long) metrics.denominator_count,
        metrics.raw_signed_residual_u24_min,
        metrics.raw_signed_residual_u24_max,
        metrics.raw_abs_residual_u24_max,
        metrics.raw_worst_denominator_bits,
        metrics.raw_worst_reciprocal_bits,
        metrics.nr1_signed_residual_u24_min,
        metrics.nr1_signed_residual_u24_max,
        metrics.nr1_abs_residual_u24_max,
        metrics.nr1_worst_denominator_bits,
        metrics.nr1_worst_reciprocal_bits,
        (unsigned long long) metrics.nr1_abs_residual_ge_half_u,
        (unsigned long long) metrics.nr1_abs_residual_ge_one_u,
        (unsigned long long) metrics.nr1_reciprocal_nonexact,
        (unsigned long long) metrics.nr1_reciprocal_ulp_max,
        metrics.nr1_ulp_worst_denominator_bits,
        metrics.nr1_ulp_worst_reciprocal_bits,
        metrics.nr1_ulp_worst_reference_bits);
}

static void print_quotient_bound_metrics(
        const char * label, const char * backend, size_t pattern,
        const quotient_bound_metrics & metrics) {
    std::printf(
        "BOUND_QUOTIENT label=%s backend=%s pattern=%s pairs=%llu exact=%llu "
        "below=%llu above=%llu gt_one_ulp=%llu ulp_max=%llu "
        "worst_a=%08x worst_b=%08x worst_candidate=%08x worst_ref=%08x\n",
        label, backend, quotient_bound_pattern_names[pattern],
        (unsigned long long) metrics.pair_count,
        (unsigned long long) metrics.exact_count,
        (unsigned long long) metrics.candidate_below,
        (unsigned long long) metrics.candidate_above,
        (unsigned long long) metrics.candidate_gt_one_ulp,
        (unsigned long long) metrics.max_ulp,
        metrics.worst_numerator_bits,
        metrics.worst_denominator_bits,
        metrics.worst_candidate_bits,
        metrics.worst_reference_bits);
}

static void run_nr1_bound_scan(
        const char * label, const std::string & backend_selection,
        size_t denominator_count) {
    const size_t full_mantissa_count = 1U << 23;
    if (denominator_count > full_mantissa_count) {
        throw std::runtime_error("nr1-bound samples cannot exceed 2^23");
    }

    const bool run_cpu =
        backend_selection == "cpu" || backend_selection == "both";
    const bool run_cuda =
        backend_selection == "cuda" || backend_selection == "both";
    reciprocal_bound_metrics cpu_reciprocal = make_reciprocal_bound_metrics();
    reciprocal_bound_metrics cuda_reciprocal = make_reciprocal_bound_metrics();
    quotient_bound_metrics cpu_quotient[quotient_bound_pattern_count] = {};
    quotient_bound_metrics cuda_quotient[quotient_bound_pattern_count] = {};
    uint64_t raw_cpu_cuda_mismatches = 0;
    uint64_t nr1_cpu_cuda_mismatches = 0;
    uint64_t quotient_cpu_cuda_mismatches = 0;
    std::vector<uint32_t> exceptional_denominator_bits;

    const size_t batch_capacity = 1U << 20;
    std::vector<float> denominator;
    std::vector<float> one;
    std::vector<float> raw_cpu;
    std::vector<float> nr1_cpu;
    std::vector<float> raw_cuda;
    std::vector<float> nr1_cuda;
    std::vector<float> pair_numerator;
    std::vector<float> pair_denominator;
    std::vector<float> pair_cpu;
    std::vector<float> pair_cuda;

    for (size_t base = 0; base < denominator_count; base += batch_capacity) {
        const size_t batch_count =
            std::min(batch_capacity, denominator_count - base);
        denominator.resize(batch_count);
        one.assign(batch_count, 1.0f);
        if (run_cpu) {
            raw_cpu.resize(batch_count);
            nr1_cpu.resize(batch_count);
        }
        if (run_cuda) {
            raw_cuda.resize(batch_count);
            nr1_cuda.resize(batch_count);
        }

        for (size_t index = 0; index < batch_count; ++index) {
            denominator[index] =
                f32_from_bits(0x3f800000U + (uint32_t) (base + index));
            if (run_cpu) {
                raw_cpu[index] =
                    ggml_reciprocal_lut_mixed_fp16_f32_REEX(denominator[index]);
                nr1_cpu[index] =
                    refine_reciprocal(denominator[index], raw_cpu[index]);
            }
        }

#ifdef GGML_CUDA
        if (run_cuda) {
            if (!ggml_cuda_reex_lut_test_launch(
                    0, GGML_CUDA_REEX_LUT_TEST_RECIPROCAL,
                    denominator.data(), raw_cuda.data(), batch_count)) {
                throw std::runtime_error("CUDA exhaustive reciprocal adapter failed");
            }
            if (!ggml_cuda_reex_div_test_launch(
                    0, GGML_CUDA_REEX_DIV_TEST_NR1,
                    one.data(), denominator.data(), nr1_cuda.data(), batch_count)) {
                throw std::runtime_error("CUDA exhaustive NR1 adapter failed");
            }
        }
#else
        if (run_cuda) {
            throw std::runtime_error("test binary was built without CUDA");
        }
#endif

        for (size_t index = 0; index < batch_count; ++index) {
            if (run_cpu) {
                update_reciprocal_bound_metrics(
                    &cpu_reciprocal, denominator[index],
                    raw_cpu[index], nr1_cpu[index]);
            }
            if (run_cuda) {
                update_reciprocal_bound_metrics(
                    &cuda_reciprocal, denominator[index],
                    raw_cuda[index], nr1_cuda[index]);
            }
            if (run_cpu && run_cuda) {
                raw_cpu_cuda_mismatches +=
                    f32_bits(raw_cpu[index]) != f32_bits(raw_cuda[index]);
                nr1_cpu_cuda_mismatches +=
                    f32_bits(nr1_cpu[index]) != f32_bits(nr1_cuda[index]);
            }
            const float bound_reciprocal =
                run_cpu ? nr1_cpu[index] : nr1_cuda[index];
            const double residual_u24 = std::fabs(
                (1.0 - (double) denominator[index] *
                 (double) bound_reciprocal) * 0x1p24);
            if (residual_u24 >= 1.0) {
                exceptional_denominator_bits.push_back(
                    f32_bits(denominator[index]));
            }
        }

        const size_t pair_count = batch_count * quotient_bound_pattern_count;
        pair_numerator.resize(pair_count);
        pair_denominator.resize(pair_count);
        if (run_cpu) {
            pair_cpu.resize(pair_count);
        }
        if (run_cuda) {
            pair_cuda.resize(pair_count);
        }
        for (size_t pattern = 0; pattern < quotient_bound_pattern_count; ++pattern) {
            for (size_t index = 0; index < batch_count; ++index) {
                const size_t pair_index = pattern * batch_count + index;
                const uint32_t numerator_bits = quotient_bound_numerator_bits(
                    pattern, f32_bits(denominator[index]));
                pair_numerator[pair_index] = f32_from_bits(numerator_bits);
                pair_denominator[pair_index] = denominator[index];
                if (run_cpu) {
                    pair_cpu[pair_index] =
                        mul_f32_rn(pair_numerator[pair_index], nr1_cpu[index]);
                }
            }
        }

#ifdef GGML_CUDA
        if (run_cuda && !ggml_cuda_reex_div_test_launch(
                0, GGML_CUDA_REEX_DIV_TEST_NORM_NR1,
                pair_numerator.data(), pair_denominator.data(),
                pair_cuda.data(), pair_count)) {
            throw std::runtime_error("CUDA exhaustive quotient adapter failed");
        }
#endif

        for (size_t pattern = 0; pattern < quotient_bound_pattern_count; ++pattern) {
            for (size_t index = 0; index < batch_count; ++index) {
                const size_t pair_index = pattern * batch_count + index;
                if (run_cpu) {
                    update_quotient_bound_metrics(
                        &cpu_quotient[pattern], pair_numerator[pair_index],
                        pair_denominator[pair_index], pair_cpu[pair_index]);
                }
                if (run_cuda) {
                    update_quotient_bound_metrics(
                        &cuda_quotient[pattern], pair_numerator[pair_index],
                        pair_denominator[pair_index], pair_cuda[pair_index]);
                }
                if (run_cpu && run_cuda) {
                    quotient_cpu_cuda_mismatches +=
                        f32_bits(pair_cpu[pair_index]) !=
                        f32_bits(pair_cuda[pair_index]);
                }
            }
        }
    }

    // 对归一化尾数，严格残差界 |1 - b*r| < 2^-24 足以保证 RN(a*r) 与 RN(a/b)
    // 最多相邻一个 FP32 值。若某个分母达到或越过该界，则穷举它的全部 numerator，
    // 避免等号情形被充分条件证明或上面的定向 numerator 模式遗漏。
    quotient_bound_metrics cpu_exceptional = {};
    quotient_bound_metrics cuda_exceptional = {};
    uint64_t exceptional_cpu_cuda_mismatches = 0;
    for (uint32_t denominator_bits : exceptional_denominator_bits) {
        const float exceptional_denominator = f32_from_bits(denominator_bits);
        const float raw_reciprocal =
            ggml_reciprocal_lut_mixed_fp16_f32_REEX(exceptional_denominator);
        const float cpu_nr1_reciprocal =
            refine_reciprocal(exceptional_denominator, raw_reciprocal);
        for (size_t base = 0; base < full_mantissa_count; base += batch_capacity) {
            const size_t batch_count =
                std::min(batch_capacity, full_mantissa_count - base);
            pair_numerator.resize(batch_count);
            pair_denominator.assign(batch_count, exceptional_denominator);
            if (run_cpu) {
                pair_cpu.resize(batch_count);
            }
            if (run_cuda) {
                pair_cuda.resize(batch_count);
            }
            for (size_t index = 0; index < batch_count; ++index) {
                pair_numerator[index] = f32_from_bits(
                    0x3f800000U + (uint32_t) (base + index));
                if (run_cpu) {
                    pair_cpu[index] =
                        mul_f32_rn(pair_numerator[index], cpu_nr1_reciprocal);
                }
            }
#ifdef GGML_CUDA
            if (run_cuda && !ggml_cuda_reex_div_test_launch(
                    0, GGML_CUDA_REEX_DIV_TEST_NORM_NR1,
                    pair_numerator.data(), pair_denominator.data(),
                    pair_cuda.data(), batch_count)) {
                throw std::runtime_error(
                    "CUDA exceptional-denominator quotient adapter failed");
            }
#endif
            for (size_t index = 0; index < batch_count; ++index) {
                if (run_cpu) {
                    update_quotient_bound_metrics(
                        &cpu_exceptional, pair_numerator[index],
                        pair_denominator[index], pair_cpu[index]);
                }
                if (run_cuda) {
                    update_quotient_bound_metrics(
                        &cuda_exceptional, pair_numerator[index],
                        pair_denominator[index], pair_cuda[index]);
                }
                if (run_cpu && run_cuda) {
                    exceptional_cpu_cuda_mismatches +=
                        f32_bits(pair_cpu[index]) != f32_bits(pair_cuda[index]);
                }
            }
        }
    }

    if (run_cpu) {
        print_reciprocal_bound_metrics(label, "cpu", cpu_reciprocal);
        for (size_t pattern = 0; pattern < quotient_bound_pattern_count; ++pattern) {
            print_quotient_bound_metrics(
                label, "cpu", pattern, cpu_quotient[pattern]);
        }
    }
    if (run_cuda) {
        print_reciprocal_bound_metrics(label, "cuda", cuda_reciprocal);
        for (size_t pattern = 0; pattern < quotient_bound_pattern_count; ++pattern) {
            print_quotient_bound_metrics(
                label, "cuda", pattern, cuda_quotient[pattern]);
        }
    }
    if (run_cpu && run_cuda) {
        std::printf(
            "BOUND_CROSSCHECK label=%s raw_mismatches=%llu nr1_mismatches=%llu "
            "quotient_mismatches=%llu\n",
            label,
            (unsigned long long) raw_cpu_cuda_mismatches,
            (unsigned long long) nr1_cpu_cuda_mismatches,
            (unsigned long long) quotient_cpu_cuda_mismatches);
    }
    if (run_cpu) {
        std::printf(
            "BOUND_EXCEPTIONAL label=%s backend=cpu denominators=%zu pairs=%llu "
            "exact=%llu gt_one_ulp=%llu ulp_max=%llu worst_a=%08x worst_b=%08x "
            "worst_candidate=%08x worst_ref=%08x\n",
            label, exceptional_denominator_bits.size(),
            (unsigned long long) cpu_exceptional.pair_count,
            (unsigned long long) cpu_exceptional.exact_count,
            (unsigned long long) cpu_exceptional.candidate_gt_one_ulp,
            (unsigned long long) cpu_exceptional.max_ulp,
            cpu_exceptional.worst_numerator_bits,
            cpu_exceptional.worst_denominator_bits,
            cpu_exceptional.worst_candidate_bits,
            cpu_exceptional.worst_reference_bits);
    }
    if (run_cuda) {
        std::printf(
            "BOUND_EXCEPTIONAL label=%s backend=cuda denominators=%zu pairs=%llu "
            "exact=%llu gt_one_ulp=%llu ulp_max=%llu worst_a=%08x worst_b=%08x "
            "worst_candidate=%08x worst_ref=%08x\n",
            label, exceptional_denominator_bits.size(),
            (unsigned long long) cuda_exceptional.pair_count,
            (unsigned long long) cuda_exceptional.exact_count,
            (unsigned long long) cuda_exceptional.candidate_gt_one_ulp,
            (unsigned long long) cuda_exceptional.max_ulp,
            cuda_exceptional.worst_numerator_bits,
            cuda_exceptional.worst_denominator_bits,
            cuda_exceptional.worst_candidate_bits,
            cuda_exceptional.worst_reference_bits);
    }
    if (run_cpu && run_cuda) {
        std::printf(
            "BOUND_EXCEPTIONAL_CROSSCHECK label=%s quotient_mismatches=%llu\n",
            label, (unsigned long long) exceptional_cpu_cuda_mismatches);
    }
}

static bool is_rn_study_variant(const char * name) {
    return strcmp(name, "norm_nr1_qcomp") == 0 ||
           strcmp(name, "norm_nr1_qcomp_f32x2") == 0 ||
           strcmp(name, "norm_nr1_qcomp_f64") == 0 ||
           strcmp(name, "norm_nr1_exact") == 0 ||
           strcmp(name, "norm_nr1_qcomp_exact") == 0 ||
           strcmp(name, "norm_nr1_exact1") == 0;
}

static bool variant_selected(
        const std::string & selection, const char * name) {
    return selection == "all" || selection == name ||
           (selection == "rn-study" && is_rn_study_variant(name));
}

static void usage(const char * program) {
    std::fprintf(stderr,
        "usage: %s [--samples N] [--label NAME] [--backend cpu|cuda|both] "
        "[--suite normalized|safe-wide|wide|subnormal-focus|overflow-focus|"
        "full-finite|edge|rn-boundary|nr1-bound|all] "
        "[--variant NAME|rn-study|all]\n",
        program);
}

} // namespace

int main(int argc, char ** argv) {
    size_t samples = 1U << 20;
    std::string label = "reex-div";
    std::string backend_selection = "both";
    std::string suite_selection = "normalized";
    std::string variant_selection = "all";

    for (int index = 1; index < argc; ++index) {
        if (strcmp(argv[index], "--samples") == 0 && index + 1 < argc) {
            samples = std::stoull(argv[++index]);
        } else if (strcmp(argv[index], "--label") == 0 && index + 1 < argc) {
            label = argv[++index];
        } else if (strcmp(argv[index], "--backend") == 0 && index + 1 < argc) {
            backend_selection = argv[++index];
        } else if (strcmp(argv[index], "--suite") == 0 && index + 1 < argc) {
            suite_selection = argv[++index];
        } else if (strcmp(argv[index], "--variant") == 0 && index + 1 < argc) {
            variant_selection = argv[++index];
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (samples == 0 ||
        (backend_selection != "cpu" && backend_selection != "cuda" &&
         backend_selection != "both") ||
        (suite_selection != "normalized" && suite_selection != "safe-wide" &&
         suite_selection != "wide" && suite_selection != "subnormal-focus" &&
         suite_selection != "overflow-focus" && suite_selection != "full-finite" &&
         suite_selection != "edge" && suite_selection != "rn-boundary" &&
         suite_selection != "nr1-bound" &&
         suite_selection != "all")) {
        usage(argv[0]);
        return 2;
    }

    bool known_variant =
        variant_selection == "all" || variant_selection == "rn-study";
    for (const experiment_variant & variant : experiment_variants) {
        known_variant = known_variant || variant_selection == variant.name;
    }
    if (!known_variant) {
        usage(argv[0]);
        return 2;
    }

    try {
        ggml_init_trigonometric_lut_REEX();
        if (suite_selection == "nr1-bound") {
            run_nr1_bound_scan(label.c_str(), backend_selection, samples);
            return 0;
        }
        std::vector<std::string> suites;
        if (suite_selection == "all") {
            suites = {
                "normalized", "safe-wide", "wide", "subnormal-focus",
                "overflow-focus", "full-finite", "edge", "rn-boundary",
            };
        } else {
            suites = { suite_selection };
        }

        for (const std::string & suite : suites) {
            const experiment_data data = make_experiment_data(suite, samples);
            const size_t suite_samples = data.reference.size();

            if (backend_selection == "cpu" || backend_selection == "both") {
                ggml_backend_t cpu = ggml_backend_cpu_init();
                if (cpu == nullptr) {
                    throw std::runtime_error("CPU backend unavailable");
                }
                const std::vector<float> graph_production = compute_div(cpu, data);
                const std::vector<float> adapter_production =
                    compute_div_variant_cpu(data, experiment_variants[0]);
                require_graph_adapter_equal(
                    graph_production, adapter_production,
                    "CPU graph/adapter production DIV");
                if (variant_selected(variant_selection, "production")) {
                    print_metrics(
                        label.c_str(), suite.c_str(), "production", "cpu", suite_samples,
                        calculate_metrics(graph_production, data.reference));
                }
                for (const experiment_variant & variant : experiment_variants) {
                    if (strcmp(variant.name, "production") == 0 ||
                        !variant_selected(variant_selection, variant.name)) {
                        continue;
                    }
                    const std::vector<float> actual = compute_div_variant_cpu(data, variant);
                    print_metrics(
                        label.c_str(), suite.c_str(), variant.name, "cpu", suite_samples,
                        calculate_metrics(actual, data.reference));
                }
                ggml_backend_free(cpu);
            }

            if (backend_selection == "cuda" || backend_selection == "both") {
#ifdef GGML_CUDA
                ggml_backend_t cuda = ggml_backend_cuda_init(0);
                if (cuda == nullptr || !ggml_backend_is_cuda(cuda)) {
                    throw std::runtime_error("CUDA backend unavailable");
                }
                const std::vector<float> graph_production = compute_div(cuda, data);
                const std::vector<float> adapter_production =
                    compute_div_variant_cuda(data, experiment_variants[0]);
                require_graph_adapter_equal(
                    graph_production, adapter_production,
                    "CUDA graph/adapter production DIV");
                if (variant_selected(variant_selection, "production")) {
                    print_metrics(
                        label.c_str(), suite.c_str(), "production", "cuda", suite_samples,
                        calculate_metrics(graph_production, data.reference));
                }
                for (const experiment_variant & variant : experiment_variants) {
                    if (strcmp(variant.name, "production") == 0 ||
                        !variant_selected(variant_selection, variant.name)) {
                        continue;
                    }
                    const std::vector<float> actual = compute_div_variant_cuda(data, variant);
                    print_metrics(
                        label.c_str(), suite.c_str(), variant.name, "cuda", suite_samples,
                        calculate_metrics(actual, data.reference));
                }
                ggml_backend_free(cuda);
#else
                throw std::runtime_error("test binary was built without CUDA");
#endif
            }
        }
    } catch (const std::exception & error) {
        std::fprintf(stderr, "test-reex-div-precision: %s\n", error.what());
        return 1;
    }
    return 0;
}
