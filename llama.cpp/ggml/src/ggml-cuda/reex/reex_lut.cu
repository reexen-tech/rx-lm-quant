#ifdef GGML_USE_REEX

#include "reex_lut.cuh"
#include "reex_lut_test.h"

#include <cuda_runtime.h>

static __global__ void ggml_cuda_reex_lut_test_kernel(
        const float * input, float * output, size_t count, int op) {
    const size_t index = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    if (op == GGML_CUDA_REEX_LUT_TEST_RECIPROCAL) {
        output[index] = ggml_cuda_reciprocal_lut_mixed_fp16_reex(input[index]);
    } else {
        output[index] = ggml_cuda_rsqrt_lut_mixed_fp16_reex(input[index]);
    }
}

static __device__ __forceinline__ float ggml_cuda_reex_div_test_fma_rn(
        float a, float b, float c) {
    float result;
    asm("fma.rn.f32 %0, %1, %2, %3;"
        : "=f"(result) : "f"(a), "f"(b), "f"(c));
    return result;
}

static __device__ __forceinline__ float ggml_cuda_reex_div_test_refine(
        float denominator, float reciprocal) {
    const float residual =
        ggml_cuda_reex_div_test_fma_rn(-denominator, reciprocal, 1.0f);
    return ggml_cuda_reex_div_test_fma_rn(reciprocal, residual, reciprocal);
}

static __device__ __forceinline__ float ggml_cuda_reex_div_test_pack_scaled_rne(
        float magnitude, int exponent_delta, uint32_t sign_bits) {
    const uint32_t magnitude_bits = __float_as_uint(magnitude) & 0x7fffffffU;
    const uint32_t exponent_bits = (magnitude_bits >> 23) & 0xffU;
    if (magnitude_bits == 0) {
        return __uint_as_float(sign_bits);
    }
    if (exponent_bits == 0xffU) {
        return __uint_as_float(sign_bits | magnitude_bits);
    }

    const uint32_t significand = 0x00800000U | (magnitude_bits & 0x007fffffU);
    const int scaled_exponent = (int) exponent_bits - 127 + exponent_delta;
    if (scaled_exponent > 127) {
        return __uint_as_float(sign_bits | 0x7f800000U);
    }
    if (scaled_exponent >= -126) {
        return __uint_as_float(
            sign_bits | ((uint32_t) (scaled_exponent + 127) << 23) |
            (significand & 0x007fffffU));
    }

    const int shift = -126 - scaled_exponent;
    if (shift > 24) {
        return __uint_as_float(sign_bits);
    }

    uint32_t rounded = significand >> shift;
    const uint32_t mask = (1U << shift) - 1U;
    const uint32_t remainder = significand & mask;
    const uint32_t halfway = 1U << (shift - 1);
    if (remainder > halfway || (remainder == halfway && (rounded & 1U) != 0)) {
        ++rounded;
    }
    return __uint_as_float(sign_bits | rounded);
}

struct ggml_cuda_reex_f32_expansion {
    float hi;
    float lo;
};

static __device__ __forceinline__ ggml_cuda_reex_f32_expansion
ggml_cuda_reex_div_test_qcomp_f32x2(
        float quotient, float reciprocal, float remainder) {
    const float product_hi =
        ggml_cuda_fmul_rn_ieee_reex(reciprocal, remainder);
    const float product_lo = ggml_cuda_reex_div_test_fma_rn(
        reciprocal, remainder, -product_hi);

    const float sum = ggml_cuda_fadd_rn_ieee_reex(quotient, product_hi);
    const float virtual_product =
        ggml_cuda_fadd_rn_ieee_reex(sum, -quotient);
    const float sum_error = ggml_cuda_fadd_rn_ieee_reex(
        ggml_cuda_fadd_rn_ieee_reex(
            quotient,
            -ggml_cuda_fadd_rn_ieee_reex(sum, -virtual_product)),
        ggml_cuda_fadd_rn_ieee_reex(product_hi, -virtual_product));
    const float expansion_tail =
        ggml_cuda_fadd_rn_ieee_reex(sum_error, product_lo);

    const float hi = ggml_cuda_reex_div_test_fma_rn(
        reciprocal, remainder, quotient);
    const float lo = ggml_cuda_fadd_rn_ieee_reex(
        ggml_cuda_fadd_rn_ieee_reex(sum, -hi), expansion_tail);
    return { hi, lo };
}

static __device__ __forceinline__ float
ggml_cuda_reex_div_test_pack_scaled_f32x2_rne(
        float magnitude_hi, float magnitude_lo,
        int exponent_delta, uint32_t sign_bits) {
    const uint32_t magnitude_bits = __float_as_uint(magnitude_hi) & 0x7fffffffU;
    const uint32_t exponent_bits = (magnitude_bits >> 23) & 0xffU;
    if (magnitude_bits == 0 || exponent_bits == 0xffU) {
        return ggml_cuda_reex_div_test_pack_scaled_rne(
            magnitude_hi, exponent_delta, sign_bits);
    }

    const uint32_t significand = 0x00800000U | (magnitude_bits & 0x007fffffU);
    const int scaled_exponent = (int) exponent_bits - 127 + exponent_delta;
    if (scaled_exponent >= -126 || scaled_exponent < -150) {
        return ggml_cuda_reex_div_test_pack_scaled_rne(
            magnitude_hi, exponent_delta, sign_bits);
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
    return __uint_as_float(sign_bits | rounded);
}

static __device__ __forceinline__ float
ggml_cuda_reex_div_test_pack_scaled_f64_rne(
        double magnitude, int exponent_delta, uint32_t sign_bits) {
    const uint64_t bits =
        (uint64_t) __double_as_longlong(magnitude) & 0x7fffffffffffffffULL;
    const uint32_t exponent_bits = (uint32_t) (bits >> 52);
    if (bits == 0) {
        return __uint_as_float(sign_bits);
    }
    if (exponent_bits == 0x7ffU) {
        return __uint_as_float(sign_bits | 0x7f800000U);
    }

    const uint64_t significand =
        0x0010000000000000ULL | (bits & 0x000fffffffffffffULL);
    int scaled_exponent = (int) exponent_bits - 1023 + exponent_delta;
    if (scaled_exponent > 127) {
        return __uint_as_float(sign_bits | 0x7f800000U);
    }

    int shift;
    if (scaled_exponent >= -126) {
        shift = 52 - 23;
    } else {
        shift = 52 - scaled_exponent - 149;
        if (shift > 53) {
            return __uint_as_float(sign_bits);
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
                return __uint_as_float(sign_bits | 0x7f800000U);
            }
        }
        return __uint_as_float(
            sign_bits | ((uint32_t) (scaled_exponent + 127) << 23) |
            ((uint32_t) rounded & 0x007fffffU));
    }
    return __uint_as_float(sign_bits | (uint32_t) rounded);
}

struct ggml_cuda_reex_exact_dyadic {
    uint32_t significand;
    int exponent;
};

static __device__ __forceinline__ ggml_cuda_reex_exact_dyadic
ggml_cuda_reex_unpack_positive_f32_exact(uint32_t magnitude_bits) {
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

static __device__ __forceinline__ int ggml_cuda_reex_compare_scaled_u64(
        uint64_t lhs, int lhs_exponent,
        uint64_t rhs, int rhs_exponent) {
    const int lhs_msb = 63 - __clzll(lhs);
    const int rhs_msb = 63 - __clzll(rhs);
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

static __device__ __forceinline__ int
ggml_cuda_reex_compare_positive_quotient_to_dyadic(
        uint32_t numerator_magnitude,
        uint32_t denominator_magnitude,
        uint64_t dyadic_significand,
        int dyadic_exponent) {
    const ggml_cuda_reex_exact_dyadic numerator =
        ggml_cuda_reex_unpack_positive_f32_exact(numerator_magnitude);
    const ggml_cuda_reex_exact_dyadic denominator =
        ggml_cuda_reex_unpack_positive_f32_exact(denominator_magnitude);
    return ggml_cuda_reex_compare_scaled_u64(
        numerator.significand, numerator.exponent - denominator.exponent,
        (uint64_t) denominator.significand * dyadic_significand,
        dyadic_exponent);
}

static __device__ __forceinline__ void ggml_cuda_reex_adjacent_midpoint(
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
        // Minimum normal and maximum subnormal share one ulp; unlike every
        // other power-of-two boundary, the lower spacing is not halved.
        *midpoint_significand = 2ULL * significand - 1ULL;
        *midpoint_exponent = exponent - 1;
        return;
    }

    *midpoint_significand = 4ULL * significand - 1ULL;
    *midpoint_exponent = exponent - 2;
}

static __device__ __forceinline__ uint32_t
ggml_cuda_reex_correct_rn_candidate_once(
        uint32_t numerator_magnitude,
        uint32_t denominator_magnitude,
        uint32_t candidate_bits) {
    if (candidate_bits == 0) {
        const int midpoint_comparison =
            ggml_cuda_reex_compare_positive_quotient_to_dyadic(
                numerator_magnitude, denominator_magnitude, 1, -150);
        return midpoint_comparison > 0 ? 1U : 0U;
    }
    if (candidate_bits >= 0x7f800000U) {
        const int midpoint_comparison =
            ggml_cuda_reex_compare_positive_quotient_to_dyadic(
                numerator_magnitude, denominator_magnitude,
                0x01ffffffU, 103);
        return midpoint_comparison >= 0 ? 0x7f800000U : 0x7f7fffffU;
    }

    const ggml_cuda_reex_exact_dyadic candidate =
        ggml_cuda_reex_unpack_positive_f32_exact(candidate_bits);
    const int candidate_comparison =
        ggml_cuda_reex_compare_positive_quotient_to_dyadic(
            numerator_magnitude, denominator_magnitude,
            candidate.significand, candidate.exponent);
    if (candidate_comparison == 0) {
        return candidate_bits;
    }

    const bool upward = candidate_comparison > 0;
    uint64_t midpoint_significand;
    int midpoint_exponent;
    ggml_cuda_reex_adjacent_midpoint(
        candidate_bits, upward, &midpoint_significand, &midpoint_exponent);
    const int midpoint_comparison =
        ggml_cuda_reex_compare_positive_quotient_to_dyadic(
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

static __device__ __forceinline__ uint32_t ggml_cuda_reex_correct_rn_candidate(
        uint32_t numerator_magnitude,
        uint32_t denominator_magnitude,
        uint32_t candidate_bits) {
    for (int step = 0; step < 16; ++step) {
        const uint32_t corrected = ggml_cuda_reex_correct_rn_candidate_once(
            numerator_magnitude, denominator_magnitude, candidate_bits);
        if (corrected == candidate_bits) {
            break;
        }
        candidate_bits = corrected;
    }
    return candidate_bits;
}

static __device__ __forceinline__ float ggml_cuda_reex_div_test_normalized(
        float numerator, float denominator, int mode) {
    const uint32_t numerator_bits = __float_as_uint(numerator);
    const uint32_t denominator_bits = __float_as_uint(denominator);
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
        return __uint_as_float(0x7fc00000U);
    }
    if (numerator_inf || denominator_zero) {
        return __uint_as_float(result_sign | 0x7f800000U);
    }
    if (numerator_zero || denominator_inf) {
        return __uint_as_float(result_sign);
    }

    float numerator_mantissa;
    float denominator_mantissa;
    int numerator_exponent;
    int denominator_exponent;
    ggml_cuda_normalize_to_1_2_reex(
        __uint_as_float(numerator_magnitude),
        &numerator_mantissa, &numerator_exponent);
    ggml_cuda_normalize_to_1_2_reex(
        __uint_as_float(denominator_magnitude),
        &denominator_mantissa, &denominator_exponent);

    float reciprocal =
        ggml_cuda_reciprocal_lut_mixed_fp16_reex(denominator_mantissa);
    const int nr_steps = mode == GGML_CUDA_REEX_DIV_TEST_NORM_FAST ? 0 :
                         mode == GGML_CUDA_REEX_DIV_TEST_NORM_NR2_QCOMP ? 2 : 1;
    const int quotient_compensation_steps =
        mode == GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP2 ? 2 :
        (mode == GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP ||
         mode == GGML_CUDA_REEX_DIV_TEST_NORM_NR2_QCOMP ||
         mode == GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP_F32X2 ||
         mode == GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP_F64 ||
         mode == GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP_EXACT ? 1 : 0);
    const bool use_f32x2 =
        mode == GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP_F32X2;
    const bool use_f64 =
        mode == GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP_F64;
    const bool use_exact_select =
        mode == GGML_CUDA_REEX_DIV_TEST_NORM_NR1_EXACT ||
        mode == GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP_EXACT ||
        mode == GGML_CUDA_REEX_DIV_TEST_NORM_NR1_EXACT_ONCE;
    const bool use_exact_select_once =
        mode == GGML_CUDA_REEX_DIV_TEST_NORM_NR1_EXACT_ONCE;

    for (int step = 0; step < nr_steps; ++step) {
        reciprocal =
            ggml_cuda_reex_div_test_refine(denominator_mantissa, reciprocal);
    }

    if (use_f64) {
        const double quotient_product = __dmul_rn(
            (double) numerator_mantissa, (double) reciprocal);
        const double remainder = __fma_rn(
            -(double) denominator_mantissa,
            quotient_product,
            (double) numerator_mantissa);
        const double quotient = __fma_rn(
            (double) reciprocal, remainder, quotient_product);
        return ggml_cuda_reex_div_test_pack_scaled_f64_rne(
            quotient, numerator_exponent - denominator_exponent, result_sign);
    }

    float quotient =
        ggml_cuda_fmul_rn_ieee_reex(numerator_mantissa, reciprocal);
    float quotient_tail = 0.0f;
    for (int step = 0; step < quotient_compensation_steps; ++step) {
        const float remainder = ggml_cuda_reex_div_test_fma_rn(
            -denominator_mantissa, quotient, numerator_mantissa);
        if (use_f32x2) {
            const ggml_cuda_reex_f32_expansion expansion =
                ggml_cuda_reex_div_test_qcomp_f32x2(
                    quotient, reciprocal, remainder);
            quotient = expansion.hi;
            quotient_tail = expansion.lo;
        } else {
            quotient =
                ggml_cuda_reex_div_test_fma_rn(reciprocal, remainder, quotient);
        }
    }

    if (use_f32x2) {
        return ggml_cuda_reex_div_test_pack_scaled_f32x2_rne(
            quotient, quotient_tail,
            numerator_exponent - denominator_exponent, result_sign);
    }

    const float packed = ggml_cuda_reex_div_test_pack_scaled_rne(
        quotient, numerator_exponent - denominator_exponent, result_sign);
    if (use_exact_select) {
        const uint32_t candidate_magnitude =
            __float_as_uint(packed) & 0x7fffffffU;
        const uint32_t corrected_magnitude = use_exact_select_once ?
            ggml_cuda_reex_correct_rn_candidate_once(
                numerator_magnitude, denominator_magnitude, candidate_magnitude) :
            ggml_cuda_reex_correct_rn_candidate(
                numerator_magnitude, denominator_magnitude, candidate_magnitude);
        return __uint_as_float(result_sign | corrected_magnitude);
    }
    return packed;
}

static __global__ void ggml_cuda_reex_div_test_kernel(
        const float * numerator, const float * denominator,
        float * output, size_t count, int mode) {
    const size_t index = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }

    const float a = numerator[index];
    const float b = denominator[index];
    if (mode == GGML_CUDA_REEX_DIV_TEST_PRODUCTION) {
        output[index] = ggml_cuda_div_reex(a, b);
        return;
    }
    if (mode >= GGML_CUDA_REEX_DIV_TEST_NORM_FAST) {
        output[index] = ggml_cuda_reex_div_test_normalized(a, b, mode);
        return;
    }

    float reciprocal = ggml_cuda_reciprocal_lut_mixed_fp16_reex(b);

    const bool nr1 = mode == GGML_CUDA_REEX_DIV_TEST_NR1 ||
                     mode == GGML_CUDA_REEX_DIV_TEST_NR2 ||
                     mode == GGML_CUDA_REEX_DIV_TEST_NR1_QCOMP ||
                     mode == GGML_CUDA_REEX_DIV_TEST_NR2_QCOMP;
    const bool nr2 = mode == GGML_CUDA_REEX_DIV_TEST_NR2 ||
                     mode == GGML_CUDA_REEX_DIV_TEST_NR2_QCOMP;
    const bool quotient_compensation = mode == GGML_CUDA_REEX_DIV_TEST_NR1_QCOMP ||
                                       mode == GGML_CUDA_REEX_DIV_TEST_NR2_QCOMP;

    if (nr1) {
        reciprocal = ggml_cuda_reex_div_test_refine(b, reciprocal);
    }
    if (nr2) {
        reciprocal = ggml_cuda_reex_div_test_refine(b, reciprocal);
    }

    // The fast adapter must mirror production GGML_OP_DIV, including the
    // -use_fast_math FTZ behavior of its ordinary multiplication. Compensated
    // modes use explicit IEEE RN arithmetic so their range behavior is visible
    // independently of the global CUDA compiler flag.
    float quotient = mode == GGML_CUDA_REEX_DIV_TEST_FAST ?
        a * reciprocal : ggml_cuda_fmul_rn_ieee_reex(a, reciprocal);
    if (quotient_compensation) {
        const float remainder =
            ggml_cuda_reex_div_test_fma_rn(-b, quotient, a);
        quotient =
            ggml_cuda_reex_div_test_fma_rn(reciprocal, remainder, quotient);
    }
    output[index] = quotient;
}

bool ggml_cuda_reex_lut_test_launch(
        int device, enum ggml_cuda_reex_lut_test_op op,
        const float * input, float * output, size_t count) {
    if (input == nullptr || output == nullptr || count == 0 ||
        (op != GGML_CUDA_REEX_LUT_TEST_RECIPROCAL && op != GGML_CUDA_REEX_LUT_TEST_RSQRT)) {
        return false;
    }

    float * device_input = nullptr;
    float * device_output = nullptr;
    const size_t bytes = count * sizeof(float);
    if (cudaSetDevice(device) != cudaSuccess) {
        return false;
    }
    ggml_cuda_init_trigonometric_lut_REEX(device);
    if (cudaMalloc(&device_input, bytes) != cudaSuccess) {
        return false;
    }
    if (cudaMalloc(&device_output, bytes) != cudaSuccess) {
        cudaFree(device_input);
        return false;
    }

    bool ok = cudaMemcpy(device_input, input, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        const int block_size = 256;
        const int block_count = (int) ((count + block_size - 1) / block_size);
        ggml_cuda_reex_lut_test_kernel<<<block_count, block_size>>>(
            device_input, device_output, count, (int) op);
        ok = cudaGetLastError() == cudaSuccess;
    }
    if (ok) {
        ok = cudaMemcpy(output, device_output, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    cudaFree(device_output);
    cudaFree(device_input);
    return ok;
}

bool ggml_cuda_reex_div_test_launch(
        int device, enum ggml_cuda_reex_div_test_mode mode,
        const float * numerator, const float * denominator,
        float * output, size_t count) {
    if (numerator == nullptr || denominator == nullptr || output == nullptr || count == 0 ||
        mode < GGML_CUDA_REEX_DIV_TEST_FAST ||
        mode > GGML_CUDA_REEX_DIV_TEST_PRODUCTION) {
        return false;
    }

    float * device_numerator = nullptr;
    float * device_denominator = nullptr;
    float * device_output = nullptr;
    const size_t bytes = count * sizeof(float);
    if (cudaSetDevice(device) != cudaSuccess) {
        return false;
    }
    ggml_cuda_init_trigonometric_lut_REEX(device);
    if (cudaMalloc(&device_numerator, bytes) != cudaSuccess) {
        return false;
    }
    if (cudaMalloc(&device_denominator, bytes) != cudaSuccess) {
        cudaFree(device_numerator);
        return false;
    }
    if (cudaMalloc(&device_output, bytes) != cudaSuccess) {
        cudaFree(device_denominator);
        cudaFree(device_numerator);
        return false;
    }

    bool ok = cudaMemcpy(
        device_numerator, numerator, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        ok = cudaMemcpy(
            device_denominator, denominator, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok) {
        const int block_size = 256;
        const int block_count = (int) ((count + block_size - 1) / block_size);
        ggml_cuda_reex_div_test_kernel<<<block_count, block_size>>>(
            device_numerator, device_denominator, device_output, count, (int) mode);
        ok = cudaGetLastError() == cudaSuccess;
    }
    if (ok) {
        ok = cudaMemcpy(output, device_output, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    cudaFree(device_output);
    cudaFree(device_denominator);
    cudaFree(device_numerator);
    return ok;
}

#endif /* GGML_USE_REEX */
