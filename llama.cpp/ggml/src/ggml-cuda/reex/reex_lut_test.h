#pragma once

#include "ggml-backend.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ggml_cuda_reex_lut_test_op {
    GGML_CUDA_REEX_LUT_TEST_RECIPROCAL = 0,
    GGML_CUDA_REEX_LUT_TEST_RSQRT = 1,
};

enum ggml_cuda_reex_div_test_mode {
    GGML_CUDA_REEX_DIV_TEST_FAST = 0,
    GGML_CUDA_REEX_DIV_TEST_NR1 = 1,
    GGML_CUDA_REEX_DIV_TEST_NR2 = 2,
    GGML_CUDA_REEX_DIV_TEST_NR1_QCOMP = 3,
    GGML_CUDA_REEX_DIV_TEST_NR2_QCOMP = 4,
    GGML_CUDA_REEX_DIV_TEST_NORM_FAST = 5,
    GGML_CUDA_REEX_DIV_TEST_NORM_NR1 = 6,
    GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP = 7,
    GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP2 = 8,
    GGML_CUDA_REEX_DIV_TEST_NORM_NR2_QCOMP = 9,
    GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP_F32X2 = 10,
    GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP_F64 = 11,
    GGML_CUDA_REEX_DIV_TEST_NORM_NR1_EXACT = 12,
    GGML_CUDA_REEX_DIV_TEST_NORM_NR1_QCOMP_EXACT = 13,
    GGML_CUDA_REEX_DIV_TEST_NORM_NR1_EXACT_ONCE = 14,
    GGML_CUDA_REEX_DIV_TEST_PRODUCTION = 15,
};

GGML_BACKEND_API bool ggml_cuda_reex_lut_test_launch(
    int device, enum ggml_cuda_reex_lut_test_op op,
    const float * input, float * output, size_t count);

GGML_BACKEND_API bool ggml_cuda_reex_div_test_launch(
    int device, enum ggml_cuda_reex_div_test_mode mode,
    const float * numerator, const float * denominator,
    float * output, size_t count);

#ifdef __cplusplus
}
#endif
