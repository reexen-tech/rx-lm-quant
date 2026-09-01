#pragma once

#ifdef GGML_USE_REEX

#include "ggml-impl.h"

#include <limits>

struct ggml_reex_lut_table {
    const float * compare_max;
    const float * a;
    const float * b;
    const float * c;
};

static inline float ggml_reex_lut_core_output(float value) {
#ifdef GGML_REEX_LUT_FP32_OUTPUT
    return value;
#else
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(value));
#endif
}

static inline float ggml_reex_lut_core_eval(float x, const ggml_reex_lut_table & table) {
    for (int i = 0; i < GGML_LUT_NUM_SEGMENTS_REEX; ++i) {
        if (x <= table.compare_max[i] || i == GGML_LUT_NUM_SEGMENTS_REEX - 1) {
#ifdef GGML_REEX_LUT_QUADRATIC_FIT
            // Preserve the Python reference order: x*x, a*x2, b*x, ax2+bx, +c.
            volatile float x2 = x * x;
            volatile float ax2 = table.a[i] * x2;
            volatile float bx = table.b[i] * x;
            volatile float ax2_plus_bx = ax2 + bx;
            const float y = ax2_plus_bx + table.c[i];
#else
            volatile float product = table.b[i] * x;
            const float y = product + table.c[i];
#endif
            return ggml_reex_lut_core_output(y);
        }
    }
    return std::numeric_limits<float>::quiet_NaN();
}

#endif /* GGML_USE_REEX */
