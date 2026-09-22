#ifdef GGML_REEX_LUT

#include "reex_lut_direct.h"
#include "reex_lut_core.h"
#include "reex_div.h"
#include "reex_lut_normalized.h"
#ifndef GGML_REEX_LUT_SFU
#include "reex/ggml-reex-lut-data.h"
#endif

#include <cmath>
#include <limits>

#ifdef GGML_REEX_LUT_SFU
#include "reex/ggml-reex-sfu-lut.h"
#endif

#if !defined(GGML_REEX_LUT_NATIVE_EXP) && !defined(GGML_REEX_LUT_SFU)
static inline float exp2_core_mixed_fp16(float fraction) {
    const ggml_reex_lut_table table = {
        ggml_reex_exponential_fp32_compare_max, ggml_reex_exponential_fp32_a,
        ggml_reex_exponential_fp32_b, ggml_reex_exponential_fp32_c,
    };
    return ggml_reex_lut_core_eval(fraction, table);
}
#endif

float ggml_exp_lut_mixed_fp16_f32_REEX(float x) {
#ifdef GGML_REEX_LUT_NATIVE_EXP
    return std::exp(x);
#elif defined(GGML_REEX_LUT_SFU)
    return ggml_reex_sfu_expf(x);
#else
    if (std::isnan(x)) {
        return x;
    }
    if (std::isinf(x)) {
        return x > 0.0f ? std::numeric_limits<float>::infinity() : 0.0f;
    }

    const double reduced = static_cast<double>(x) * GGML_REEX_LOG2_E_D;
    if (reduced > 1024.0) {
        return std::numeric_limits<float>::infinity();
    }
    if (reduced < -1075.0) {
        return 0.0f;
    }

    double exponent_d = std::floor(reduced);
    float fraction = static_cast<float>(reduced - exponent_d);
    if (fraction >= 1.0f) {
        fraction = 0.0f;
        exponent_d += 1.0;
    }
    fraction = std::max(0.0f, std::min(std::nextafter(1.0f, 0.0f), fraction));

    const float core = exp2_core_mixed_fp16(fraction);
    const double reconstructed = std::ldexp(static_cast<double>(core), static_cast<int>(exponent_d));
    return static_cast<float>(reconstructed);
#endif
}

float ggml_sigmoid_lut_mixed_fp16_f32_REEX(float x) {
#ifdef GGML_REEX_LUT_SFU_TANH
    return ggml_reex_sfu_sigmoidf(x);
#else
    const float exp_neg = ggml_exp_lut_mixed_fp16_f32_REEX(-x);
    const float denominator = 1.0f + exp_neg;
    return ggml_div_lut_f32_REEX(1.0f, denominator);
#endif
}

float ggml_silu_lut_mixed_fp16_f32_REEX(float x) {
    return x * ggml_sigmoid_lut_mixed_fp16_f32_REEX(x);
}

float ggml_tanh_lut_mixed_fp16_f32_REEX(float x) {
#ifdef GGML_REEX_LUT_SFU_TANH
    return ggml_reex_sfu_tanhf(x);
#else
    return 2.0f * ggml_sigmoid_lut_mixed_fp16_f32_REEX(2.0f * x) - 1.0f;
#endif
}

#endif /* GGML_REEX_LUT */
