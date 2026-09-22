#ifdef GGML_REEX_LUT

#include "reex_lut.h"
#include "reex_lut_core.h"
#ifndef GGML_REEX_LUT_SFU
#include "reex/ggml-reex-lut-data.h"
#endif

#ifdef GGML_REEX_LUT_SFU
#include "reex/ggml-reex-sfu-lut.h"
#endif

#include <cmath>
#include <limits>

#ifndef GGML_REEX_LUT_SFU
#ifndef GGML_REEX_LUT_NATIVE_SIN_COS
static inline float sin_core_mixed_fp16(float u) {
    const ggml_reex_lut_table table = {
        ggml_reex_sin_fp32_compare_max, ggml_reex_sin_fp32_a,
        ggml_reex_sin_fp32_b, ggml_reex_sin_fp32_c,
    };
    return ggml_reex_lut_core_eval(u, table);
}

static inline float sin_like_mixed_fp16(float x, double phase) {
#ifndef NDEBUG
    GGML_ASSERT(ggml_trig_lut_initialized && "REEX LUT not initialized");
#endif
    if (!std::isfinite(x)) {
        return std::numeric_limits<float>::quiet_NaN();
    }

    double theta = std::fmod(static_cast<double>(x) + phase, GGML_REEX_TWO_PI_D);
    if (theta < 0.0) {
        theta += GGML_REEX_TWO_PI_D;
    }
    if (theta >= GGML_REEX_TWO_PI_D) {
        theta = 0.0;
    }

    int quadrant = static_cast<int>(std::floor(theta / GGML_REEX_HALF_PI_D));
    quadrant = std::max(0, std::min(3, quadrant));
    const double remainder = theta - static_cast<double>(quadrant) * GGML_REEX_HALF_PI_D;
    const double folded = (quadrant & 1) ? GGML_REEX_HALF_PI_D - remainder : remainder;
    const float u = static_cast<float>(std::max(0.0, std::min(GGML_REEX_HALF_PI_D, folded)));
    const float core = sin_core_mixed_fp16(u);
    return quadrant <= 1 ? core : -core;
}
#endif /* GGML_REEX_LUT_NATIVE_SIN_COS */
#endif /* GGML_REEX_LUT_SFU */

float ggml_sin_lut_mixed_fp16_f32_REEX(float x) {
#ifdef GGML_REEX_LUT_NATIVE_SIN_COS
    return std::sin(x);
#elif defined(GGML_REEX_LUT_SFU)
    return ggml_reex_sfu_sinf(x);
#else
    return sin_like_mixed_fp16(x, 0.0);
#endif
}

float ggml_cos_lut_mixed_fp16_f32_REEX(float x) {
#ifdef GGML_REEX_LUT_NATIVE_SIN_COS
    return std::cos(x);
#elif defined(GGML_REEX_LUT_SFU)
    return ggml_reex_sfu_cosf(x);
#else
    return sin_like_mixed_fp16(x, GGML_REEX_HALF_PI_D);
#endif
}

#endif /* GGML_REEX_LUT */
