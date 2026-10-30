/**
 * Shared ADA300 mixed-FP16 LUT definitions.
 *
 * The generated header contains FP32 thresholds and coefficients for
 * 16-, 31-, and 63-segment layouts. GGML_REEX_LUT_SEGMENTS (see
 * reex/ggml-reex-lut-config.h) selects the branch at compile time.
 * Override: -DGGML_REEX_LUT_SEGMENTS=63
 *
 * Each LUT core performs separate FP32 multiply/add operations. By default the
 * core output is rounded to FP16 before operator-specific reconstruction;
 * GGML_REEX_LUT_FP32_OUTPUT keeps it in FP32 instead.
 */
#pragma once

#ifdef GGML_REEX_LUT

#include "ggml.h"
#include "reex/ggml-reex-lut-config.h"

#define GGML_REEX_TWO_PI_D  6.283185307179586476925286766559
#define GGML_REEX_HALF_PI_D 1.5707963267948966192313216916398
#define GGML_REEX_LOG2_E_D  1.4426950408889634073599246810019

GGML_API bool ggml_trig_lut_initialized;

#ifdef __cplusplus
extern "C" {
#endif

GGML_API void ggml_init_trigonometric_lut_REEX(void);

#ifdef __cplusplus
}
#endif

#endif /* GGML_REEX_LUT */
