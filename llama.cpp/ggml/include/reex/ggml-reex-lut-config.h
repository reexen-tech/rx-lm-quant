/**
 * ADA300 REEX LUT configuration.
 *
 * Override before including generated tables:
 *   -DGGML_REEX_LUT_SEGMENTS=63
 *
 * ggml-reex-lut-data.h selects linear or quadratic 16-, 31-, and 63-segment
 * FP32-coefficient tables; this macro selects the segment branch at compile time.
 */
#pragma once

#ifdef GGML_REEX_LUT

#ifndef GGML_REEX_LUT_SEGMENTS
#define GGML_REEX_LUT_SEGMENTS 16
#endif

#if GGML_REEX_LUT_SEGMENTS != 16 && GGML_REEX_LUT_SEGMENTS != 31 && GGML_REEX_LUT_SEGMENTS != 63
#error "GGML_REEX_LUT_SEGMENTS must be 16, 31, or 63"
#endif

#endif /* GGML_REEX_LUT */
