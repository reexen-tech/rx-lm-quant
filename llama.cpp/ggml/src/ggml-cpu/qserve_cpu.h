// === REEX_QOQ BEGIN ===
#pragma once

#include "ggml-qserve.h"

#include <assert.h>
#include <stddef.h>

static inline void quantize_row_qserve_g64(const float * x, void * y, int64_t k) {
    (void) quantize_qserve_g64(x, y, 1, k, NULL);
}

static inline void quantize_row_qserve_kv4(const float * x, void * y, int64_t k) {
    (void) quantize_qserve_kv4(x, y, 1, k, NULL);
}

static inline void quantize_row_qserve_kv4_128(const float * x, void * y, int64_t k) {
    (void) quantize_qserve_kv4_128(x, y, 1, k, NULL);
}

static inline void ggml_vec_dot_qserve_g64_f32(
        int n, float * s, size_t bs, const void * vx, size_t bx,
        const void * vy, size_t by, int nrc) {
    (void) bs;
    (void) bx;
    (void) by;
    assert(nrc == 1 && n % QK_QSERVE_G64 == 0);
    const block_qserve_g64 * x = (const block_qserve_g64 *) vx;
    const float * y = (const float *) vy;
    float sum = 0.0f;
    for (int64_t ib = 0; ib < n / QK_QSERVE_G64; ++ib) {
        const float s0 = ggml_qserve_s0_to_f32(x[ib].s0);
        const int s1 = (int) x[ib].s1;
        const int z = (int) (int8_t) x[ib].z;
        for (int j = 0; j < QK_QSERVE_G64; ++j) {
            const uint8_t packed = x[ib].qs[j >> 1];
            const int q = (j & 1) ? (packed >> 4) : (packed & 0x0f);
            sum += ((float) (q * s1 + z) * s0) * y[ib * QK_QSERVE_G64 + j];
        }
    }
    *s = sum;
}

static inline void ggml_vec_dot_qserve_kv4_f32(
        int n, float * s, size_t bs, const void * vx, size_t bx,
        const void * vy, size_t by, int nrc) {
    (void) bs;
    (void) bx;
    (void) by;
    assert(nrc == 1 && n % QK_QSERVE_KV4 == 0);
    const block_qserve_kv4 * x = (const block_qserve_kv4 *) vx;
    const float * y = (const float *) vy;
    float sum = 0.0f;
    for (int64_t ib = 0; ib < n / QK_QSERVE_KV4; ++ib) {
        const float scale = GGML_FP16_TO_FP32(x[ib].scale);
        const float zero = GGML_FP16_TO_FP32(x[ib].zero);
        for (int j = 0; j < QK_QSERVE_KV4; ++j) {
            const uint8_t packed = x[ib].qs[j >> 1];
            const int q = (j & 1) ? (packed >> 4) : (packed & 0x0f);
            sum += ((float) q * scale - zero) * y[ib * QK_QSERVE_KV4 + j];
        }
    }
    *s = sum;
}

static inline void ggml_vec_dot_qserve_kv4_128_f32(
        int n, float * s, size_t bs, const void * vx, size_t bx,
        const void * vy, size_t by, int nrc) {
    (void) bs;
    (void) bx;
    (void) by;
    assert(nrc == 1 && n % QK_QSERVE_KV4_128 == 0);
    const block_qserve_kv4_128 * x = (const block_qserve_kv4_128 *) vx;
    const float * y = (const float *) vy;
    float sum = 0.0f;
    for (int64_t ib = 0; ib < n / QK_QSERVE_KV4_128; ++ib) {
        const float scale = GGML_FP16_TO_FP32(x[ib].scale);
        const float zero = GGML_FP16_TO_FP32(x[ib].zero);
        for (int j = 0; j < QK_QSERVE_KV4_128; ++j) {
            const uint8_t packed = x[ib].qs[j >> 1];
            const int q = (j & 1) ? (packed >> 4) : (packed & 0x0f);
            sum += ((float) q * scale - zero) * y[ib * QK_QSERVE_KV4_128 + j];
        }
    }
    *s = sum;
}
// === REEX_QOQ END ===
