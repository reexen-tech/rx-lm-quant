// === REEX_QOQ BEGIN ===
#include "ggml-qserve.h"
#include "ggml-impl.h"
#include "ggml-common.h"

#include <math.h>
#include <string.h>
#include <assert.h>

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif

static int g_qserve_s0_bf16 = 0;

void ggml_qserve_set_s0_bf16(int enabled) {
    g_qserve_s0_bf16 = enabled ? 1 : 0;
}

int ggml_qserve_s0_is_bf16(void) {
    return g_qserve_s0_bf16;
}

static inline ggml_fp16_t qserve_s0_from_f32(float s0) {
    if (g_qserve_s0_bf16) {
        return ggml_fp32_to_bf16(s0).bits;
    }
    return ggml_fp32_to_fp16(s0);
}

static inline int qserve_nearest_int(float fval) {
    // Match CUDA rintf and torch.round: round halfway cases to even.
    return (int) rintf(fval);
}

// Progressive QoQ G64: Level-0 protective INT8 then Level-1 UINT4 per group.
// s0 is the Level-0 scale for the entire row (shared / duplicated into every
// group block). Matches quantize_qserve_g64 and the CUDA W4A8 kernel which
// reads wrow[0].s0 as the channel scale.
void quantize_row_qserve_g64_ref(const float * GGML_RESTRICT x, block_qserve_g64 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_QSERVE_G64 == 0);
    const int64_t nb = k / QK_QSERVE_G64;
    const int protective = 119;

    float amax = 0.0f;
    for (int64_t j = 0; j < k; ++j) {
        amax = MAX(amax, fabsf(x[j]));
    }
    const float s0 = amax > 0.0f ? (amax / (float) protective) : 1.0f;
    const ggml_fp16_t s0_h = qserve_s0_from_f32(s0);

    for (int64_t i = 0; i < nb; ++i) {
        const float * xi = x + i * QK_QSERVE_G64;
        block_qserve_g64 * yi = &y[i];
        yi->s0 = s0_h;

        int16_t q0[QK_QSERVE_G64];
        int16_t lo = 32767, hi = -32768;
        for (int j = 0; j < QK_QSERVE_G64; ++j) {
            int v = qserve_nearest_int(xi[j] / s0);
            v = MAX(-protective, MIN(protective, v));
            q0[j] = (int16_t) v;
            lo = MIN(lo, q0[j]);
            hi = MAX(hi, q0[j]);
        }

        int s1 = (int) ceilf((float) (hi - lo) / 15.0f);
        if (s1 < 1) s1 = 1;
        yi->s1 = (uint8_t) s1;
        int z = qserve_nearest_int(-(float) lo / (float) s1);
        z = MAX(0, MIN(15, z));
        int z_scaled = -z * s1;
        z_scaled = MAX(-128, MIN(127, z_scaled));
        yi->z = (uint8_t) (int8_t) z_scaled;

        const int lower = (int) ceilf(-(float) protective / (float) s1) + z;
        const int upper = (int) floorf( (float) protective / (float) s1) + z;

        for (int j = 0; j < QK_QSERVE_G64; j += 2) {
            int c0 = qserve_nearest_int((float) q0[j]     / (float) s1 + (float) z);
            int c1 = qserve_nearest_int((float) q0[j + 1] / (float) s1 + (float) z);
            c0 = MAX(0, MIN(15, MAX(lower, MIN(upper, c0))));
            c1 = MAX(0, MIN(15, MAX(lower, MIN(upper, c1))));
            yi->qs[j / 2] = (uint8_t) (c0 | (c1 << 4));
        }
    }
}

void dequantize_row_qserve_g64(const block_qserve_g64 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_QSERVE_G64 == 0);
    const int64_t nb = k / QK_QSERVE_G64;

    for (int64_t i = 0; i < nb; ++i) {
        const float s0 = ggml_qserve_s0_to_f32(x[i].s0);
        const int s1 = x[i].s1;
        const int z  = (int) (int8_t) x[i].z; // negated scaled zero
        for (int j = 0; j < QK_QSERVE_G64; j += 2) {
            const uint8_t packed = x[i].qs[j / 2];
            const int q0 =  packed       & 0x0f;
            const int q1 = (packed >> 4) & 0x0f;
            y[i * QK_QSERVE_G64 + j]     = (float) (q0 * s1 + z) * s0;
            y[i * QK_QSERVE_G64 + j + 1] = (float) (q1 * s1 + z) * s0;
        }
    }
}

size_t quantize_qserve_g64(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst,
                           int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    (void) quant_weights;
    assert(n_per_row % QK_QSERVE_G64 == 0);
    char * out = (char *) dst;
    for (int64_t r = 0; r < nrow; ++r) {
        // Row-wise Level-0 s0 must be shared across groups: compute once, then
        // pack each group with that s0 (matches Python quantize_w4).
        const float * row = src + r * n_per_row;
        const int protective = 119;
        float amax = 0.0f;
        for (int64_t j = 0; j < n_per_row; ++j) {
            amax = MAX(amax, fabsf(row[j]));
        }
        const float s0 = amax > 0.0f ? (amax / (float) protective) : 1.0f;
        const ggml_fp16_t s0_h = qserve_s0_from_f32(s0);

        const int64_t ng = n_per_row / QK_QSERVE_G64;
        block_qserve_g64 * yrow = (block_qserve_g64 *) (out + r * ng * sizeof(block_qserve_g64));
        for (int64_t g = 0; g < ng; ++g) {
            const float * xi = row + g * QK_QSERVE_G64;
            block_qserve_g64 * yi = &yrow[g];
            yi->s0 = s0_h;

            int16_t q0[QK_QSERVE_G64];
            int16_t lo = 32767, hi = -32768;
            for (int j = 0; j < QK_QSERVE_G64; ++j) {
                int v = qserve_nearest_int(xi[j] / s0);
                v = MAX(-protective, MIN(protective, v));
                q0[j] = (int16_t) v;
                lo = MIN(lo, q0[j]);
                hi = MAX(hi, q0[j]);
            }
            int s1 = (int) ceilf((float) (hi - lo) / 15.0f);
            if (s1 < 1) s1 = 1;
            yi->s1 = (uint8_t) s1;
            int z = qserve_nearest_int(-(float) lo / (float) s1);
            z = MAX(0, MIN(15, z));
            int z_scaled = -z * s1;
            z_scaled = MAX(-128, MIN(127, z_scaled));
            yi->z = (uint8_t) (int8_t) z_scaled;
            const int lower = (int) ceilf(-(float) protective / (float) s1) + z;
            const int upper = (int) floorf( (float) protective / (float) s1) + z;
            for (int j = 0; j < QK_QSERVE_G64; j += 2) {
                int c0 = qserve_nearest_int((float) q0[j]     / (float) s1 + (float) z);
                int c1 = qserve_nearest_int((float) q0[j + 1] / (float) s1 + (float) z);
                c0 = MAX(0, MIN(15, MAX(lower, MIN(upper, c0))));
                c1 = MAX(0, MIN(15, MAX(lower, MIN(upper, c1))));
                yi->qs[j / 2] = (uint8_t) (c0 | (c1 << 4));
            }
        }
    }
    return (size_t) nrow * (n_per_row / QK_QSERVE_G64) * sizeof(block_qserve_g64);
}

void quantize_row_qserve_kv4_ref(const float * GGML_RESTRICT x, block_qserve_kv4 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_QSERVE_KV4 == 0);
    const int64_t nb = k / QK_QSERVE_KV4;
    for (int64_t i = 0; i < nb; ++i) {
        const float * xi = x + i * QK_QSERVE_KV4;
        float lo = xi[0], hi = xi[0];
        for (int j = 1; j < QK_QSERVE_KV4; ++j) {
            lo = MIN(lo, xi[j]);
            hi = MAX(hi, xi[j]);
        }
        const ggml_fp16_t scale_h = GGML_FP32_TO_FP16((hi > lo) ? ((hi - lo) / 15.0f) : 1.0f);
        const ggml_fp16_t zero_h  = GGML_FP32_TO_FP16(-lo);
        const float scale = GGML_FP16_TO_FP32(scale_h);
        const float zero  = GGML_FP16_TO_FP32(zero_h);
        y[i].scale = scale_h;
        y[i].zero  = zero_h;
        for (int j = 0; j < QK_QSERVE_KV4; j += 2) {
            int c0 = qserve_nearest_int((xi[j]     + zero) / scale);
            int c1 = qserve_nearest_int((xi[j + 1] + zero) / scale);
            c0 = MAX(0, MIN(15, c0));
            c1 = MAX(0, MIN(15, c1));
            y[i].qs[j / 2] = (uint8_t) (c0 | (c1 << 4));
        }
    }
}

void dequantize_row_qserve_kv4(const block_qserve_kv4 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_QSERVE_KV4 == 0);
    const int64_t nb = k / QK_QSERVE_KV4;
    for (int64_t i = 0; i < nb; ++i) {
        const float scale = GGML_FP16_TO_FP32(x[i].scale);
        const float zero = GGML_FP16_TO_FP32(x[i].zero);
        for (int j = 0; j < QK_QSERVE_KV4; j += 2) {
            const uint8_t packed = x[i].qs[j / 2];
            const int q0 =  packed       & 0x0f;
            const int q1 = (packed >> 4) & 0x0f;
            y[i * QK_QSERVE_KV4 + j]     = (float) q0 * scale - zero;
            y[i * QK_QSERVE_KV4 + j + 1] = (float) q1 * scale - zero;
        }
    }
}

size_t quantize_qserve_kv4(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst,
                           int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    (void) quant_weights;
    assert(n_per_row % QK_QSERVE_KV4 == 0);
    for (int64_t r = 0; r < nrow; ++r) {
        quantize_row_qserve_kv4_ref(src + r * n_per_row,
            (block_qserve_kv4 *) ((char *) dst + r * (n_per_row / QK_QSERVE_KV4) * sizeof(block_qserve_kv4)),
            n_per_row);
    }
    return (size_t) nrow * (n_per_row / QK_QSERVE_KV4) * sizeof(block_qserve_kv4);
}

void quantize_row_qserve_kv4_128_ref(const float * GGML_RESTRICT x, block_qserve_kv4_128 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_QSERVE_KV4_128 == 0);
    const int64_t nb = k / QK_QSERVE_KV4_128;
    for (int64_t i = 0; i < nb; ++i) {
        const float * xi = x + i * QK_QSERVE_KV4_128;
        float lo = xi[0], hi = xi[0];
        for (int j = 1; j < QK_QSERVE_KV4_128; ++j) {
            lo = MIN(lo, xi[j]);
            hi = MAX(hi, xi[j]);
        }
        const ggml_fp16_t scale_h = GGML_FP32_TO_FP16((hi > lo) ? ((hi - lo) / 15.0f) : 1.0f);
        const ggml_fp16_t zero_h  = GGML_FP32_TO_FP16(-lo);
        const float scale = GGML_FP16_TO_FP32(scale_h);
        const float zero  = GGML_FP16_TO_FP32(zero_h);
        y[i].scale = scale_h;
        y[i].zero  = zero_h;
        for (int j = 0; j < QK_QSERVE_KV4_128; j += 2) {
            int c0 = qserve_nearest_int((xi[j]     + zero) / scale);
            int c1 = qserve_nearest_int((xi[j + 1] + zero) / scale);
            c0 = MAX(0, MIN(15, c0));
            c1 = MAX(0, MIN(15, c1));
            y[i].qs[j / 2] = (uint8_t) (c0 | (c1 << 4));
        }
    }
}

void dequantize_row_qserve_kv4_128(const block_qserve_kv4_128 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_QSERVE_KV4_128 == 0);
    const int64_t nb = k / QK_QSERVE_KV4_128;
    for (int64_t i = 0; i < nb; ++i) {
        const float scale = GGML_FP16_TO_FP32(x[i].scale);
        const float zero = GGML_FP16_TO_FP32(x[i].zero);
        for (int j = 0; j < QK_QSERVE_KV4_128; j += 2) {
            const uint8_t packed = x[i].qs[j / 2];
            const int q0 =  packed       & 0x0f;
            const int q1 = (packed >> 4) & 0x0f;
            y[i * QK_QSERVE_KV4_128 + j]     = (float) q0 * scale - zero;
            y[i * QK_QSERVE_KV4_128 + j + 1] = (float) q1 * scale - zero;
        }
    }
}

size_t quantize_qserve_kv4_128(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst,
                               int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    (void) quant_weights;
    assert(n_per_row % QK_QSERVE_KV4_128 == 0);
    for (int64_t r = 0; r < nrow; ++r) {
        quantize_row_qserve_kv4_128_ref(src + r * n_per_row,
            (block_qserve_kv4_128 *) ((char *) dst + r * (n_per_row / QK_QSERVE_KV4_128) * sizeof(block_qserve_kv4_128)),
            n_per_row);
    }
    return (size_t) nrow * (n_per_row / QK_QSERVE_KV4_128) * sizeof(block_qserve_kv4_128);
}
// === REEX_QOQ END ===
