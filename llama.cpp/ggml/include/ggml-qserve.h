// === REEX_QOQ BEGIN ===
/**
 * QServe / QoQ progressive W4 (G64) and per-head KV4 block layouts.
 *
 * QSERVE_G64: one group of 64 weights. Channel s0 is duplicated into each
 * group block so ggml's fixed type_size/blck_size contract holds (physical
 * ~4.5 bpw vs .qsv's shared-s0 ~4.25 bpw).
 *
 * QSERVE_KV4:     asymmetric UINT4 along head_dim=256 (Qwen3.5-35B-A3B K/V).
 * QSERVE_KV4_128: same math for head_dim=128 (Llama-3 / many GQA models).
 */
#pragma once

#include "ggml.h"

#include <stdint.h>

#if defined(__cplusplus)
    #define GGML_QSERVE_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
    #define GGML_QSERVE_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
    #define GGML_QSERVE_STATIC_ASSERT(cond, msg)
#endif

#ifdef __cplusplus
extern "C" {
#endif

// s0 is 16-bit. Default new packs are bf16 (matches scale.pt scale.0);
// historical GGUF without qserve.s0_dtype is fp16. Set from GGUF metadata
// or QSERVE_S0_DTYPE=bf16|fp16.
GGML_API void ggml_qserve_set_s0_bf16(int enabled);
GGML_API int  ggml_qserve_s0_is_bf16(void);

static inline float ggml_qserve_s0_to_f32(ggml_fp16_t bits) {
    if (ggml_qserve_s0_is_bf16()) {
        ggml_bf16_t b;
        b.bits = (uint16_t) bits;
        return ggml_bf16_to_fp32(b);
    }
    return ggml_fp16_to_fp32(bits);
}

#define QK_QSERVE_G64 64
typedef struct {
    ggml_fp16_t s0;            // level-0 per-channel scale (fp16 or bf16 bits)
    uint8_t     s1;            // level-1 u8 group scale
    uint8_t     z;             // int8 negated scaled zero (official s2_zeros); dequant: (q*s1 + (int8_t)z)*s0
    uint8_t     qs[QK_QSERVE_G64 / 2];
} block_qserve_g64;
GGML_QSERVE_STATIC_ASSERT(sizeof(block_qserve_g64) == 2 + 1 + 1 + QK_QSERVE_G64 / 2,
                          "wrong qserve_g64 block size");

#define QK_QSERVE_KV4 256
typedef struct {
    ggml_fp16_t scale;
    ggml_fp16_t zero;          // PostScale value-domain zero: dequant = q * scale - zero
    uint8_t     qs[QK_QSERVE_KV4 / 2];
} block_qserve_kv4;
GGML_QSERVE_STATIC_ASSERT(sizeof(block_qserve_kv4) == 2 + 2 + QK_QSERVE_KV4 / 2,
                          "wrong qserve_kv4 block size");

#define QK_QSERVE_KV4_128 128
typedef struct {
    ggml_fp16_t scale;
    ggml_fp16_t zero;          // PostScale value-domain zero: dequant = q * scale - zero
    uint8_t     qs[QK_QSERVE_KV4_128 / 2];
} block_qserve_kv4_128;
GGML_QSERVE_STATIC_ASSERT(sizeof(block_qserve_kv4_128) == 2 + 2 + QK_QSERVE_KV4_128 / 2,
                          "wrong qserve_kv4_128 block size");

void quantize_row_qserve_g64_ref(const float * GGML_RESTRICT x, block_qserve_g64 * GGML_RESTRICT y, int64_t k);
void dequantize_row_qserve_g64(const block_qserve_g64 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API size_t quantize_qserve_g64(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst,
                           int64_t nrow, int64_t n_per_row, const float * quant_weights);

void quantize_row_qserve_kv4_ref(const float * GGML_RESTRICT x, block_qserve_kv4 * GGML_RESTRICT y, int64_t k);
void dequantize_row_qserve_kv4(const block_qserve_kv4 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API size_t quantize_qserve_kv4(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst,
                           int64_t nrow, int64_t n_per_row, const float * quant_weights);

void quantize_row_qserve_kv4_128_ref(const float * GGML_RESTRICT x, block_qserve_kv4_128 * GGML_RESTRICT y, int64_t k);
void dequantize_row_qserve_kv4_128(const block_qserve_kv4_128 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
GGML_API size_t quantize_qserve_kv4_128(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst,
                               int64_t nrow, int64_t n_per_row, const float * quant_weights);

#ifdef __cplusplus
}
#endif
// === REEX_QOQ END ===
