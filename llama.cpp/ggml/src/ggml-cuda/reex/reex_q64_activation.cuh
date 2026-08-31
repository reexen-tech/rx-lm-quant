// REEX Legacy Q64 activation staging stored in the official block_q8_1
// allocation. The two 32-element staging blocks of one Legacy Q64 block share
// one 64-element d scale; s remains the per-32 d*sum(qs) correction expected by
// the existing asymmetric vec-dot implementation.
//
// GGML_REEX_BF16_SCALE changes only the interpretation of the two 16-bit scale
// fields. The allocation size, stride, quant bytes, ggml_type values, and GGUF
// ABI remain unchanged. When the option is disabled the helpers preserve the
// original FP16 storage exactly.
#pragma once

#include "../common.cuh"
#include "reex/ggml-reex-q64-common.h"

#include <stddef.h>

struct reex_q64_act_block_q8_1 {
    ggml_q64_scale_t d;
    ggml_q64_scale_t s;
    int8_t qs[QK8_1];
};

static_assert(sizeof(reex_q64_act_block_q8_1) == sizeof(block_q8_1),
              "REEX Q64 activation view must preserve block_q8_1 size");
static_assert(offsetof(reex_q64_act_block_q8_1, qs) == offsetof(block_q8_1, qs),
              "REEX Q64 activation view must preserve block_q8_1 quant offset");

static __device__ __forceinline__ ggml_q64_scale_t reex_q64_act_scale_from_fp32(float value) {
#if defined(GGML_REEX_BF16_SCALE)
    const uint32_t bits = __float_as_uint(value);
    ggml_q64_scale_t result;
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        result.bits = (uint16_t) ((bits >> 16) | 64U); // quiet NaN
    } else {
        result.bits = (uint16_t) ((bits + (0x7fffU + ((bits >> 16) & 1U))) >> 16);
    }
    return result;
#else
    return (ggml_q64_scale_t) __half_as_ushort(__float2half_rn(value));
#endif
}

static __device__ __forceinline__ ggml_q64_scale_t reex_q64_act_scale_from_bits(uint16_t bits) {
#if defined(GGML_REEX_BF16_SCALE)
    ggml_q64_scale_t result;
    result.bits = bits;
    return result;
#else
    return (ggml_q64_scale_t) bits;
#endif
}

static __device__ __forceinline__ void reex_q64_act_store_ds(
        block_q8_1 * block, float d, float s) {
    const ggml_q64_scale_t d_scale = reex_q64_act_scale_from_fp32(d);
    const ggml_q64_scale_t s_scale = reex_q64_act_scale_from_fp32(s);
    block->ds = __halves2half2(
        __ushort_as_half(q64_scale_get_bits(d_scale)),
        __ushort_as_half(q64_scale_get_bits(s_scale)));
}

static __device__ __forceinline__ float2 reex_q64_act_load_ds(const block_q8_1 * block) {
    const ggml_q64_scale_t d_scale =
        reex_q64_act_scale_from_bits(__half_as_ushort( __low2half(block->ds)));
    const ggml_q64_scale_t s_scale =
        reex_q64_act_scale_from_bits(__half_as_ushort(__high2half(block->ds)));
    return make_float2(q64_scale_to_fp32(d_scale), q64_scale_to_fp32(s_scale));
}
