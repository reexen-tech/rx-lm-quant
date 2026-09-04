#pragma once

#ifdef GGML_REEX_LINEAR_ATTN_FIXED_SIM

// INT16 activation × INT8 weight. Conv weights in llama.cpp are F32/BF16
// (cast to F32 for the SSM_CONV ABI); FIXED_SIM fake-quants them to INT8.
// Native Q4/Q8 conv is not a product path.

static __device__ __forceinline__ float reex_conv_bf16_scale(float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat162float(__float2bfloat16(scale));
#else
    union {
        float    f;
        uint32_t u;
    } bits = { scale };
    const uint32_t rounding_bias = 0x7fffu + ((bits.u >> 16) & 1u);
    bits.u += rounding_bias;
    bits.u &= 0xffff0000u;
    return bits.f;
#endif
}

template <int qmax>
static __device__ __forceinline__ int reex_conv_quant_code(float value, float scale) {
    if (scale == 0.0f) {
        return 0;
    }
    return max(-qmax, min(qmax, __float2int_rn(value / scale)));
}

template <size_t d_conv>
static __device__ __forceinline__ float reex_conv_fixed_mac(
        const float * x,
        const float * w,
        float x_scale,
        float w_scale) {
    int32_t acc = 0;
#pragma unroll
    for (size_t j = 0; j < d_conv; ++j) {
        acc += reex_conv_quant_code<32767>(x[j], x_scale) *
               reex_conv_quant_code<127>(w[j], w_scale);
    }
    return (float) acc * x_scale * w_scale;
}

#endif
