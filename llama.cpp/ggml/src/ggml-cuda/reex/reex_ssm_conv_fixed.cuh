#pragma once

#ifdef GGML_REEX_LINEAR_ATTN_FIXED_SIM

// INT8 activation × INT8 weight. Conv weights may be packed Q8_0_64 in GGUF
// and are cast to F32 for the SSM_CONV ABI; FIXED_SIM then quantizes both sides online.
// mark() writes activation bits = 8 into op param 1.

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

static __device__ __forceinline__ int reex_conv_quant_code(float value, float scale, int qmax) {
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
        float w_scale,
        int x_qmax) {
    int32_t acc = 0;
#pragma unroll
    for (size_t j = 0; j < d_conv; ++j) {
        acc += reex_conv_quant_code(x[j], x_scale, x_qmax) *
               reex_conv_quant_code(w[j], w_scale, 127);
    }
    return (float) acc * x_scale * w_scale;
}

#endif
