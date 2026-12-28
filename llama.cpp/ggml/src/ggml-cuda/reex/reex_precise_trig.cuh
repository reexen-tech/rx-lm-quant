#pragma once

#ifdef REEX_AUDIO_ADAPTERS

#include "reex/ggml-reex-precise-trig.h"

extern "C" __device__ float __nv_sinf(float input);
extern "C" __device__ float __nv_cosf(float input);

// Explicit libdevice calls retain full argument reduction under -use_fast_math.
static __device__ __forceinline__ float ggml_reex_cuda_sin_precise(float input) {
    return __nv_sinf(input);
}

static __device__ __forceinline__ float ggml_reex_cuda_cos_precise(float input) {
    return __nv_cosf(input);
}

#endif
