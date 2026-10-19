// A16W4G64: Q4_0_64 weights, activations quantized to int16 per group of 64,
// integer dot on CUDA cores, then both scales. The matmul lives in
// reex_a16w4g64.cu. ggml-cuda.cu only calls the entry points below.
#pragma once

#include "ggml.h"

struct ggml_backend_cuda_context;

bool ggml_reex_a16w4g64_enabled(void);

// true: this call finished the matmul. false: shape is outside the integer
// kernel; the caller may fall back.
bool ggml_cuda_reex_a16w4_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
