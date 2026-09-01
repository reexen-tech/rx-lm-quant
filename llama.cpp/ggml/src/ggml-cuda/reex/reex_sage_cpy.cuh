#pragma once

// REEX-owned stride-aware Q8_0 raw-block copy.
// Upstream llama.cpp only memcpy's contiguous same-type tensors; KV-cache
// views need this path. Not an official ggml copy kernel.

#include "ggml.h"

#include <cstdint>

bool reex_sage_supports_cpy(
        ggml_type src0_type,
        ggml_type src1_type,
        int64_t ne00,
        int64_t ne10);

#ifdef __CUDACC__
bool reex_sage_try_cpy_cuda(
        const ggml_tensor * src0,
        ggml_tensor * src1,
        const char * src0_dd,
        char * src1_dd,
        int64_t ne,
        int64_t ne00, int64_t ne01, int64_t ne02,
        int64_t nb00, int64_t nb01, int64_t nb02, int64_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12,
        int64_t nb10, int64_t nb11, int64_t nb12, int64_t nb13,
        cudaStream_t stream);
#endif
