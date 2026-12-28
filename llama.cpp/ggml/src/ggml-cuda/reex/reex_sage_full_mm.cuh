#pragma once

#include "ggml-cuda/common-context.cuh"

#include <cstdint>

constexpr int32_t REEX_SAGE_MM_TAG_QK = 0x5245514B;
constexpr int32_t REEX_SAGE_MM_TAG_PV = 0x52455056;

bool reex_sage_try_full_mm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);
