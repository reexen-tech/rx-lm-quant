#pragma once

#ifdef GGML_REEX_LINEAR_ATTN_FIXED_SIM

#include "ggml-cuda/common-context.cuh"

void ggml_cuda_op_reex_fixed_quant_roundtrip(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst);

#endif
