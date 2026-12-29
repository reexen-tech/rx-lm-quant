#pragma once

#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"

#ifdef GGML_REEX_LINEAR_ATTN_FIXED_SIM

void ggml_cuda_op_reex_gated_delta_net_fixed(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        float * state_cache,
        int64_t state_slot_stride);

#endif
