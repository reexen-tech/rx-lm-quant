#pragma once

#ifdef GGML_REEX_LINEAR_ATTN_FIXED_SIM

#include "ggml-cuda/common-context.cuh"

bool ggml_cuda_reex_gdn_fixed_mm_tagged(const ggml_tensor * dst);
bool ggml_cuda_reex_gdn_fixed_mul_tagged(const ggml_tensor * dst);

void ggml_cuda_op_reex_gdn_fixed_mm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

void ggml_cuda_op_reex_gdn_fixed_mul(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst);

#endif
