// === REEX BEGIN: GDN BF16×BF16 SIMT GEMM (same inner HFMA2 as reex_bf16_fma_mm) ===
#pragma once

#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-launch.cuh"

#ifdef GGML_REEX_GDN_STEP_BF16

bool ggml_cuda_should_use_reex_gdn_bf16_mm(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_op_reex_gdn_bf16_mm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

#endif // GGML_REEX_GDN_STEP_BF16
// === REEX END ===
