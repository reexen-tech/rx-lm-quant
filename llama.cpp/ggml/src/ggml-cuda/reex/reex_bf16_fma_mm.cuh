// === REEX BEGIN: SIMT GEMM with BF16 FMA (2D mul_mat + 3D mul_mat_id) ===
#pragma once

#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-launch.cuh"

#ifdef GGML_REEX_BF16_FMA

bool ggml_cuda_should_use_reex_bf16_fma_mm(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_op_reex_bf16_fma_mm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

bool ggml_cuda_should_use_reex_bf16_fma_mm_id(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, int cc);

void ggml_cuda_op_reex_bf16_fma_mm_id(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);

#endif // GGML_REEX_BF16_FMA
// === REEX END ===
