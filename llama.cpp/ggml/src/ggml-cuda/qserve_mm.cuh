// === REEX_QOQ BEGIN ===
#pragma once

#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-reduce.cuh"

// Scope the online-A8 cache to one ggml graph execution. The cache only keeps
// the most recent stable graph activation, which covers adjacent Q/K/V and
// gate/up projections without retaining activations for the whole graph.
void reex_cuda_qserve_a8_cache_begin(ggml_backend_cuda_context & ctx);
void reex_cuda_qserve_a8_cache_end(ggml_backend_cuda_context & ctx);
void reex_cuda_qserve_a8_cache_pause(ggml_backend_cuda_context & ctx);
void reex_cuda_qserve_a8_cache_resume(ggml_backend_cuda_context & ctx);

void reex_cuda_qserve_g64_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);
// === REEX_QOQ END ===
