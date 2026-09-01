#pragma once

#include "../common.cuh"

#ifdef REEX_SAGE_VISION
bool reex_sage_vision_supported(const ggml_tensor * dst);
size_t reex_sage_vision_get_alloc_size(const ggml_tensor * dst);
void reex_sage_vision(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void reex_sage_vision_trace_fallback(const ggml_tensor * dst);

inline bool reex_sage_try_vision(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!reex_sage_vision_supported(dst)) {
        return false;
    }
    reex_sage_vision(ctx, dst);
    return true;
}
#endif

#ifdef REEX_SAGE_A8W8
bool reex_sage_fused_prefill_supported(const ggml_tensor * dst);
bool reex_sage_fused_prefill_required(const ggml_tensor * dst);
void reex_sage_fused_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

inline bool reex_sage_try_fused_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!reex_sage_fused_prefill_supported(dst)) {
        return false;
    }
    reex_sage_fused_prefill(ctx, dst);
    return true;
}
#endif
