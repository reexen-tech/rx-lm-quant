#pragma once

#include "ggml-cuda/common-context.cuh"

// REEX-owned SageAttention A8W8 fused decode.
// Not an upstream llama.cpp FlashAttention kernel.

bool reex_sage_fused_decode_supported(const ggml_tensor * dst);
void reex_sage_fused_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Q8 decode that Sage owns, but head_dim is outside the supported set.
// Caller must abort instead of running official Flash Attention.
bool reex_sage_fused_decode_head_refused(const ggml_tensor * dst);

inline bool reex_sage_try_fused_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!reex_sage_fused_decode_supported(dst)) {
        return false;
    }
    reex_sage_fused_decode(ctx, dst);
    return true;
}

// === REEX_SAGE 1a BEGIN ===
bool reex_sage_fused_decode_per_channel_v_supported(
        const ggml_tensor * q, const ggml_tensor * k,
        const int8_t * v_payload, const float * v_scale,
        int nk, int dv);
void reex_sage_fused_decode_per_channel_v(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const int8_t * v_payload, const float * v_scale,
        int n_embd_gqa, int nk);
bool reex_sage_try_fused_decode_per_channel_v(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// === REEX_SAGE 1a END ===
