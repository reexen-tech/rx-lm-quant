#pragma once

#include "ggml.h"

#include <cstdint>

struct llama_hparams;

// REEX-owned SageAttention A8W8 graph/cache adapter.
// Official llama.cpp call sites should only invoke these entry points.
//
// Attention-mode policy (Softmax stays official llama.cpp):
//   --flash-attn off  : full attention graph (soft_max_ext + tagged mul_mat)
//   --flash-attn on   : FA graph when a CUDA FA kernel can run; otherwise full attention
//   --flash-attn auto : same KV policy as on; official auto_fa still decides
// User -ctk/-ctv is kept unless it violates llama.cpp (quantized V requires FA).

enum reex_sage_mm_kind : int32_t {
    REEX_SAGE_MM_PLAIN = 0,
    REEX_SAGE_MM_QK    = 0x5245514B,
    REEX_SAGE_MM_PV    = 0x52455056,
};

bool reex_sage_a8w8_enabled();

bool reex_sage_trace_enabled();

ggml_tensor * reex_sage_mul_mat_a8w8(
        ggml_context * ctx,
        ggml_tensor * rhs,
        ggml_tensor * lhs,
        reex_sage_mm_kind kind = REEX_SAGE_MM_PLAIN);

void reex_sage_tag_mm(ggml_tensor * tensor, reex_sage_mm_kind kind, float q_scale_input = 1.0f);

// KV-cache generation. CUDA reuses a packed prefix only while this value is unchanged.
// FLASH_ATTN_EXT stores it in op_params[6..7], MUL_MAT in op_params[4..5]. 0 means "do not reuse".
void reex_sage_stamp_epoch(ggml_tensor * node, uint64_t epoch);

// V layout is written by the graph. CUDA does not infer it from strides.
// 0 unset, 1 FA (token on ne[1]), 2 transposed.
enum reex_sage_v_layout : int32_t {
    REEX_SAGE_V_UNSET = 0,
    REEX_SAGE_V_FA    = 1,
    REEX_SAGE_V_TRANS = 2,
};

// FLASH_ATTN_EXT: op_params[8]=layout [9]=layer+1 [10]=swa
// MUL_MAT:        op_params[6]=layout [7]=layer+1 [8]=swa
void reex_sage_stamp_meta(ggml_tensor * node, int layout, int il, bool swa);

void reex_sage_attach_mask(ggml_tensor * tensor, ggml_tensor * mask);

// Returns 1.0 only when the CUDA QK kernel will apply kq_scale itself.
// Otherwise keeps the official scale so MMQ fallback is not silently wrong.
float reex_sage_softmax_scale(float kq_scale, const ggml_tensor * k = nullptr, const ggml_tensor * q = nullptr);

void reex_sage_adjust_kv_types(
        ggml_type & type_k,
        ggml_type & type_v,
        bool flash_attn_enabled);

void reex_sage_maybe_enable_q8_kv(
        ggml_type & type_k,
        ggml_type & type_v,
        bool flash_attn,
        const llama_hparams & hparams);

bool reex_sage_should_use_flash_attn(
        bool flash_attn,
        bool has_kq_bias,
        int64_t n_query_tokens,
        ggml_type k_type,
        ggml_type v_type);
