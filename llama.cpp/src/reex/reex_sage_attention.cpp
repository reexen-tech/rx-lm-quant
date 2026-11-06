#include "reex_sage_attention.h"

#include "llama-hparams.h"
#include "llama-impl.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

bool reex_sage_trace_enabled() {
    static const bool on = [] {
        const char * value = std::getenv("LLAMA_REEX_SAGE_TRACE");
        return value != nullptr && (std::strcmp(value, "1") == 0 ||
                                     std::strcmp(value, "on") == 0 ||
                                     std::strcmp(value, "true") == 0);
    }();
    return on;
}

static bool reex_sage_env_on(const char * value) {
    return value != nullptr && (std::strcmp(value, "1") == 0 ||
                                std::strcmp(value, "on") == 0 ||
                                std::strcmp(value, "true") == 0);
}

bool reex_sage_a8w8_enabled() {
    static const bool enabled = [] {
        // Runtime default is OFF even when compiled with REEX_SAGE_A8W8.
        // Enable explicitly with LLAMA_REEX_SAGE_A8W8=1.
        const char * value = std::getenv("LLAMA_REEX_SAGE_A8W8");
        const bool on = reex_sage_env_on(value);
        if (on) {
            const char * group = std::getenv("LLAMA_REEX_SAGE_GROUP");
            const int g = (group != nullptr && std::strcmp(group, "16") == 0) ? 16 : 64;
            fprintf(stderr, "reex_sage: A8W8 on (group=%d; unset LLAMA_REEX_SAGE_A8W8 to disable)\n", g);
        }
        return on;
    }();
    return enabled;
}

static ggml_tensor * reex_sage_quantize_q8_0(ggml_context * ctx, ggml_tensor * src) {
    if (src == nullptr) {
        return nullptr;
    }
    if (src->type == GGML_TYPE_Q8_0) {
        return src;
    }
    if (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16) {
        return nullptr;
    }
    if (src->ne[0] <= 0 || src->ne[0] % 32 != 0) {
        return nullptr;
    }
    ggml_tensor * q8 = ggml_new_tensor(ctx, GGML_TYPE_Q8_0, GGML_MAX_DIMS, src->ne);
    return ggml_cpy(ctx, src, q8);
}

void reex_sage_stamp_epoch(ggml_tensor * node, uint64_t epoch) {
    if (node == nullptr || epoch == 0) {
        return;
    }
    const int32_t lo = (int32_t) (uint32_t) epoch;
    const int32_t hi = (int32_t) (uint32_t) (epoch >> 32);
    int32_t * params = reinterpret_cast<int32_t *>(node->op_params);
    if (node->op == GGML_OP_FLASH_ATTN_EXT) {
        params[6] = lo;
        params[7] = hi;
    } else if (node->op == GGML_OP_MUL_MAT) {
        params[4] = lo;
        params[5] = hi;
    }
}

void reex_sage_stamp_meta(ggml_tensor * node, int layout, int il, bool swa) {
    if (node == nullptr) {
        return;
    }
    int32_t * params = reinterpret_cast<int32_t *>(node->op_params);
    const int32_t layer = il >= 0 ? il + 1 : 0;
    const int32_t swa_i = swa ? 1 : 0;
    if (node->op == GGML_OP_FLASH_ATTN_EXT) {
        params[8] = layout;
        params[9] = layer;
        params[10] = swa_i;
    } else if (node->op == GGML_OP_MUL_MAT) {
        params[6] = layout;
        params[7] = layer;
        params[8] = swa_i;
    }
}

void reex_sage_tag_mm(ggml_tensor * tensor, reex_sage_mm_kind kind, float q_scale_input) {
    if (!reex_sage_a8w8_enabled() || tensor == nullptr || tensor->op != GGML_OP_MUL_MAT || kind == REEX_SAGE_MM_PLAIN) {
        return;
    }
    const int32_t tag = int32_t(kind);
    memcpy(reinterpret_cast<int32_t *>(tensor->op_params) + 1, &tag, sizeof(tag));
    memcpy(reinterpret_cast<int32_t *>(tensor->op_params) + 2, &q_scale_input, sizeof(q_scale_input));
}

void reex_sage_attach_mask(ggml_tensor * tensor, ggml_tensor * mask) {
    if (!reex_sage_a8w8_enabled() || tensor == nullptr || mask == nullptr) {
        return;
    }
    tensor->src[2] = mask;
}

static bool reex_sage_qk_applies_input_scale(const ggml_tensor * k, const ggml_tensor * q) {
    if (!reex_sage_a8w8_enabled() || k == nullptr || q == nullptr) {
        return false;
    }
    constexpr int64_t k_max_d = 256;
    return k->ne[0] == q->ne[0] &&
        k->ne[0] > 0 && k->ne[0] <= k_max_d &&
        (k->ne[0] % 32) == 0 &&
        k->ne[1] > 0 &&
        (k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32) &&
        (q->type == GGML_TYPE_F32 || q->type == GGML_TYPE_F16);
}

float reex_sage_softmax_scale(float kq_scale, const ggml_tensor * k, const ggml_tensor * q) {
    // QK kernel applies attn scale before Q quant when it accepts the shape.
    return reex_sage_qk_applies_input_scale(k, q) ? 1.0f : kq_scale;
}

ggml_tensor * reex_sage_mul_mat_a8w8(
        ggml_context * ctx,
        ggml_tensor * rhs,
        ggml_tensor * lhs,
        reex_sage_mm_kind kind) {
    if (!reex_sage_a8w8_enabled()) {
        return ggml_mul_mat(ctx, rhs, lhs);
    }
    static bool logged = false;
    if (reex_sage_trace_enabled() && !logged) {
        logged = true;
        fprintf(stderr, "reex_sage_mul_mat_a8w8: full-attention A8W8 path (official softmax)\n");
        LLAMA_LOG_INFO("%s: REEX Sage A8W8: full-attention mul_mat path (official softmax)\n", __func__);
    }

    ggml_tensor * lhs_f32 = lhs;
    if (lhs != nullptr && lhs->type == GGML_TYPE_F16) {
        lhs_f32 = ggml_cast(ctx, lhs, GGML_TYPE_F32);
    }

    // Tagged QK/PV keep the original K/V cache type. The CUDA intercept applies
    // sage_quant.py (per-token K + per-channel V). Fallback MMQ still works if
    // the kernel rejects the shape.
    if (kind == REEX_SAGE_MM_QK || kind == REEX_SAGE_MM_PV) {
        if (lhs_f32 == nullptr || lhs_f32->type != GGML_TYPE_F32) {
            return ggml_mul_mat(ctx, rhs, lhs);
        }
        // FA-layout Q8 V is [DV, NK]. P is [NK, NQ]. ggml_mul_mat requires
        // ne[0] match, which only happens to hold when NK == DV (e.g. -c 256
        // on this model). Build the PV node ourselves so -c > head_dim works.
        if (kind == REEX_SAGE_MM_PV && rhs != nullptr && rhs->ne[0] != lhs_f32->ne[0]) {
            ggml_tensor * dst = ggml_new_tensor_4d(
                ctx, GGML_TYPE_F32, rhs->ne[0], lhs_f32->ne[1], lhs_f32->ne[2], lhs_f32->ne[3]);
            dst->op = GGML_OP_MUL_MAT;
            dst->src[0] = rhs;
            dst->src[1] = lhs_f32;
            reex_sage_tag_mm(dst, kind);
            return dst;
        }
        ggml_tensor * dst = ggml_mul_mat(ctx, rhs, lhs_f32);
        reex_sage_tag_mm(dst, kind);
        return dst;
    }

    ggml_tensor * rhs_q8 = reex_sage_quantize_q8_0(ctx, rhs);
    if (rhs_q8 == nullptr || lhs_f32 == nullptr || lhs_f32->type != GGML_TYPE_F32) {
        return ggml_mul_mat(ctx, rhs, lhs);
    }
    return ggml_mul_mat(ctx, rhs_q8, lhs_f32);
}

void reex_sage_adjust_kv_types(
        ggml_type & type_k,
        ggml_type & type_v,
        bool flash_attn_enabled) {
    GGML_UNUSED(type_k);
    if (!reex_sage_a8w8_enabled()) {
        return;
    }
    // llama.cpp forbids quantized V without Flash Attention. Keep the user's
    // FA-off config by storing V in F16 and quantizing it at mul_mat time.
    if (!flash_attn_enabled && ggml_is_quantized(type_v)) {
        LLAMA_LOG_WARN("%s: REEX Sage A8W8: V cache %s requires flash_attn; "
                       "using F16 V + full attention\n",
                       __func__, ggml_type_name(type_v));
        type_v = GGML_TYPE_F16;
    }
}

void reex_sage_maybe_enable_q8_kv(
        ggml_type & type_k,
        ggml_type & type_v,
        bool flash_attn,
        const llama_hparams & hparams) {
    if (!reex_sage_a8w8_enabled() || type_k != GGML_TYPE_F16 || type_v != GGML_TYPE_F16) {
        return;
    }
    // Ablation: keep F16 KV so A8W8 is only the QK/PV integer MAC.
    static const bool keep_f16_kv = [] {
        const char * value = std::getenv("LLAMA_REEX_SAGE_F16_KV");
        return value != nullptr && (std::strcmp(value, "1") == 0 ||
                                     std::strcmp(value, "on") == 0 ||
                                     std::strcmp(value, "true") == 0);
    }();
    if (keep_f16_kv) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            fprintf(stderr, "reex_sage: keeping F16 K/V (A8W8 only at QK/PV)\n");
        }
        return;
    }
    bool k_aligned = true;
    bool v_aligned = true;
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        k_aligned = k_aligned && (hparams.n_embd_head_k(il) % ggml_blck_size(GGML_TYPE_Q8_0) == 0);
        v_aligned = v_aligned && (hparams.n_embd_head_v(il) % ggml_blck_size(GGML_TYPE_Q8_0) == 0);
    }
    if (flash_attn && k_aligned && v_aligned) {
        type_k = GGML_TYPE_Q8_0;
        type_v = GGML_TYPE_Q8_0;
        LLAMA_LOG_INFO("%s: REEX Sage A8W8: enabling Q8_0 K/V cache (FA decode + full-attn prefill)\n", __func__);
    } else if (k_aligned) {
        type_k = GGML_TYPE_Q8_0;
        LLAMA_LOG_INFO("%s: REEX Sage A8W8: enabling Q8_0 K cache for full attention (V remains F16)\n", __func__);
    }
}

bool reex_sage_should_use_flash_attn(
        bool flash_attn,
        bool has_kq_bias,
        int64_t n_query_tokens,
        ggml_type k_type,
        ggml_type v_type) {
    const bool base = flash_attn && !has_kq_bias;
    if (!base) {
        return false;
    }
    if (!reex_sage_a8w8_enabled()) {
        return true;
    }

    // Keep official FA for unquantized KV (prefill and decode).
    if (!ggml_is_quantized(k_type) && !ggml_is_quantized(v_type)) {
        return true;
    }

    // Q8 K/V: fused decode (q_len==1) or fused prefill (q_len>=64).
    // Mid-length 2..63 stays on full-attn so official FA-vec cannot run.
    if (k_type == GGML_TYPE_Q8_0 && v_type == GGML_TYPE_Q8_0) {
        if (n_query_tokens == 1) {
            return true;
        }
        const char * fused = std::getenv("LLAMA_REEX_SAGE_FUSED_PREFILL");
        const bool fused_on = fused != nullptr &&
            (std::strcmp(fused, "1") == 0 ||
             std::strcmp(fused, "on") == 0 ||
             std::strcmp(fused, "true") == 0);
        return fused_on && n_query_tokens >= 64;
    }

    return false;
}
