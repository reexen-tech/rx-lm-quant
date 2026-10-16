#pragma once

// One CUDA registry for Sage packed prefixes.
// full_mm K, full_mm V, fused decode, and fused prefill keep their own
// buffer layouts, but they share this table, the generation check, and the
// append rule. A slot is valid only while kind + data pointer + layer match
// and the KV-cache generation is unchanged.
//
// op_params slots written by reex_sage_stamp_meta (must match that function):
//   FLASH_ATTN_EXT: [8]=layout [9]=layer+1 [10]=swa
//   MUL_MAT:        [6]=layout [7]=layer+1 [8]=swa
// layout: 0 unset, 1 FA (token on ne[1]), 2 transposed.

#include "ggml.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

enum reex_sage_slot_kind : int {
    REEX_SAGE_SLOT_NONE    = 0,
    REEX_SAGE_SLOT_FULL_K  = 1,
    REEX_SAGE_SLOT_FULL_V  = 2,
    REEX_SAGE_SLOT_DECODE  = 3,
    REEX_SAGE_SLOT_PREFILL = 4,
};

enum reex_sage_v_layout_i : int {
    REEX_SAGE_V_UNSET = 0,
    REEX_SAGE_V_FA    = 1,
    REEX_SAGE_V_TRANS = 2,
};

enum reex_sage_pack_act_i : int {
    REEX_SAGE_PACK_REBUILD = 0,
    REEX_SAGE_PACK_REUSE   = 1,
    REEX_SAGE_PACK_APPEND  = 2,
};

constexpr int REEX_SAGE_REG_CAP = 48;

struct reex_sage_reg_slot {
    int kind = REEX_SAGE_SLOT_NONE;
    const void * ptr = nullptr;
    int layer = -1;
    uint64_t epoch = 0;
    const void * k_ptr = nullptr;
    const void * v_ptr = nullptr;
    int d = 0;
    int dv = 0;
    int n_kv = 0;
    int n_head = 0;
    int batch = 0;
    int cap_nk = 0;
    int packed_nk = 0;
    int p_block = 0;
    int8_t * k8 = nullptr;
    float * k_scale = nullptr;
    float * k_mean = nullptr;
    int * k_count = nullptr;
    int8_t * v8 = nullptr;
    float * v_scale = nullptr;
    float * logits = nullptr;
    int8_t * p8 = nullptr;
    float * p_scale = nullptr;
    int * d_last = nullptr;
    unsigned long long prefix_hash = 0;
    unsigned long long * d_hash = nullptr;
    unsigned long long * h_hash = nullptr;
    cudaEvent_t hash_ev = nullptr;
    bool hash_pending = false;
};

// Same generation, causal prefix, exactly one new kept token. Anything else
// rebuilds. n_batch>1 and SWA never append: decode's single d_last and a
// sliding window both drop tokens the running sum still holds.
__host__ __device__ inline int reex_sage_pack_act(
        int force_rebuild, int prev_last, int new_last, int causal_prefix, int n_batch, int swa) {
    if (force_rebuild || swa || n_batch > 1 || !causal_prefix) {
        return REEX_SAGE_PACK_REBUILD;
    }
    if (prev_last < 0 || new_last < prev_last) {
        return REEX_SAGE_PACK_REBUILD;
    }
    if (new_last == prev_last) {
        return REEX_SAGE_PACK_REUSE;
    }
    if (new_last == prev_last + 1) {
        return REEX_SAGE_PACK_APPEND;
    }
    return REEX_SAGE_PACK_REBUILD;
}

// p_block_align > 1 rounds an append start down to the V block. Rebuild and
// reuse ignore it. Reuse returns nk so the caller packs nothing.
inline int reex_sage_t_off(int packed_nk, int nk, int force, int n_batch, int swa, int causal_prefix, int p_block_align) {
    const int prev = (!force && packed_nk > 0) ? packed_nk - 1 : -1;
    const int act = reex_sage_pack_act(force, prev, nk > 0 ? nk - 1 : -1, causal_prefix, n_batch, swa);
    if (act == REEX_SAGE_PACK_REUSE) {
        return nk;
    }
    if (act == REEX_SAGE_PACK_APPEND) {
        if (p_block_align > 1 && packed_nk > 0) {
            return (packed_nk / p_block_align) * p_block_align;
        }
        return packed_nk;
    }
    return 0;
}

inline bool reex_sage_env_flag(const char * name) {
    const char * value = std::getenv(name);
    return value != nullptr && (std::strcmp(value, "1") == 0 ||
                                std::strcmp(value, "on") == 0 ||
                                std::strcmp(value, "true") == 0);
}

// Full repack every call. The kernels stay the same; this is the numeric oracle.
inline bool reex_sage_recompute_enabled() {
    static const bool on = reex_sage_env_flag("LLAMA_REEX_SAGE_RECOMPUTE");
    return on;
}

// Optional extra check. Not part of the reuse decision unless set.
inline bool reex_sage_prefix_hash_enabled() {
    static const bool on = reex_sage_env_flag("LLAMA_REEX_SAGE_PREFIX_HASH");
    return on;
}

inline int reex_sage_node_i32(const ggml_tensor * node, int fa_idx, int mm_idx) {
    if (node == nullptr) {
        return 0;
    }
    int idx = -1;
    if (node->op == GGML_OP_FLASH_ATTN_EXT) {
        idx = fa_idx;
    } else if (node->op == GGML_OP_MUL_MAT) {
        idx = mm_idx;
    }
    if (idx < 0) {
        return 0;
    }
    return (int) node->op_params[idx];
}

inline int reex_sage_node_layout(const ggml_tensor * node) {
    return reex_sage_node_i32(node, 8, 6);
}

// Stored as il+1. 0 means the graph did not stamp a layer.
inline int reex_sage_node_layer(const ggml_tensor * node) {
    const int stored = reex_sage_node_i32(node, 9, 7);
    return stored > 0 ? stored - 1 : -1;
}

inline int reex_sage_node_swa(const ggml_tensor * node) {
    return reex_sage_node_i32(node, 10, 8) != 0 ? 1 : 0;
}

inline void reex_sage_reg_bind(
        reex_sage_reg_slot & slot, int kind, const void * ptr, int layer, uint64_t epoch) {
    slot.kind = kind;
    slot.ptr = ptr;
    slot.layer = layer;
    slot.epoch = epoch;
    if (kind == REEX_SAGE_SLOT_FULL_V) {
        slot.v_ptr = ptr;
    } else {
        slot.k_ptr = ptr;
    }
}

int reex_sage_reg_nslots();
reex_sage_reg_slot & reex_sage_reg_acquire(int kind, const void * ptr, int layer);
void reex_sage_reg_release(reex_sage_reg_slot & slot);

// 1 when the last query row keeps tokens [0, last] with no holes. Null mask is causal.
// Only the reuse/append length cases need this; a longer jump already rebuilds.
int reex_sage_prefix_causal(
        cudaStream_t stream, const char * mask, int mask_type,
        size_t mask_nb0, size_t mask_nb1, int n_q, int nk);
