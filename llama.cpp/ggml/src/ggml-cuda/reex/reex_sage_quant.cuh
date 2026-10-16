#pragma once

// REEX-owned SageAttention A8W8 quant helpers.
// Isolated from upstream llama.cpp. Payload/scale ABI matches
// llm_quant/reex_attention_dcim/sage_quant.py.

#include "../cpy-utils.cuh"

#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

constexpr int REEX_SAGE_QK = 32;
constexpr float REEX_SAGE_F32_TINY = 1.17549435e-38f;

static __device__ __forceinline__ bool reex_sage_token_kept(
        const char * mask_data, const ggml_type mask_type, const size_t mask_nb0, const int t) {
    if (mask_data == nullptr) {
        return true;
    }
    const float m = (mask_type == GGML_TYPE_F16)
        ? __half2float(reinterpret_cast<const half *>(mask_data + t * mask_nb0)[0])
        : *reinterpret_cast<const float *>(mask_data + t * mask_nb0);
    return isfinite(m) && m > -1.0e20f;
}

// Sequence-level K mean / V scale must not use query 0 of a causal mask
// (that column only keeps token 0). Use the last query: it sees the most
// past tokens. n_q==1 (decode / padding-only) falls back to column 0.
static __device__ __forceinline__ bool reex_sage_kv_stat_kept(
        const char * mask_data, const ggml_type mask_type,
        const size_t mask_nb0, const size_t mask_nb1, const int n_q, const int t) {
    if (mask_data == nullptr) {
        return true;
    }
    const int q = n_q > 1 ? n_q - 1 : 0;
    const char * ptr = mask_data + t * mask_nb0 + q * mask_nb1;
    const float m = (mask_type == GGML_TYPE_F16)
        ? __half2float(reinterpret_cast<const half *>(ptr)[0])
        : *reinterpret_cast<const float *>(ptr);
    return isfinite(m) && m > -1.0e20f;
}

// Q8_0 cache layout is one token stride + 32-wide blocks along head_dim.
// Used for both K (QK) and V (PV) after dequant.
static __device__ __forceinline__ float reex_sage_dequant_q8_channel(
        const char * ptr, const size_t token_nb, const int t, const int c) {
    const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(ptr + t * token_nb) + (c / REEX_SAGE_QK);
    return float(blk->qs[c % REEX_SAGE_QK]) * __half2float(blk->d);
}

static __device__ __forceinline__ float reex_sage_load_channel(
        const char * ptr, const ggml_type type,
        const size_t channel_nb, const size_t token_nb,
        const int t, const int c) {
    if (type == GGML_TYPE_Q8_0) {
        return reex_sage_dequant_q8_channel(ptr, token_nb, t, c);
    }
    const char * value = ptr + size_t(t) * token_nb + size_t(c) * channel_nb;
    if (type == GGML_TYPE_F16) {
        return __half2float(*reinterpret_cast<const half *>(value));
    }
    if (type == GGML_TYPE_BF16) {
        return __bfloat162float(*reinterpret_cast<const nv_bfloat16 *>(value));
    }
    return *reinterpret_cast<const float *>(value);
}

static __device__ __forceinline__ int8_t reex_sage_quant_u7(const float x, const float scale) {
    const int q = __float2int_rn(x / scale);
    return static_cast<int8_t>(max(0, min(127, q)));
}

static __device__ __forceinline__ int8_t reex_sage_quant_s8(const float x, const float scale) {
    const int q = __float2int_rn(x / scale);
    return static_cast<int8_t>(max(-127, min(127, q)));
}

static __device__ __forceinline__ int reex_sage_pack_i8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (int(a) & 0xff) | ((int(b) & 0xff) << 8) | ((int(c) & 0xff) << 16) | ((int(d) & 0xff) << 24);
}

// Same INT32 MAC as scalar q*k, four lanes at once on sm_61+.
static __device__ __forceinline__ int32_t reex_sage_dp4a(int a, int b, int32_t acc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, acc);
#else
    return acc +
        int32_t(int8_t(a)) * int32_t(int8_t(b)) +
        int32_t(int8_t(a >> 8)) * int32_t(int8_t(b >> 8)) +
        int32_t(int8_t(a >> 16)) * int32_t(int8_t(b >> 16)) +
        int32_t(int8_t(a >> 24)) * int32_t(int8_t(b >> 24));
#endif
}

static __device__ __forceinline__ int32_t reex_sage_mac4(
        int8_t a0, int8_t a1, int8_t a2, int8_t a3,
        int8_t b0, int8_t b1, int8_t b2, int8_t b3,
        int32_t acc) {
    return reex_sage_dp4a(reex_sage_pack_i8x4(a0, a1, a2, a3),
                          reex_sage_pack_i8x4(b0, b1, b2, b3), acc);
}

static __device__ __forceinline__ int32_t reex_sage_dot_i8(
        const int8_t * a, const int8_t * b, const int n) {
    int32_t acc = 0;
    const int n4 = n >> 2;
    const int * ia = reinterpret_cast<const int *>(a);
    const int * ib = reinterpret_cast<const int *>(b);
    int j = 0;
    for (; j + 4 <= n4; j += 4) {
        acc = reex_sage_dp4a(ia[j],     ib[j],     acc);
        acc = reex_sage_dp4a(ia[j + 1], ib[j + 1], acc);
        acc = reex_sage_dp4a(ia[j + 2], ib[j + 2], acc);
        acc = reex_sage_dp4a(ia[j + 3], ib[j + 3], acc);
    }
    for (; j < n4; ++j) {
        acc = reex_sage_dp4a(ia[j], ib[j], acc);
    }
    for (int i = n4 << 2; i < n; ++i) {
        acc += int32_t(a[i]) * int32_t(b[i]);
    }
    return acc;
}

// blockDim.x must be a power of two. scratch has blockDim.x floats.
static __device__ __forceinline__ float reex_sage_block_reduce_max(
        float local, const int tid, float * scratch) {
    scratch[tid] = local;
    __syncthreads();
    for (int s = int(blockDim.x) >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            scratch[tid] = fmaxf(scratch[tid], scratch[tid + s]);
        }
        __syncthreads();
    }
    return scratch[0];
}

static __device__ __forceinline__ float reex_sage_block_reduce_sum(
        float local, const int tid, float * scratch) {
    scratch[tid] = local;
    __syncthreads();
    for (int s = int(blockDim.x) >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            scratch[tid] += scratch[tid + s];
        }
        __syncthreads();
    }
    return scratch[0];
}

static __device__ __forceinline__ float reex_sage_block_amax(
        const float * x, const int n, const int tid, float * scratch) {
    float local = 0.0f;
    for (int i = tid; i < n; i += int(blockDim.x)) {
        local = fmaxf(local, fabsf(x[i]));
    }
    return reex_sage_block_reduce_max(local, tid, scratch);
}

static __device__ __forceinline__ float reex_sage_warp_max(float x) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, mask));
    }
    return x;
}

// P/V block size. Default 64 to match later W4/W8 group_size=64.
// Override with LLAMA_REEX_SAGE_GROUP=16 for the tighter activation grid.
static inline int reex_sage_p_block() {
    static const int g = []() {
        const char * value = std::getenv("LLAMA_REEX_SAGE_GROUP");
        if (value == nullptr || value[0] == '\0') {
            return 64;
        }
        const int n = std::atoi(value);
        return n == 16 ? 16 : 64;
    }();
    return g;
}

static inline bool reex_sage_tc_enabled() {
    static const bool on = []() {
        const char * value = std::getenv("LLAMA_REEX_SAGE_TC");
        if (value == nullptr) {
            return true;
        }
        return !(std::strcmp(value, "0") == 0 ||
                 std::strcmp(value, "off") == 0 ||
                 std::strcmp(value, "false") == 0);
    }();
    return on;
}

static inline bool reex_sage_env_on(const char * value) {
    return value != nullptr && (std::strcmp(value, "1") == 0 ||
                                std::strcmp(value, "on") == 0 ||
                                std::strcmp(value, "true") == 0);
}

// Same slots as reex_sage_stamp_epoch. 0 means the graph did not name a KV-cache generation.
static inline uint64_t reex_sage_node_epoch(const ggml_tensor * node) {
    if (node == nullptr) {
        return 0;
    }
    int idx = -1;
    if (node->op == GGML_OP_FLASH_ATTN_EXT) {
        idx = 6;
    } else if (node->op == GGML_OP_MUL_MAT) {
        idx = 4;
    }
    if (idx < 0) {
        return 0;
    }
    const uint32_t lo = (uint32_t) node->op_params[idx];
    const uint32_t hi = (uint32_t) node->op_params[idx + 1];
    return (uint64_t) lo | ((uint64_t) hi << 32);
}

// Runtime default is OFF. Enable with LLAMA_REEX_SAGE_A8W8=1.
static inline bool reex_sage_a8w8_cuda() {
    static const bool on = []() {
        return reex_sage_env_on(std::getenv("LLAMA_REEX_SAGE_A8W8"));
    }();
    return on;
}

// Vision has its own runtime gate so text A8W8 can remain disabled independently.
static inline bool reex_sage_vision_compiled() {
#ifdef REEX_SAGE_VISION
    return true;
#else
    return false;
#endif
}

static inline bool reex_sage_fused_prefill_enabled() {
    static const bool on = []() {
        const char * value = std::getenv("LLAMA_REEX_SAGE_FUSED_PREFILL");
        return value != nullptr && (std::strcmp(value, "1") == 0 ||
                                    std::strcmp(value, "on") == 0 ||
                                    std::strcmp(value, "true") == 0);
    }();
    return on;
}

// Vision Sage is opt-in while the F16/BF16 K/V paths are being validated.
static inline bool reex_sage_vision_enabled() {
    static const bool on = reex_sage_env_on(std::getenv("LLAMA_REEX_SAGE_VISION"));
    return on;
}

static inline bool reex_sage_trace_enabled() {
    static const bool on = []() {
        const char * value = std::getenv("LLAMA_REEX_SAGE_TRACE");
        return value != nullptr && (std::strcmp(value, "1") == 0 ||
                                    std::strcmp(value, "on") == 0 ||
                                    std::strcmp(value, "true") == 0);
    }();
    return on;
}

static inline bool reex_sage_time_enabled() {
    static const bool on = []() {
        const char * value = std::getenv("LLAMA_REEX_SAGE_TIME");
        return value != nullptr && (std::strcmp(value, "1") == 0 ||
                                    std::strcmp(value, "on") == 0 ||
                                    std::strcmp(value, "true") == 0);
    }();
    return on;
}
