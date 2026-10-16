#include "reex_sage_fused_decode.cuh"

#include "reex_sage_v_pc_cuda.cuh"
#include "reex_sage_v_pc_store.h"

#include "../cpy-utils.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

// Additive path-1a consumer for trees that already ship an incremental fused decode.
// Does NOT redefine reex_sage_fused_decode / _supported.

namespace {

constexpr int REEX_1A_MAX_D = 256;
constexpr int REEX_1A_QK = 32;

// QK: INT8×INT8 → INT32 MAC per Q8_0 block along head_dim, then × k_d.
__device__ __forceinline__ float reex_sage_1a_qk_score_q8_0(
        const int8_t * q8, const block_q8_0 * kb, const int D,
        const float q_scale, const float attn_scale) {
    float score = 0.0f;
    const int n_blocks = D / REEX_1A_QK;
    for (int b = 0; b < n_blocks; ++b) {
        int32_t acc = 0;
        const int8_t * qs = kb[b].qs;
        const int off = b * REEX_1A_QK;
        for (int i = 0; i < REEX_1A_QK; ++i) {
            acc += int32_t(q8[off + i]) * int32_t(qs[i]);
        }
        score += float(acc) * __half2float(kb[b].d);
    }
    return score * q_scale * attn_scale;
}

template<bool Q_F16>
__global__ void reex_sage_decode_i8v_kernel(
        const char * q_data, const char * k_data,
        const int8_t * v_payload, const float * v_scale,
        const char * mask_data, float * dst_data,
        float * logits_all, int8_t * p8_all, float * pscale_all,
        const int D, const int DV, const int NK, const int GQA,
        const int n_embd_gqa,
        const size_t q_nb2, const size_t q_nb3,
        const size_t k_nb1, const size_t k_nb2, const size_t k_nb3,
        const size_t mask_nb0, const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb3,
        const float scale) {
    const int tid = int(threadIdx.x);
    const int head = int(blockIdx.x);
    const int batch = int(blockIdx.y);
    if (head >= gridDim.x || batch >= gridDim.y) {
        return;
    }

    __shared__ float q[REEX_1A_MAX_D];
    __shared__ int8_t q8[REEX_1A_MAX_D];
    __shared__ float reduce;

    const int n_head = int(gridDim.x);
    const size_t qrow = size_t(batch) * n_head + head;
    const int n_ps = (NK + REEX_1A_QK - 1) / REEX_1A_QK;
    float * logits = logits_all + qrow * NK;
    int8_t * p8 = p8_all + qrow * NK;
    float * pscale = pscale_all + qrow * n_ps;

    const char * q_ptr = q_data + batch*q_nb3 + head*q_nb2;
    const int kv_head = head / GQA;
    const char * k_ptr = k_data + batch*k_nb3 + kv_head*k_nb2;
    const int ch0 = kv_head * DV;

    for (int i = tid; i < D; i += blockDim.x) {
        q[i] = Q_F16 ? __half2float(reinterpret_cast<const half *>(q_ptr)[i])
                     : reinterpret_cast<const float *>(q_ptr)[i];
    }
    __syncthreads();

    if (tid == 0) {
        float amax = 0.0f;
        for (int i = 0; i < D; ++i) {
            amax = fmaxf(amax, fabsf(q[i]));
        }
        reduce = amax / 127.0f;
        if (reduce == 0.0f) {
            reduce = 1.0f;
        }
    }
    __syncthreads();
    for (int i = tid; i < D; i += blockDim.x) {
        q8[i] = static_cast<int8_t>(__float2int_rn(q[i] / reduce));
    }
    __syncthreads();

    if (tid == 0) {
        // Sage-style QK: INT8×INT8 → INT32 per Q8_0 block (matches path 1b / packed).
        for (int t = 0; t < NK; ++t) {
            const block_q8_0 * kb = reinterpret_cast<const block_q8_0 *>(k_ptr + t*k_nb1);
            float m = 0.0f;
            if (mask_data != nullptr) {
                m = __half2float(reinterpret_cast<const half *>(mask_data + t*mask_nb0)[0]);
            }
            logits[t] = reex_sage_1a_qk_score_q8_0(q8, kb, D, reduce, scale) + m;
        }

        float max_logit = -1.0e30f;
        for (int t = 0; t < NK; ++t) {
            max_logit = fmaxf(max_logit, logits[t]);
        }
        float sum = 0.0f;
        for (int t = 0; t < NK; ++t) {
            logits[t] = expf(logits[t] - max_logit);
            sum += logits[t];
        }
        const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (int t = 0; t < NK; ++t) {
            logits[t] *= inv_sum;
        }
        for (int tile = 0; tile < NK; tile += REEX_1A_QK) {
            const int end = min(tile + REEX_1A_QK, NK);
            float amax = 0.0f;
            for (int t = tile; t < end; ++t) {
                amax = fmaxf(amax, logits[t]);
            }
            const float d = amax > 0.0f ? amax / 127.0f : 1.0f;
            pscale[tile / REEX_1A_QK] = d;
            for (int t = tile; t < end; ++t) {
                p8[t] = static_cast<int8_t>(__float2int_rn(logits[t] / d));
            }
        }
    }
    __syncthreads();

    // PV: INT8×INT8 → INT32 with resident per-channel V scales.
    for (int c = tid; c < DV; c += blockDim.x) {
        float out = 0.0f;
        const float sv = v_scale[ch0 + c];
        for (int tile = 0; tile < NK; tile += REEX_1A_QK) {
            const float ps = pscale[tile / REEX_1A_QK];
            const int end = min(tile + REEX_1A_QK, NK);
            int32_t acc = 0;
            for (int t = tile; t < end; ++t) {
                const int8_t v8 = v_payload[t * n_embd_gqa + ch0 + c];
                acc += int32_t(p8[t]) * int32_t(v8);
            }
            out += float(acc) * ps * sv;
        }
        char * dst_ptr = reinterpret_cast<char *>(dst_data) + batch*dst_nb3 + head*dst_nb1 + c*dst_nb0;
        *reinterpret_cast<float *>(dst_ptr) = out;
    }
}

} // namespace

bool reex_sage_fused_decode_per_channel_v_supported(
        const ggml_tensor * q, const ggml_tensor * k,
        const int8_t * v_payload, const float * v_scale,
        int nk, int dv) {
    return q != nullptr && k != nullptr && v_payload != nullptr && v_scale != nullptr &&
        q->ne[1] == 1 && q->ne[0] <= REEX_1A_MAX_D && dv <= REEX_1A_MAX_D &&
        nk > 0 &&
        k->type == GGML_TYPE_Q8_0 && q->type == GGML_TYPE_F32;
}

void reex_sage_fused_decode_per_channel_v(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const int8_t * v_payload, const float * v_scale,
        int n_embd_gqa, int nk) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    const int D = int(q->ne[0]);
    const int DV = int(dst->ne[0]);
    const int NK = nk;
    const int gqa = int(q->ne[2] / k->ne[2]);
    float scale = 1.0f;
    memcpy(&scale, dst->op_params, sizeof(float));
    const int n_head = int(q->ne[2]);
    const int n_batch = int(q->ne[3]);
    const int n_ps = (NK + REEX_1A_QK - 1) / REEX_1A_QK;
    ggml_cuda_pool_alloc<float> logits_alloc(ctx.pool(), size_t(n_head) * n_batch * NK);
    ggml_cuda_pool_alloc<int8_t> p8_alloc(ctx.pool(), size_t(n_head) * n_batch * NK);
    ggml_cuda_pool_alloc<float> ps_alloc(ctx.pool(), size_t(n_head) * n_batch * n_ps);
    const dim3 grid((unsigned) n_head, (unsigned) n_batch, 1);
    reex_sage_decode_i8v_kernel<false><<<grid, 256, 0, ctx.stream()>>>(
        (const char *) q->data, (const char *) k->data,
        v_payload, v_scale,
        mask ? (const char *) mask->data : nullptr, (float *) dst->data,
        logits_alloc.get(), p8_alloc.get(), ps_alloc.get(),
        D, DV, NK, gqa, n_embd_gqa, q->nb[2], q->nb[3], k->nb[1], k->nb[2], k->nb[3],
        mask ? mask->nb[0] : 0,
        dst->nb[0], dst->nb[1], dst->nb[3], scale);
    CUDA_CHECK(cudaGetLastError());
}

bool reex_sage_try_fused_decode_per_channel_v(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst == nullptr || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    if (!reex_sage::v_pc_env_enabled()) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    if (q == nullptr || k == nullptr || v == nullptr || q->ne[1] != 1) {
        return false;
    }
    const int8_t * payload = nullptr;
    const float * scale = nullptr;
    int32_t n_len = 0, n_cap = 0, n_embd_gqa = 0;
    if (!reex_sage_v_pc_device_buffers(v, &payload, &scale, &n_len, &n_cap, &n_embd_gqa)) {
        return false;
    }
    // After llama-graph permute: K is [D, n_kv_padded, n_head_kv, ns].
    // Host n_len can lag under CUDA Graph replay; fall back to padded n_kv.
    const int nk_pad = int(k->ne[1]);
    const int nk = (n_len > 0) ? std::min(nk_pad, int(n_len)) : nk_pad;
    const int DV = int(dst->ne[0]);
    if (nk <= 0 || nk > n_cap || n_embd_gqa < DV || DV <= 0 || (n_embd_gqa % DV) != 0) {
        return false;
    }
    if (!reex_sage_fused_decode_per_channel_v_supported(q, k, payload, scale, nk, DV)) {
        return false;
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        fprintf(stderr, "reex_sage: path-1a per-channel V decode engaged (n_embd_gqa=%d nk=%d n_len=%d k_ne1=%d)\n",
                n_embd_gqa, nk, n_len, nk_pad);
    }
    reex_sage_fused_decode_per_channel_v(ctx, dst, payload, scale, n_embd_gqa, nk);
    return true;
}
