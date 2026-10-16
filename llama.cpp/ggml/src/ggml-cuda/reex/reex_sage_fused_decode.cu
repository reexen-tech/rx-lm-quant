#include "reex_sage_fused_decode.cuh"
#include "reex_sage_quant.cuh"
#include "reex_sage_registry.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int REEX_SAGE_MAX_D = 256;

// Decode-only A8W8. QK/PV follow sage_quant.py (see reex_sage_quant.cuh):
//   Q: per-token INT8 after applying attn scale
//   K: per-token INT8 on raw K (mean is NOT baked in). k_mean stores the running
//      SUM of kept K, not μ. Append adds the new token; a rebuild writes the same
//      left-to-right sum, so dropping the slot does not change Q·μ = Q·sum/count.
//   QK: int32 acc, then * q_scale * k_scale[t] - Q·μ
//   P/V: per-block (p_block=64, same as prefill) u7 P and per-block×per-channel s8 V.
//        O[c] = Σ_blk float(Σ_{t∈blk} p8[t]·v8[t,c]) · ps[blk] · vs[blk,c]
//   V packed layout is channel-major: v8[c * cap_nk + t]
//   V scale layout: vs[(head * n_v_blocks + blk) * DV + c]
// pack_mode: 0 rebuild, 1 reuse, 2 append (repack only the last p_block from Q8_0).
// Hot path is two Graph-safe launches: update_q8 + decode_packed.

static __device__ __forceinline__ void reex_sage_scan_mask(
        const char * mask_data, const size_t mask_nb0, const int NK, int & last, int & n_kept) {
    if (mask_data == nullptr) {
        last = NK - 1;
        n_kept = NK;
        return;
    }
    last = -1;
    n_kept = 0;
    for (int t = 0; t < NK; ++t) {
        if (reex_sage_token_kept(mask_data, GGML_TYPE_F16, mask_nb0, t)) {
            last = t;
            n_kept += 1;
        }
    }
}

// One block per KV head. Rebuild / append / reuse all stay in this kernel so
// CUDA Graph sees a fixed launch sequence. Packs INT8 directly from Q8_0.
__global__ void reex_sage_decode_update_q8(
        const char * k_data, const char * v_data,
        const char * mask_data, const size_t mask_nb0,
        int8_t * k8, float * k_scale, float * k_mean, int * k_count,
        int8_t * v8, float * v_scale, int * d_last,
        const int D, const int DV, const int NK, const int cap_nk, const int n_kv_head, const int p_block,
        const int force_rebuild,
        const size_t k_nb1, const size_t k_nb2, const size_t k_nb3,
        const size_t v_nb1, const size_t v_nb2, const size_t v_nb3) {
    const int tid = int(threadIdx.x);
    const int kv_head = int(blockIdx.x);
    const int batch = int(blockIdx.y);
    __shared__ float kw[REEX_SAGE_MAX_D];
    __shared__ float red[256];
    __shared__ int last_s;
    __shared__ int mode_s;
    __shared__ float ks;

    const size_t head = size_t(batch) * n_kv_head + kv_head;
    int * count = k_count + head;
    if (tid == 0) {
        int n_kept = 0;
        reex_sage_scan_mask(mask_data, mask_nb0, NK, last_s, n_kept);
        const int prev = *count - 1;
        const int causal = (last_s >= 0 && n_kept == last_s + 1) ? 1 : 0;
        mode_s = reex_sage_pack_act(force_rebuild, prev, last_s, causal, 1, 0);
        if (kv_head == 0 && batch == 0) {
            *d_last = last_s;
        }
    }
    __syncthreads();
    const int last = last_s;
    const int mode = mode_s;
    if (mode == 1 || last < 0) {
        return;
    }

    const char * k_ptr = k_data + batch * k_nb3 + kv_head * k_nb2;
    const char * v_ptr = v_data + batch * v_nb3 + kv_head * v_nb2;
    float * mean = k_mean + head * D;
    int8_t * k8_base = k8 + head * cap_nk * D;
    float * ks_base = k_scale + head * cap_nk;
    int8_t * v8_base = v8 + head * cap_nk * DV;
    const int n_v_blocks = (cap_nk + p_block - 1) / p_block;
    float * vs_head = v_scale + head * n_v_blocks * DV;

    const auto pack_v_block = [&](const int t0, const int t1) {
        const int blk = t0 / p_block;
        float * vs = vs_head + blk * DV;
        for (int c = tid; c < DV; c += int(blockDim.x)) {
            float amax = 0.0f;
            for (int t = t0; t < t1; ++t) {
                amax = fmaxf(amax, fabsf(reex_sage_dequant_q8_channel(v_ptr, v_nb1, t, c)));
            }
            vs[c] = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
            for (int t = t0; t < t1; ++t) {
                v8_base[c * cap_nk + t] = reex_sage_quant_s8(
                    reex_sage_dequant_q8_channel(v_ptr, v_nb1, t, c), vs[c]);
            }
        }
    };

    const auto pack_k_token = [&](const int t) {
        for (int d = tid; d < D; d += int(blockDim.x)) {
            kw[d] = reex_sage_dequant_q8_channel(k_ptr, k_nb1, t, d);
        }
        __syncthreads();
        const float amax = reex_sage_block_amax(kw, D, tid, red);
        if (tid == 0) {
            ks = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
            ks_base[t] = ks;
        }
        __syncthreads();
        int8_t * out = k8_base + size_t(t) * D;
        for (int d = tid; d < D; d += int(blockDim.x)) {
            out[d] = reex_sage_quant_s8(kw[d], ks);
        }
        __syncthreads();
    };

    if (mode == 2) {
        pack_k_token(last);
        const int n1 = *count + 1;
        for (int d = tid; d < D; d += int(blockDim.x)) {
            mean[d] += kw[d];
        }
        if (tid == 0) {
            *count = n1;
        }
        __syncthreads();
        const int t0 = (last / p_block) * p_block;
        pack_v_block(t0, last + 1);
        return;
    }

    for (int d = tid; d < D; d += int(blockDim.x)) {
        float sum = 0.0f;
        int n = 0;
        for (int t = 0; t < NK; ++t) {
            if (!reex_sage_token_kept(mask_data, GGML_TYPE_F16, mask_nb0, t)) {
                continue;
            }
            sum += reex_sage_dequant_q8_channel(k_ptr, k_nb1, t, d);
            n += 1;
        }
        mean[d] = sum;
        if (tid == 0 && d == 0) {
            *count = n;
        }
    }
    __syncthreads();
    for (int t = 0; t < NK; ++t) {
        if (reex_sage_token_kept(mask_data, GGML_TYPE_F16, mask_nb0, t)) {
            pack_k_token(t);
        }
    }
    const int n_use = last + 1;
    for (int t0 = 0; t0 < n_use; t0 += p_block) {
        const int t1 = t0 + p_block < n_use ? t0 + p_block : n_use;
        pack_v_block(t0, t1);
        __syncthreads();
    }
}

template<bool Q_F16>
__global__ void reex_sage_decode_packed_kernel(
        const char * q_data, const int8_t * k8, const float * k_scale,
        const int8_t * v8, const float * v_scale, const float * k_sum, const int * k_count,
        const char * mask_data, float * dst_data, const int * d_last,
        float * logits_all, int8_t * p8_all, float * p_scale_all,
        const int D, const int DV, const int NK, const int cap_nk, const int GQA, const int n_kv_head, const int p_block,
        const size_t q_nb2, const size_t q_nb3,
        const size_t mask_nb0, const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb3,
        const float scale) {
    const int tid = int(threadIdx.x);
    const int head = int(blockIdx.x);
    const int batch = int(blockIdx.y);
    __shared__ float q[REEX_SAGE_MAX_D];
    __shared__ int8_t q8[REEX_SAGE_MAX_D];
    __shared__ float red[256];
    __shared__ float q_scale;
    __shared__ float q_dot_mean;

    const int n_head = int(gridDim.x);
    const size_t qrow = size_t(batch) * n_head + head;
    const int n_scale = (cap_nk + p_block - 1) / p_block;
    float * logits = logits_all + qrow * size_t(cap_nk);
    int8_t * p8 = p8_all + qrow * size_t(cap_nk);
    float * p_scale = p_scale_all + qrow * n_scale;

    const char * q_ptr = q_data + batch * q_nb3 + head * q_nb2;
    const int kv_head = head / GQA;
    const int8_t * k_base = k8 + (size_t(batch) * n_kv_head + kv_head) * cap_nk * D;
    const float * ks = k_scale + (size_t(batch) * n_kv_head + kv_head) * cap_nk;
    const int n_v_blocks = (cap_nk + p_block - 1) / p_block;
    const int8_t * v_base = v8 + (size_t(batch) * n_kv_head + kv_head) * cap_nk * DV;
    const float * vs = v_scale + (size_t(batch) * n_kv_head + kv_head) * n_v_blocks * DV;
    const float * sumk = k_sum + (size_t(batch) * n_kv_head + kv_head) * D;
    const int n_kept = k_count[size_t(batch) * n_kv_head + kv_head];
    const float inv_n = n_kept > 0 ? 1.0f / float(n_kept) : 0.0f;
    int n_use = NK;
    if (d_last != nullptr) {
        const int last = *d_last;
        if (last >= 0 && last < NK) {
            n_use = last + 1;
        }
    }

    for (int i = tid; i < D; i += int(blockDim.x)) {
        const float qv = Q_F16 ? __half2float(reinterpret_cast<const half *>(q_ptr)[i])
                               : reinterpret_cast<const float *>(q_ptr)[i];
        q[i] = qv * scale;
    }
    __syncthreads();
    {
        const float amax = reex_sage_block_amax(q, D, tid, red);
        if (tid == 0) {
            q_scale = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
        }
        __syncthreads();
    }
    for (int i = tid; i < D; i += int(blockDim.x)) {
        q8[i] = reex_sage_quant_s8(q[i], q_scale);
    }
    {
        float local = 0.0f;
        for (int d = tid; d < D; d += int(blockDim.x)) {
            local += q[d] * sumk[d];
        }
        const float dot = reex_sage_block_reduce_sum(local, tid, red);
        if (tid == 0) {
            q_dot_mean = dot * inv_n;
        }
    }
    __syncthreads();

    for (int t = tid; t < n_use; t += int(blockDim.x)) {
        const int32_t acc = reex_sage_dot_i8(q8, k_base + t * D, D);
        float m = 0.0f;
        if (mask_data != nullptr) {
            m = __half2float(reinterpret_cast<const half *>(mask_data + t * mask_nb0)[0]);
        }
        logits[t] = float(acc) * q_scale * ks[t] - q_dot_mean + m;
    }
    __syncthreads();

    {
        float local = -1.0e30f;
        for (int t = tid; t < n_use; t += int(blockDim.x)) {
            local = fmaxf(local, logits[t]);
        }
        const float max_logit = reex_sage_block_reduce_max(local, tid, red);
        float sum_local = 0.0f;
        for (int t = tid; t < n_use; t += int(blockDim.x)) {
            logits[t] = expf(logits[t] - max_logit);
            sum_local += logits[t];
        }
        const float sum = reex_sage_block_reduce_sum(sum_local, tid, red);
        const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (int t = tid; t < n_use; t += int(blockDim.x)) {
            logits[t] *= inv_sum;
        }
    }
    __syncthreads();
    const int n_p_blocks = (n_use + p_block - 1) / p_block;
    for (int b = tid; b < n_p_blocks; b += int(blockDim.x)) {
        const int t0 = b * p_block;
        const int t1 = t0 + p_block < n_use ? t0 + p_block : n_use;
        float amax = 0.0f;
        for (int t = t0; t < t1; ++t) {
            amax = fmaxf(amax, logits[t]);
        }
        p_scale[b] = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
    }
    __syncthreads();
    for (int t = tid; t < n_use; t += int(blockDim.x)) {
        p8[t] = reex_sage_quant_u7(logits[t], p_scale[t / p_block]);
    }
    __syncthreads();

    for (int c = tid; c < DV; c += int(blockDim.x)) {
        float out = 0.0f;
        const int8_t * vrow = v_base + c * cap_nk;
        for (int b = 0; b < n_p_blocks; ++b) {
            const int t0 = b * p_block;
            const int t1 = t0 + p_block < n_use ? t0 + p_block : n_use;
            int32_t acc = 0;
            int t = t0;
            for (; t + 4 <= t1; t += 4) {
                const int p = reex_sage_pack_i8x4(p8[t], p8[t + 1], p8[t + 2], p8[t + 3]);
                const int v4 = *reinterpret_cast<const int *>(vrow + t);
                acc = reex_sage_dp4a(p, v4, acc);
            }
            for (; t < t1; ++t) {
                acc += int32_t(p8[t]) * int32_t(vrow[t]);
            }
            out += float(acc) * p_scale[b] * vs[b * DV + c];
        }
        char * dst_ptr = reinterpret_cast<char *>(dst_data) + batch * dst_nb3 + head * dst_nb1 + c * dst_nb0;
        *reinterpret_cast<float *>(dst_ptr) = out;
    }
}

using reex_sage_decode_slot = reex_sage_reg_slot;

static void reex_sage_slot_release(reex_sage_decode_slot & slot) {
    reex_sage_reg_release(slot);
}

__global__ void reex_sage_grow_rows(
        const int8_t * src, int8_t * dst,
        const int old_stride, const int new_stride, const int n_copy, const int row_base) {
    const int col = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int row = row_base + (int) blockIdx.y;
    if (col >= n_copy) {
        return;
    }
    dst[size_t(row) * new_stride + col] = src[size_t(row) * old_stride + col];
}

static void reex_sage_copy_rows(
        cudaStream_t stream, const void * src, void * dst,
        const int old_stride, const int new_stride, const int n_copy, const int n_rows) {
    if (n_copy <= 0 || n_rows <= 0) {
        return;
    }
    const int y_max = 65535;
    const dim3 block(128);
    for (int row0 = 0; row0 < n_rows; row0 += y_max) {
        const int rows = n_rows - row0 > y_max ? y_max : n_rows - row0;
        const dim3 grid((unsigned) ((n_copy + 127) / 128), (unsigned) rows);
        reex_sage_grow_rows<<<grid, block, 0, stream>>>(
            (const int8_t *) src, (int8_t *) dst, old_stride, new_stride, n_copy, row0);
    }
}

static void reex_sage_slot_alloc_fresh(
        reex_sage_decode_slot & slot,
        const int cap_nk, const int D, const int DV, const int n_kv, const int n_head,
        const int batch, const int p_block) {
    const size_t heads = size_t(n_kv) * batch;
    const size_t qheads = size_t(n_head) * batch;
    const int n_v_blocks = (cap_nk + p_block - 1) / p_block;
    CUDA_CHECK(cudaMalloc(&slot.k8, heads * cap_nk * D));
    CUDA_CHECK(cudaMalloc(&slot.k_scale, heads * cap_nk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&slot.k_mean, heads * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&slot.v8, heads * cap_nk * DV));
    CUDA_CHECK(cudaMalloc(&slot.v_scale, heads * n_v_blocks * DV * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&slot.logits, qheads * cap_nk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&slot.p8, qheads * cap_nk));
    CUDA_CHECK(cudaMalloc(&slot.p_scale, qheads * n_v_blocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&slot.k_count, heads * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&slot.d_last, sizeof(int)));
    CUDA_CHECK(cudaMemset(slot.k_count, 0, heads * sizeof(int)));
    CUDA_CHECK(cudaMemset(slot.d_last, 0xff, sizeof(int)));
    slot.cap_nk = cap_nk;
    slot.p_block = p_block;
    slot.d = D;
    slot.dv = DV;
    slot.n_kv = n_kv;
    slot.n_head = n_head;
    slot.batch = batch;
}

static void reex_sage_slot_ensure(
        reex_sage_decode_slot & slot, cudaStream_t stream,
        const int cap_nk, const int D, const int DV, const int n_kv, const int n_head,
        const int batch, const int p_block) {
    if (slot.k8 != nullptr && slot.cap_nk >= cap_nk && slot.d == D &&
        slot.dv == DV && slot.n_kv == n_kv && slot.n_head == n_head &&
        slot.batch == batch && slot.p_block == p_block) {
        return;
    }
    const bool grow = slot.k8 != nullptr && slot.cap_nk > 0 && slot.cap_nk < cap_nk &&
        slot.d == D && slot.dv == DV && slot.n_kv == n_kv && slot.n_head == n_head &&
        slot.batch == batch && slot.p_block == p_block;
    // A longer context of the same cache must keep the running mean. Zeroing
    // the count here forces a full rescan, which does not match a slot that
    // was already large enough to only append.
    if (!grow) {
        reex_sage_slot_release(slot);
        reex_sage_slot_alloc_fresh(slot, cap_nk, D, DV, n_kv, n_head, batch, p_block);
        return;
    }
    const int old_cap = slot.cap_nk;
    const size_t heads = size_t(n_kv) * batch;
    const size_t qheads = size_t(n_head) * batch;
    const int n_v_blocks = (cap_nk + p_block - 1) / p_block;
    const int old_v_blocks = (old_cap + p_block - 1) / p_block;
    int8_t * k8 = nullptr;
    float * k_scale = nullptr;
    int8_t * v8 = nullptr;
    float * v_scale = nullptr;
    float * logits = nullptr;
    int8_t * p8 = nullptr;
    float * p_scale = nullptr;
    CUDA_CHECK(cudaMalloc(&k8, heads * cap_nk * D));
    CUDA_CHECK(cudaMalloc(&k_scale, heads * cap_nk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&v8, heads * cap_nk * DV));
    CUDA_CHECK(cudaMalloc(&v_scale, heads * n_v_blocks * DV * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&logits, qheads * cap_nk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&p8, qheads * cap_nk));
    CUDA_CHECK(cudaMalloc(&p_scale, qheads * n_v_blocks * sizeof(float)));
    reex_sage_copy_rows(stream, slot.k8, k8, old_cap * D, cap_nk * D, old_cap * D, (int) heads);
    reex_sage_copy_rows(stream, slot.k_scale, k_scale,
        old_cap * (int) sizeof(float), cap_nk * (int) sizeof(float),
        old_cap * (int) sizeof(float), (int) heads);
    reex_sage_copy_rows(stream, slot.v8, v8, old_cap, cap_nk, old_cap, (int) heads * DV);
    reex_sage_copy_rows(stream, slot.v_scale, v_scale,
        old_v_blocks * DV * (int) sizeof(float), n_v_blocks * DV * (int) sizeof(float),
        old_v_blocks * DV * (int) sizeof(float), (int) heads);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(slot.k8);
    cudaFree(slot.k_scale);
    cudaFree(slot.v8);
    cudaFree(slot.v_scale);
    cudaFree(slot.logits);
    cudaFree(slot.p8);
    cudaFree(slot.p_scale);
    slot.k8 = k8;
    slot.k_scale = k_scale;
    slot.v8 = v8;
    slot.v_scale = v_scale;
    slot.logits = logits;
    slot.p8 = p8;
    slot.p_scale = p_scale;
    slot.cap_nk = cap_nk;
}

static reex_sage_decode_slot & reex_sage_slot_for(const void * k_ptr, int layer) {
    return reex_sage_reg_acquire(REEX_SAGE_SLOT_DECODE, k_ptr, layer);
}

static int reex_sage_next_cap(int nk) {
    int cap = 256;
    // 2^30 is the last power of two that fits in a signed int. Stop before doubling past it.
    while (cap < nk && cap <= (1 << 29)) {
        cap *= 2;
    }
    if (cap >= nk) {
        return cap;
    }
    const int rounded = nk > 2147483584 ? nk : ((nk + 63) & ~63);
    return rounded > 0 ? rounded : nk;
}

static void reex_sage_launch_decode(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * q, ggml_tensor * dst,
        const char * mask_ptr, const size_t mask_nb0,
        const int8_t * k8, const float * k_scale, const float * k_sum, const int * k_count,
        const int8_t * v8, const float * v_scale, const int * d_last,
        float * logits, int8_t * p8, float * p_scale,
        const int D, const int DV, const int NK, const int cap_nk,
        const int gqa, const int n_kv_head, const int n_head, const int n_batch,
        const int p_block, const float scale) {
    reex_sage_decode_packed_kernel<false><<<dim3((unsigned) n_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
        (const char *) q->data, k8, k_scale, v8, v_scale, k_sum, k_count,
        mask_ptr, (float *) dst->data, d_last, logits, p8, p_scale,
        D, DV, NK, cap_nk, gqa, n_kv_head, p_block, q->nb[2], q->nb[3],
        mask_nb0, dst->nb[0], dst->nb[1], dst->nb[3], scale);
}

} // namespace

bool reex_sage_fused_decode_head_refused(const ggml_tensor * dst) {
    if (!reex_sage_a8w8_cuda() || dst == nullptr || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    if (q == nullptr || k == nullptr || v == nullptr || q->ne[1] != 1) {
        return false;
    }
    if (k->type != GGML_TYPE_Q8_0 || v->type != GGML_TYPE_Q8_0) {
        return false;
    }
    // try_fused_decode already returned false. Q8 decode has no other Sage kernel.
    const int d = (int) q->ne[0];
    const int dv = (int) v->ne[0];
    if (d > REEX_SAGE_MAX_D || dv > REEX_SAGE_MAX_D) {
        GGML_ABORT("reex_sage: decode head_dim D=%d DV=%d exceeds supported %d; refusing official FA fallback\n",
                   d, dv, REEX_SAGE_MAX_D);
    }
    GGML_ABORT("reex_sage: Q8 decode must stay on the Sage kernel; refusing official FA fallback\n");
    return false;
}

bool reex_sage_fused_decode_supported(const ggml_tensor * dst) {
    if (dst == nullptr || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    return q != nullptr && k != nullptr && v != nullptr &&
        q->ne[1] == 1 && q->ne[0] <= REEX_SAGE_MAX_D && v->ne[0] <= REEX_SAGE_MAX_D &&
        k->ne[1] > 0 &&
        (q->ne[0] % REEX_SAGE_QK) == 0 && (v->ne[0] % REEX_SAGE_QK) == 0 &&
        k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0 &&
        q->type == GGML_TYPE_F32;
}

void reex_sage_fused_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (reex_sage_node_layout(dst) != REEX_SAGE_V_FA) {
        GGML_ABORT("reex_sage: decode requires the graph to stamp FA V layout\n");
    }
    const int D = int(q->ne[0]);
    const int DV = int(v->ne[0]);
    const int NK = int(k->ne[1]);
    const int gqa = int(q->ne[2] / k->ne[2]);
    float scale = 1.0f;
    memcpy(&scale, dst->op_params, sizeof(float));
    const int n_head = int(q->ne[2]);
    const int n_batch = int(q->ne[3]);
    const int n_kv_head = int(k->ne[2]);
    const char * mask_ptr = mask ? (const char *) mask->data : nullptr;
    const size_t mask_nb0 = mask ? mask->nb[0] : 0;
    const int cap_nk = reex_sage_next_cap(NK);
    const int p_block = reex_sage_p_block();
    const int n_v_blocks_nk = (NK + p_block - 1) / p_block;
    const int sage_layer = reex_sage_node_layer(dst);
    const int sage_swa = reex_sage_node_swa(dst);
    reex_sage_decode_slot & slot = reex_sage_slot_for(k->data, sage_layer);
    const uint64_t node_epoch = reex_sage_node_epoch(dst);
    const bool epoch_ok = node_epoch != 0 && slot.epoch == node_epoch;
    const int force_rebuild = (reex_sage_recompute_enabled() || !epoch_ok || n_batch > 1 || sage_swa) ? 1 : 0;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    const bool slot_ready = slot.k8 != nullptr && slot.cap_nk >= cap_nk &&
        slot.d == D && slot.dv == DV && slot.n_kv == n_kv_head && slot.n_head == n_head &&
        slot.batch == n_batch && slot.p_block == p_block;
    if (capture == cudaStreamCaptureStatusActive && !slot_ready) {
        const int n_scale = (NK + p_block - 1) / p_block;
        ggml_cuda_pool_alloc<int8_t> k8_alloc(ctx.pool(), size_t(n_kv_head) * n_batch * NK * D);
        ggml_cuda_pool_alloc<float> ksc_alloc(ctx.pool(), size_t(n_kv_head) * n_batch * NK);
        ggml_cuda_pool_alloc<float> mean_alloc(ctx.pool(), size_t(n_kv_head) * n_batch * D);
        ggml_cuda_pool_alloc<int> count_alloc(ctx.pool(), size_t(n_kv_head) * n_batch);
        ggml_cuda_pool_alloc<int8_t> v8_alloc(ctx.pool(), size_t(n_kv_head) * n_batch * NK * DV);
        ggml_cuda_pool_alloc<float> vsc_alloc(ctx.pool(), size_t(n_kv_head) * n_batch * n_v_blocks_nk * DV);
        ggml_cuda_pool_alloc<float> logits_alloc(ctx.pool(), size_t(n_head) * n_batch * NK);
        ggml_cuda_pool_alloc<int8_t> p8_alloc(ctx.pool(), size_t(n_head) * n_batch * NK);
        ggml_cuda_pool_alloc<float> ps_alloc(ctx.pool(), size_t(n_head) * n_batch * n_scale);
        ggml_cuda_pool_alloc<int> last_alloc(ctx.pool(), 1);
        CUDA_CHECK(cudaMemsetAsync(count_alloc.get(), 0, size_t(n_kv_head) * n_batch * sizeof(int), ctx.stream()));
        CUDA_CHECK(cudaMemsetAsync(last_alloc.get(), 0xff, sizeof(int), ctx.stream()));
        reex_sage_decode_update_q8<<<dim3((unsigned) n_kv_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
            (const char *) k->data, (const char *) v->data, mask_ptr, mask_nb0,
            k8_alloc.get(), ksc_alloc.get(), mean_alloc.get(), count_alloc.get(),
            v8_alloc.get(), vsc_alloc.get(), last_alloc.get(),
            D, DV, NK, NK, n_kv_head, p_block, 1,
            k->nb[1], k->nb[2], k->nb[3], v->nb[1], v->nb[2], v->nb[3]);
        reex_sage_launch_decode(ctx, q, dst, mask_ptr, mask_nb0,
            k8_alloc.get(), ksc_alloc.get(), mean_alloc.get(), count_alloc.get(), v8_alloc.get(), vsc_alloc.get(), last_alloc.get(),
            logits_alloc.get(), p8_alloc.get(), ps_alloc.get(),
            D, DV, NK, NK, gqa, n_kv_head, n_head, n_batch, p_block, scale);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    reex_sage_slot_ensure(slot, ctx.stream(), cap_nk, D, DV, n_kv_head, n_head, n_batch, p_block);
    reex_sage_reg_bind(slot, REEX_SAGE_SLOT_DECODE, k->data, sage_layer, node_epoch);
    slot.v_ptr = v->data;
    if (force_rebuild) {
        CUDA_CHECK(cudaMemsetAsync(slot.k_count, 0, size_t(n_kv_head) * n_batch * sizeof(int), ctx.stream()));
    }

    static int logged_cap = -1;
    if (reex_sage_trace_enabled() && logged_cap != slot.cap_nk) {
        logged_cap = slot.cap_nk;
        fprintf(stderr, "reex_sage_fused_decode: incremental A8W8 INT32 dp4a-packed D=%d NK=%d cap=%d p_block=%d heads=%d epoch=%llu\n",
                D, NK, slot.cap_nk, p_block, n_head, (unsigned long long) slot.epoch);
    }

    reex_sage_decode_update_q8<<<dim3((unsigned) n_kv_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
        (const char *) k->data, (const char *) v->data, mask_ptr, mask_nb0,
        slot.k8, slot.k_scale, slot.k_mean, slot.k_count,
        slot.v8, slot.v_scale, slot.d_last,
        D, DV, NK, slot.cap_nk, n_kv_head, p_block, force_rebuild,
        k->nb[1], k->nb[2], k->nb[3], v->nb[1], v->nb[2], v->nb[3]);
    reex_sage_launch_decode(ctx, q, dst, mask_ptr, mask_nb0,
        slot.k8, slot.k_scale, slot.k_mean, slot.k_count, slot.v8, slot.v_scale, slot.d_last,
        slot.logits, slot.p8, slot.p_scale,
        D, DV, NK, slot.cap_nk, gqa, n_kv_head, n_head, n_batch, p_block, scale);
    CUDA_CHECK(cudaGetLastError());
}
