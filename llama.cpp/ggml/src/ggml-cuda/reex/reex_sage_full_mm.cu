#include "reex_sage_full_mm.cuh"
#include "reex_sage_quant.cuh"
#include "reex_sage_registry.cuh"

#include <mma.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int REEX_SAGE_MAX_D = 256;
// Compute group along K. Not a context cap: prefill walks the KV length in
// these groups, and the KV length itself follows the model context.
constexpr int REEX_SAGE_K_GROUP = 4096;
constexpr int REEX_SAGE_TC_TILE = 16;
constexpr int REEX_SAGE_TC_BM = 64;
constexpr int REEX_SAGE_TC_BN = 64;
constexpr int REEX_SAGE_TC_THREADS = 128;

static __device__ __forceinline__ float reex_sage_load_q8_ne0(
        const char * ptr, const size_t nb1, const int i0, const int i1) {
    const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(ptr + i1 * nb1) + (i0 / REEX_SAGE_QK);
    return float(blk->qs[i0 % REEX_SAGE_QK]) * __half2float(blk->d);
}

static __device__ __forceinline__ float reex_sage_load_xy(
        const char * ptr, const ggml_type type,
        const size_t nb0, const size_t nb1, const int i0, const int i1) {
    if (type == GGML_TYPE_Q8_0) {
        return reex_sage_load_q8_ne0(ptr, nb1, i0, i1);
    }
    if (type == GGML_TYPE_F16) {
        return __half2float(*reinterpret_cast<const half *>(ptr + i0 * nb0 + i1 * nb1));
    }
    return *reinterpret_cast<const float *>(ptr + i0 * nb0 + i1 * nb1);
}

// v_fa_layout is the graph stamp: 1 means FA [head_dim, token], 0 means transposed.
static __device__ __forceinline__ float reex_sage_load_v(
        const char * ptr, const ggml_type type,
        const size_t nb0, const size_t nb1,
        const int t, const int c, const int v_fa_layout) {
    return v_fa_layout
        ? reex_sage_load_xy(ptr, type, nb0, nb1, c, t)
        : reex_sage_load_xy(ptr, type, nb0, nb1, t, c);
}

// Hash of the packed prefix. A reused KV pointer is not the same sequence:
// one channel is not enough, so every token contributes four channels.
__global__ void reex_sage_prefix_hash_kernel(
        const char * data, unsigned long long * out,
        const ggml_type type, const int channel_ne0,
        const int dim, const int n_tok,
        const size_t nb0, const size_t nb1, const size_t nb2, const size_t nb3) {
    const int kv_head = (int) blockIdx.x;
    const int batch = (int) blockIdx.y;
    const char * ptr = data + batch * nb3 + kv_head * nb2;
    const int cs[4] = {
        0,
        dim > 1 ? dim / 2 : 0,
        dim > 1 ? dim - 1 : 0,
        dim > 32 ? 32 : 0,
    };
    unsigned long long h = 1469598103934665603ull;
    for (int t = (int) threadIdx.x; t < n_tok; t += (int) blockDim.x) {
        for (int k = 0; k < 4; ++k) {
            const int c = cs[k];
            const float v = channel_ne0
                ? reex_sage_load_xy(ptr, type, nb0, nb1, c, t)
                : reex_sage_load_xy(ptr, type, nb0, nb1, t, c);
            h ^= (unsigned long long) __float_as_uint(v) + (unsigned long long) (t * 131 + c + 1);
            h *= 1099511628211ull;
        }
    }
    __shared__ unsigned long long buf[128];
    buf[threadIdx.x] = h;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if ((int) threadIdx.x < stride) {
            buf[threadIdx.x] ^= buf[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicXor(out, buf[0] ^ (0x9e3779b97f4a7c15ull * (unsigned long long) (kv_head + 1 + batch * 17)));
    }
}

// QK: src0=K [D, NK, kv_head, batch], src1=Q [D, NQ, head, batch], dst [NK, NQ, head, batch]
// Q is scaled before quant (sage_quant q_scale_input). Official softmax then uses scale=1.
__global__ void reex_sage_full_qk_kernel(
        const char * k_data, const char * q_data, float * dst_data,
        const char * mask_data, const ggml_type mask_type, const size_t mask_nb0, const size_t mask_nb1, const int n_q_mask,
        const ggml_type k_type,         const float q_scale_input,
        const int D, const int NK, const int t_lo, const int t_hi, const int NQ, const int GQA,
        const size_t k_nb0, const size_t k_nb1, const size_t k_nb2, const size_t k_nb3,
        const size_t q_nb0, const size_t q_nb1, const size_t q_nb2, const size_t q_nb3,
        const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2, const size_t dst_nb3) {
    const int tid = int(threadIdx.x);
    const int q_idx = int(blockIdx.x);
    const int head = int(blockIdx.y);
    const int batch = int(blockIdx.z);
    if (q_idx >= NQ) {
        return;
    }

    __shared__ float q[REEX_SAGE_MAX_D];
    __shared__ int8_t q8[REEX_SAGE_MAX_D];
    __shared__ float k_mean[REEX_SAGE_MAX_D];
    __shared__ float red[256];
    __shared__ float q_scale;

    const int kv_head = head / GQA;
    const char * q_ptr = q_data + batch * q_nb3 + head * q_nb2 + q_idx * q_nb1;
    const char * k_ptr = k_data + batch * k_nb3 + kv_head * k_nb2;

    for (int d = tid; d < D; d += blockDim.x) {
        q[d] = *reinterpret_cast<const float *>(q_ptr + d * q_nb0) * q_scale_input;
    }
    __syncthreads();

    {
        const float amax = reex_sage_block_amax(q, D, tid, red);
        if (tid == 0) {
            q_scale = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
        }
        __syncthreads();
    }
    for (int d = tid; d < D; d += blockDim.x) {
        q8[d] = reex_sage_quant_s8(q[d], q_scale);
    }
    __syncthreads();

    for (int d = tid; d < D; d += blockDim.x) {
        float sum = 0.0f;
        int n = 0;
        for (int t = 0; t < NK; ++t) {
            if (!reex_sage_kv_stat_kept(mask_data, mask_type, mask_nb0, mask_nb1, n_q_mask, t)) {
                continue;
            }
            sum += reex_sage_load_xy(k_ptr, k_type, k_nb0, k_nb1, d, t);
            n += 1;
        }
        k_mean[d] = n > 0 ? sum / float(n) : 0.0f;
    }
    __syncthreads();

    const int hi = t_hi < NK ? t_hi : NK;
    for (int t = t_lo + tid; t < hi; t += blockDim.x) {
        float k_work[REEX_SAGE_MAX_D];
        float amax = 0.0f;
        for (int d = 0; d < D; ++d) {
            k_work[d] = reex_sage_load_xy(k_ptr, k_type, k_nb0, k_nb1, d, t) - k_mean[d];
            amax = fmaxf(amax, fabsf(k_work[d]));
        }
        const float k_scale = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
        int8_t k8[REEX_SAGE_MAX_D];
        for (int d = 0; d < D; ++d) {
            k8[d] = reex_sage_quant_s8(k_work[d], k_scale);
        }
        const int32_t acc = reex_sage_dot_i8(q8, k8, D);
        char * out = reinterpret_cast<char *>(dst_data) + batch * dst_nb3 + head * dst_nb2 + q_idx * dst_nb1 + t * dst_nb0;
        *reinterpret_cast<float *>(out) = float(acc) * q_scale * k_scale;
    }
}

// PV: src0=V is either [NK, DV, ...] or FA-layout [DV, NK, ...]
__global__ void reex_sage_full_pv_kernel(
        const char * v_data, const char * p_data, float * dst_data,
        const char * mask_data, const ggml_type mask_type, const size_t mask_nb0, const size_t mask_nb1, const int n_q_mask,
        const ggml_type v_type, const int v_fa_layout,
        const int DV, const int NK, const int t_lo, const int t_hi, const int accum,
        const int NQ, const int GQA, const int p_block,
        const size_t v_nb0, const size_t v_nb1, const size_t v_nb2, const size_t v_nb3,
        const size_t p_nb0, const size_t p_nb1, const size_t p_nb2, const size_t p_nb3,
        const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2, const size_t dst_nb3) {
    const int tid = int(threadIdx.x);
    const int q_idx = int(blockIdx.x);
    const int head = int(blockIdx.y);
    const int batch = int(blockIdx.z);
    if (q_idx >= NQ) {
        return;
    }

    const int kv_head = head / GQA;
    const char * p_ptr = p_data + batch * p_nb3 + head * p_nb2 + q_idx * p_nb1;
    const char * v_ptr = v_data + batch * v_nb3 + kv_head * v_nb2;

    const int hi = t_hi < NK ? t_hi : NK;
    for (int c = tid; c < DV; c += blockDim.x) {
        char * out = reinterpret_cast<char *>(dst_data) + batch * dst_nb3 + head * dst_nb2 + q_idx * dst_nb1 + c * dst_nb0;
        float outv = accum ? *reinterpret_cast<float *>(out) : 0.0f;
        for (int t0 = t_lo; t0 < hi; t0 += p_block) {
            const int t1 = t0 + p_block < hi ? t0 + p_block : hi;
            float pmax = 0.0f;
            float vamax = 0.0f;
            for (int t = t0; t < t1; ++t) {
                pmax = fmaxf(pmax, *reinterpret_cast<const float *>(p_ptr + t * p_nb0));
                if (reex_sage_kv_stat_kept(mask_data, mask_type, mask_nb0, mask_nb1, n_q_mask, t)) {
                    vamax = fmaxf(vamax, fabsf(reex_sage_load_v(v_ptr, v_type, v_nb0, v_nb1, t, c, v_fa_layout)));
                }
            }
            const float ps = fmaxf(pmax / 127.0f, REEX_SAGE_F32_TINY);
            const float vs = fmaxf(vamax / 127.0f, REEX_SAGE_F32_TINY);
            int32_t acc = 0;
            for (int t = t0; t < t1; ++t) {
                const float v = reex_sage_load_v(v_ptr, v_type, v_nb0, v_nb1, t, c, v_fa_layout);
                acc += int32_t(reex_sage_quant_u7(*reinterpret_cast<const float *>(p_ptr + t * p_nb0), ps)) *
                       int32_t(reex_sage_quant_s8(v, vs));
            }
            outv += float(acc) * ps * vs;
        }
        *reinterpret_cast<float *>(out) = outv;
    }
}

__global__ void reex_sage_k_mean_kernel(
        const char * k_data, float * mean_out, int * count_out,
        const char * mask_data, const ggml_type mask_type, const size_t mask_nb0, const size_t mask_nb1, const int n_q_mask,
        const ggml_type k_type,
        const int D, const int NK, const int old_nk, const int n_kv_head,
        const size_t k_nb0, const size_t k_nb1, const size_t k_nb2, const size_t k_nb3) {
    const int tid = int(threadIdx.x);
    const int kv_head = int(blockIdx.x);
    const int batch = int(blockIdx.y);
    const char * k_ptr = k_data + batch * k_nb3 + kv_head * k_nb2;
    const int head_i = batch * n_kv_head + kv_head;
    float * mean = mean_out + size_t(head_i) * D;
    const int t0 = old_nk > 0 ? old_nk : 0;
    const int n_old = (old_nk > 0 && count_out != nullptr) ? count_out[head_i] : 0;
    int n_new = 0;
    for (int t = t0; t < NK; ++t) {
        if (reex_sage_kv_stat_kept(mask_data, mask_type, mask_nb0, mask_nb1, n_q_mask, t)) {
            n_new += 1;
        }
    }
    const int n_all = n_old + n_new;
    for (int d = tid; d < D; d += int(blockDim.x)) {
        float sum = (n_old > 0) ? mean[d] * float(n_old) : 0.0f;
        for (int t = t0; t < NK; ++t) {
            if (!reex_sage_kv_stat_kept(mask_data, mask_type, mask_nb0, mask_nb1, n_q_mask, t)) {
                continue;
            }
            sum += reex_sage_load_xy(k_ptr, k_type, k_nb0, k_nb1, d, t);
        }
        mean[d] = n_all > 0 ? sum / float(n_all) : 0.0f;
    }
    if (tid == 0 && count_out != nullptr) {
        count_out[head_i] = n_all;
    }
}

__global__ void reex_sage_v_scale_kernel(
        const char * v_data, float * scale_out,
        const char * mask_data, const ggml_type mask_type, const size_t mask_nb0, const size_t mask_nb1, const int n_q_mask,
        const ggml_type v_type, const int v_fa_layout,
        const int DV, const int NK, const int n_kv_head, const int n_blocks, const int blk0, const int p_block,
        const size_t v_nb0, const size_t v_nb1, const size_t v_nb2, const size_t v_nb3) {
    const int tid = int(threadIdx.x);
    const int blk = int(blockIdx.x) + blk0;
    const int kv_head = int(blockIdx.y);
    const int batch = int(blockIdx.z);
    if (blk >= n_blocks) {
        return;
    }
    const int t0 = blk * p_block;
    const int t1 = t0 + p_block < NK ? t0 + p_block : NK;
    const char * v_ptr = v_data + batch * v_nb3 + kv_head * v_nb2;
    float * scale = scale_out + (size_t(batch) * n_kv_head + kv_head) * n_blocks * DV + size_t(blk) * DV;
    for (int c = tid; c < DV; c += int(blockDim.x)) {
        float amax = 0.0f;
        for (int t = t0; t < t1; ++t) {
            if (!reex_sage_kv_stat_kept(mask_data, mask_type, mask_nb0, mask_nb1, n_q_mask, t)) {
                continue;
            }
            amax = fmaxf(amax, fabsf(reex_sage_load_v(v_ptr, v_type, v_nb0, v_nb1, t, c, v_fa_layout)));
        }
        scale[c] = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
    }
}

static __device__ __forceinline__ size_t reex_sage_head_row(
        const int batch, const int head, const int n_head, const int n_rows, const int row) {
    return (size_t(batch) * n_head + head) * n_rows + row;
}

__global__ void reex_sage_pack_q_kernel(
        const char * q_data, const float * k_mean, int8_t * q8, float * q_scale, float * q_dot_mean,
        const float q_scale_input,
        const int D, const int NQ, const int n_head, const int GQA, const int n_kv_head,
        const size_t q_nb0, const size_t q_nb1, const size_t q_nb2, const size_t q_nb3) {
    const int tid = int(threadIdx.x);
    const int q_idx = int(blockIdx.x);
    const int head = int(blockIdx.y);
    const int batch = int(blockIdx.z);
    __shared__ float q[REEX_SAGE_MAX_D];
    __shared__ float red[256];
    __shared__ float qs;
    const char * q_ptr = q_data + batch * q_nb3 + head * q_nb2 + q_idx * q_nb1;
    for (int d = tid; d < D; d += int(blockDim.x)) {
        q[d] = *reinterpret_cast<const float *>(q_ptr + d * q_nb0) * q_scale_input;
    }
    __syncthreads();
    const float amax = reex_sage_block_amax(q, D, tid, red);
    const int kv_head = head / GQA;
    const float * mean = k_mean + (size_t(batch) * n_kv_head + kv_head) * D;
    float partial = 0.0f;
    for (int d = tid; d < D; d += int(blockDim.x)) {
        partial += q[d] * mean[d];
    }
    const float qdot = reex_sage_block_reduce_sum(partial, tid, red);
    if (tid == 0) {
        qs = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
        q_scale[reex_sage_head_row(batch, head, n_head, NQ, q_idx)] = qs;
        q_dot_mean[reex_sage_head_row(batch, head, n_head, NQ, q_idx)] = qdot;
    }
    __syncthreads();
    int8_t * out = q8 + reex_sage_head_row(batch, head, n_head, NQ, q_idx) * D;
    for (int d = tid; d < D; d += int(blockDim.x)) {
        out[d] = reex_sage_quant_s8(q[d], qs);
    }
}

__global__ void reex_sage_pack_k_kernel(
        const char * k_data, int8_t * k8, float * k_scale,
        const ggml_type k_type,
        const int D, const int NK, const int cap_nk, const int t_off, const int n_kv_head,
        const size_t k_nb0, const size_t k_nb1, const size_t k_nb2, const size_t k_nb3) {
    const int tid = int(threadIdx.x);
    const int t = int(blockIdx.x) + t_off;
    const int kv_head = int(blockIdx.y);
    const int batch = int(blockIdx.z);
    if (t >= NK) {
        return;
    }
    __shared__ float kw[REEX_SAGE_MAX_D];
    __shared__ float red[256];
    __shared__ float ks;
    const char * k_ptr = k_data + batch * k_nb3 + kv_head * k_nb2;
    for (int d = tid; d < D; d += int(blockDim.x)) {
        kw[d] = reex_sage_load_xy(k_ptr, k_type, k_nb0, k_nb1, d, t);
    }
    __syncthreads();
    const float amax = reex_sage_block_amax(kw, D, tid, red);
    if (tid == 0) {
        ks = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
        k_scale[reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t)] = ks;
    }
    __syncthreads();
    int8_t * out = k8 + reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t) * D;
    for (int d = tid; d < D; d += int(blockDim.x)) {
        out[d] = reex_sage_quant_s8(kw[d], ks);
    }
}

__global__ void reex_sage_pack_v_kernel(
        const char * v_data, const float * v_scale, int8_t * v8,
        const ggml_type v_type, const int v_fa_layout,
        const int DV, const int NK, const int cap_nk, const int n_blocks, const int t_off,
        const int n_kv_head, const int p_block,
        const size_t v_nb0, const size_t v_nb1, const size_t v_nb2, const size_t v_nb3) {
    const int tid = int(threadIdx.x);
    const int t = int(blockIdx.x) + t_off;
    const int kv_head = int(blockIdx.y);
    const int batch = int(blockIdx.z);
    if (t >= NK) {
        return;
    }
    const int blk = t / p_block;
    const char * v_ptr = v_data + batch * v_nb3 + kv_head * v_nb2;
    const float * vs = v_scale + (size_t(batch) * n_kv_head + kv_head) * n_blocks * DV + size_t(blk) * DV;
    int8_t * out = v8 + reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t) * DV;
    for (int c = tid; c < DV; c += int(blockDim.x)) {
        out[c] = reex_sage_quant_s8(reex_sage_load_v(v_ptr, v_type, v_nb0, v_nb1, t, c, v_fa_layout), vs[c]);
    }
}

__global__ void reex_sage_pack_p_kernel(
        const char * p_data, int8_t * p8, float * p_scale,
        const int NK, const int NQ, const int n_head, const int n_blocks, const int p_block,
        const size_t p_nb0, const size_t p_nb1, const size_t p_nb2, const size_t p_nb3) {
    const int tid = int(threadIdx.x);
    const int q_idx = int(blockIdx.x);
    const int head = int(blockIdx.y);
    const int batch = int(blockIdx.z);
    __shared__ float red[256];
    __shared__ float ps;
    const char * p_ptr = p_data + batch * p_nb3 + head * p_nb2 + q_idx * p_nb1;
    int8_t * out = p8 + reex_sage_head_row(batch, head, n_head, NQ, q_idx) * NK;
    const size_t scale_base = reex_sage_head_row(batch, head, n_head, NQ, q_idx) * n_blocks;
    for (int b = 0; b < n_blocks; ++b) {
        const int t0 = b * p_block;
        const int t1 = t0 + p_block < NK ? t0 + p_block : NK;
        float pmax = 0.0f;
        for (int t = t0 + tid; t < t1; t += int(blockDim.x)) {
            pmax = fmaxf(pmax, *reinterpret_cast<const float *>(p_ptr + t * p_nb0));
        }
        pmax = reex_sage_block_reduce_max(pmax, tid, red);
        if (tid == 0) {
            ps = fmaxf(pmax / 127.0f, REEX_SAGE_F32_TINY);
            p_scale[scale_base + b] = ps;
        }
        __syncthreads();
        for (int t = t0 + tid; t < t1; t += int(blockDim.x)) {
            out[t] = reex_sage_quant_u7(*reinterpret_cast<const float *>(p_ptr + t * p_nb0), ps);
        }
        __syncthreads();
    }
}

__global__ void reex_sage_full_qk_tc_kernel(
        const int8_t * q8, const int8_t * k8,
        const float * q_scale, const float * k_scale, const float * q_dot_mean,
        float * dst_data,
        const int D, const int NK, const int NQ, const int GQA, const int n_head, const int n_kv_head,
        const int cap_nk, const int k_tile0,
        const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2, const size_t dst_nb3) {
    const int tid = int(threadIdx.x);
    const int q0 = int(blockIdx.x) * REEX_SAGE_TC_TILE;
    const int t0 = (k_tile0 + int(blockIdx.y)) * REEX_SAGE_TC_TILE;
    const int head = int(blockIdx.z) % n_head;
    const int batch = int(blockIdx.z) / n_head;
    if (q0 >= NQ || t0 >= NK) {
        return;
    }

    __shared__ __align__(16) int8_t qs8[REEX_SAGE_TC_TILE][REEX_SAGE_MAX_D];
    __shared__ __align__(16) int8_t ks8[REEX_SAGE_TC_TILE][REEX_SAGE_MAX_D];
    __shared__ float qsc[REEX_SAGE_TC_TILE];
    __shared__ float ksc[REEX_SAGE_TC_TILE];
    __shared__ __align__(16) int32_t acc[REEX_SAGE_TC_TILE][REEX_SAGE_TC_TILE];

    const int kv_head = head / GQA;
    for (int qi = 0; qi < REEX_SAGE_TC_TILE; ++qi) {
        const int q_idx = q0 + qi;
        if (q_idx >= NQ) {
            for (int d = tid; d < D; d += 32) {
                qs8[qi][d] = 0;
            }
            if (tid == 0) {
                qsc[qi] = REEX_SAGE_F32_TINY;
            }
            continue;
        }
        const int8_t * src = q8 + reex_sage_head_row(batch, head, n_head, NQ, q_idx) * D;
        for (int d = tid; d < D; d += 32) {
            qs8[qi][d] = src[d];
        }
        if (tid == 0) {
            qsc[qi] = q_scale[reex_sage_head_row(batch, head, n_head, NQ, q_idx)];
        }
    }
    for (int ki = 0; ki < REEX_SAGE_TC_TILE; ++ki) {
        const int t = t0 + ki;
        if (t >= NK) {
            for (int d = tid; d < D; d += 32) {
                ks8[ki][d] = 0;
            }
            if (tid == 0) {
                ksc[ki] = REEX_SAGE_F32_TINY;
            }
            continue;
        }
        const int8_t * src = k8 + reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t) * D;
        for (int d = tid; d < D; d += 32) {
            ks8[ki][d] = src[d];
        }
        if (tid == 0) {
            ksc[ki] = k_scale[reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t)];
        }
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    {
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, int8_t, nvcuda::wmma::row_major> a_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, int8_t, nvcuda::wmma::col_major> b_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, int32_t> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0);
        for (int d = 0; d < D; d += REEX_SAGE_TC_TILE) {
            nvcuda::wmma::load_matrix_sync(a_frag, &qs8[0][d], REEX_SAGE_MAX_D);
            nvcuda::wmma::load_matrix_sync(b_frag, &ks8[0][d], REEX_SAGE_MAX_D);
            nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        nvcuda::wmma::store_matrix_sync(&acc[0][0], c_frag, REEX_SAGE_TC_TILE, nvcuda::wmma::mem_row_major);
    }
#else
    for (int i = tid; i < REEX_SAGE_TC_TILE * REEX_SAGE_TC_TILE; i += 32) {
        const int qi = i / REEX_SAGE_TC_TILE;
        const int ki = i % REEX_SAGE_TC_TILE;
        acc[qi][ki] = reex_sage_dot_i8(qs8[qi], ks8[ki], D);
    }
#endif
    __syncthreads();

    for (int i = tid; i < REEX_SAGE_TC_TILE * REEX_SAGE_TC_TILE; i += 32) {
        const int qi = i / REEX_SAGE_TC_TILE;
        const int ki = i % REEX_SAGE_TC_TILE;
        const int q_idx = q0 + qi;
        const int t = t0 + ki;
        if (q_idx < NQ && t < NK) {
            char * out = reinterpret_cast<char *>(dst_data) + batch * dst_nb3 + head * dst_nb2 + q_idx * dst_nb1 + t * dst_nb0;
            *reinterpret_cast<float *>(out) = float(acc[qi][ki]) * qsc[qi] * ksc[ki]
                - q_dot_mean[reex_sage_head_row(batch, head, n_head, NQ, q_idx)];
        }
    }
}

__global__ void reex_sage_full_pv_tc_kernel(
        const int8_t * p8_all, const int8_t * v8_all,
        const float * p_scale_all, const float * v_scale_all,
        float * dst_data,
        const int DV, const int NK, const int NQ, const int GQA, const int n_head, const int n_kv_head,
        const int n_p_blocks, const int n_v_blocks, const int cap_nk, const int p_block,
        const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2, const size_t dst_nb3) {
    const int tid = int(threadIdx.x);
    const int q0 = int(blockIdx.x) * REEX_SAGE_TC_TILE;
    const int c0 = int(blockIdx.y) * REEX_SAGE_TC_TILE;
    const int head = int(blockIdx.z) % n_head;
    const int batch = int(blockIdx.z) / n_head;
    if (q0 >= NQ || c0 >= DV) {
        return;
    }

    __shared__ __align__(16) int8_t p8[REEX_SAGE_TC_TILE][REEX_SAGE_TC_TILE];
    __shared__ __align__(16) int8_t v8[REEX_SAGE_TC_TILE][REEX_SAGE_TC_TILE];
    __shared__ float p_scale[REEX_SAGE_TC_TILE];
    __shared__ float v_scale[REEX_SAGE_TC_TILE];
    __shared__ float fout[REEX_SAGE_TC_TILE][REEX_SAGE_TC_TILE];
    __shared__ __align__(16) int32_t acc[REEX_SAGE_TC_TILE][REEX_SAGE_TC_TILE];

    const int kv_head = head / GQA;
    const float * vs_head = v_scale_all + (size_t(batch) * n_kv_head + kv_head) * n_v_blocks * DV;

    for (int i = tid; i < REEX_SAGE_TC_TILE * REEX_SAGE_TC_TILE; i += 32) {
        fout[i / REEX_SAGE_TC_TILE][i % REEX_SAGE_TC_TILE] = 0.0f;
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, int32_t> c_frag;
    for (int t0 = 0; t0 < NK; t0 += REEX_SAGE_TC_TILE) {
        const int blk = t0 / p_block;
        for (int qi = 0; qi < REEX_SAGE_TC_TILE; ++qi) {
            const int q_idx = q0 + qi;
            const int8_t * prow = (q_idx < NQ)
                ? p8_all + reex_sage_head_row(batch, head, n_head, NQ, q_idx) * NK
                : nullptr;
            if (tid == 0) {
                p_scale[qi] = (q_idx < NQ && blk < n_p_blocks)
                    ? p_scale_all[reex_sage_head_row(batch, head, n_head, NQ, q_idx) * n_p_blocks + blk]
                    : REEX_SAGE_F32_TINY;
            }
            for (int ki = tid; ki < REEX_SAGE_TC_TILE; ki += 32) {
                const int t = t0 + ki;
                p8[qi][ki] = (prow != nullptr && t < NK) ? prow[t] : int8_t(0);
            }
        }
        for (int ci = tid; ci < REEX_SAGE_TC_TILE; ci += 32) {
            const int c = c0 + ci;
            v_scale[ci] = (c < DV && blk < n_v_blocks) ? vs_head[size_t(blk) * DV + c] : REEX_SAGE_F32_TINY;
        }
        for (int ki = 0; ki < REEX_SAGE_TC_TILE; ++ki) {
            const int t = t0 + ki;
            const int8_t * vrow = (t < NK)
                ? v8_all + reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t) * DV
                : nullptr;
            for (int ci = tid; ci < REEX_SAGE_TC_TILE; ci += 32) {
                const int c = c0 + ci;
                v8[ki][ci] = (vrow != nullptr && c < DV) ? vrow[c] : int8_t(0);
            }
        }
        __syncthreads();
        nvcuda::wmma::fill_fragment(c_frag, 0);
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, int8_t, nvcuda::wmma::row_major> a_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, int8_t, nvcuda::wmma::row_major> b_frag;
        nvcuda::wmma::load_matrix_sync(a_frag, &p8[0][0], REEX_SAGE_TC_TILE);
        nvcuda::wmma::load_matrix_sync(b_frag, &v8[0][0], REEX_SAGE_TC_TILE);
        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        nvcuda::wmma::store_matrix_sync(&acc[0][0], c_frag, REEX_SAGE_TC_TILE, nvcuda::wmma::mem_row_major);
        __syncthreads();
        for (int i = tid; i < REEX_SAGE_TC_TILE * REEX_SAGE_TC_TILE; i += 32) {
            const int qi = i / REEX_SAGE_TC_TILE;
            const int ci = i % REEX_SAGE_TC_TILE;
            fout[qi][ci] += float(acc[qi][ci]) * p_scale[qi] * v_scale[ci];
        }
        __syncthreads();
    }
#else
    for (int t0 = 0; t0 < NK; t0 += REEX_SAGE_TC_TILE) {
        const int blk = t0 / p_block;
        for (int qi = 0; qi < REEX_SAGE_TC_TILE; ++qi) {
            const int q_idx = q0 + qi;
            const int8_t * prow = (q_idx < NQ)
                ? p8_all + reex_sage_head_row(batch, head, n_head, NQ, q_idx) * NK
                : nullptr;
            if (tid == 0) {
                p_scale[qi] = (q_idx < NQ && blk < n_p_blocks)
                    ? p_scale_all[reex_sage_head_row(batch, head, n_head, NQ, q_idx) * n_p_blocks + blk]
                    : REEX_SAGE_F32_TINY;
            }
            for (int ki = tid; ki < REEX_SAGE_TC_TILE; ki += 32) {
                const int t = t0 + ki;
                p8[qi][ki] = (prow != nullptr && t < NK) ? prow[t] : int8_t(0);
            }
        }
        for (int ci = tid; ci < REEX_SAGE_TC_TILE; ci += 32) {
            const int c = c0 + ci;
            v_scale[ci] = (c < DV && blk < n_v_blocks) ? vs_head[size_t(blk) * DV + c] : REEX_SAGE_F32_TINY;
        }
        for (int ki = 0; ki < REEX_SAGE_TC_TILE; ++ki) {
            const int t = t0 + ki;
            const int8_t * vrow = (t < NK)
                ? v8_all + reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t) * DV
                : nullptr;
            for (int ci = tid; ci < REEX_SAGE_TC_TILE; ci += 32) {
                const int c = c0 + ci;
                v8[ki][ci] = (vrow != nullptr && c < DV) ? vrow[c] : int8_t(0);
            }
        }
        __syncthreads();
        for (int i = tid; i < REEX_SAGE_TC_TILE * REEX_SAGE_TC_TILE; i += 32) {
            const int qi = i / REEX_SAGE_TC_TILE;
            const int ci = i % REEX_SAGE_TC_TILE;
            int32_t s = 0;
            for (int k = 0; k < REEX_SAGE_TC_TILE; ++k) {
                s += int32_t(p8[qi][k]) * int32_t(v8[k][ci]);
            }
            fout[qi][ci] += float(s) * p_scale[qi] * v_scale[ci];
        }
        __syncthreads();
    }
#endif
    __syncthreads();

    for (int i = tid; i < REEX_SAGE_TC_TILE * REEX_SAGE_TC_TILE; i += 32) {
        const int qi = i / REEX_SAGE_TC_TILE;
        const int ci = i % REEX_SAGE_TC_TILE;
        const int q_idx = q0 + qi;
        const int c = c0 + ci;
        if (q_idx < NQ && c < DV) {
            char * out = reinterpret_cast<char *>(dst_data) + batch * dst_nb3 + head * dst_nb2 + q_idx * dst_nb1 + c * dst_nb0;
            *reinterpret_cast<float *>(out) = fout[qi][ci];
        }
    }
}

__global__ void reex_sage_full_qk_tc64_kernel(
        const int8_t * q8, const int8_t * k8,
        const float * q_scale, const float * k_scale, const float * q_dot_mean,
        float * dst_data,
        const int D, const int NK, const int NQ, const int GQA, const int n_head, const int n_kv_head,
        const int cap_nk, const int k_tile0,
        const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2, const size_t dst_nb3) {
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int q0 = int(blockIdx.x) * REEX_SAGE_TC_BM;
    const int t0 = (k_tile0 + int(blockIdx.y)) * REEX_SAGE_TC_BN;
    const int head = int(blockIdx.z) % n_head;
    const int batch = int(blockIdx.z) / n_head;
    if (q0 >= NQ || t0 >= NK) {
        return;
    }

    __shared__ __align__(16) int8_t qs8[REEX_SAGE_TC_BM][REEX_SAGE_TC_BN];
    __shared__ __align__(16) int8_t ks8[REEX_SAGE_TC_BN][REEX_SAGE_TC_BN];
    __shared__ float qsc[REEX_SAGE_TC_BM];
    __shared__ float ksc[REEX_SAGE_TC_BN];
    __shared__ __align__(16) int32_t acc[REEX_SAGE_TC_BM][REEX_SAGE_TC_BN];

    const int kv_head = head / GQA;
    for (int qi = tid; qi < REEX_SAGE_TC_BM; qi += REEX_SAGE_TC_THREADS) {
        const int q_idx = q0 + qi;
        qsc[qi] = (q_idx < NQ)
            ? q_scale[reex_sage_head_row(batch, head, n_head, NQ, q_idx)]
            : REEX_SAGE_F32_TINY;
    }
    for (int ki = tid; ki < REEX_SAGE_TC_BN; ki += REEX_SAGE_TC_THREADS) {
        const int t = t0 + ki;
        ksc[ki] = (t < NK)
            ? k_scale[reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t)]
            : REEX_SAGE_F32_TINY;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    {
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, int8_t, nvcuda::wmma::row_major> a_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, int8_t, nvcuda::wmma::col_major> b_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, int32_t> c_frag[4];
        const int qi0 = warp * REEX_SAGE_TC_TILE;
        for (int t = 0; t < 4; ++t) {
            nvcuda::wmma::fill_fragment(c_frag[t], 0);
        }
        for (int d0 = 0; d0 < D; d0 += REEX_SAGE_TC_BN) {
            for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
                const int qi = i / REEX_SAGE_TC_BN;
                const int d = i % REEX_SAGE_TC_BN;
                const int q_idx = q0 + qi;
                qs8[qi][d] = (q_idx < NQ && d0 + d < D)
                    ? q8[reex_sage_head_row(batch, head, n_head, NQ, q_idx) * D + d0 + d]
                    : int8_t(0);
            }
            for (int i = tid; i < REEX_SAGE_TC_BN * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
                const int ki = i / REEX_SAGE_TC_BN;
                const int d = i % REEX_SAGE_TC_BN;
                const int t = t0 + ki;
                ks8[ki][d] = (t < NK && d0 + d < D)
                    ? k8[reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t) * D + d0 + d]
                    : int8_t(0);
            }
            __syncthreads();
            for (int t = 0; t < 4; ++t) {
                const int kj = t * REEX_SAGE_TC_TILE;
                for (int d = 0; d < REEX_SAGE_TC_BN; d += REEX_SAGE_TC_TILE) {
                    nvcuda::wmma::load_matrix_sync(a_frag, &qs8[qi0][d], REEX_SAGE_TC_BN);
                    nvcuda::wmma::load_matrix_sync(b_frag, &ks8[kj][d], REEX_SAGE_TC_BN);
                    nvcuda::wmma::mma_sync(c_frag[t], a_frag, b_frag, c_frag[t]);
                }
            }
            __syncthreads();
        }
        for (int t = 0; t < 4; ++t) {
            nvcuda::wmma::store_matrix_sync(
                &acc[qi0][t * REEX_SAGE_TC_TILE], c_frag[t], REEX_SAGE_TC_BN, nvcuda::wmma::mem_row_major);
        }
    }
#else
    for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
        const int qi = i / REEX_SAGE_TC_BN;
        const int ki = i % REEX_SAGE_TC_BN;
        const int q_idx = q0 + qi;
        const int t = t0 + ki;
        int32_t s = 0;
        if (q_idx < NQ && t < NK) {
            const int8_t * qrow = q8 + reex_sage_head_row(batch, head, n_head, NQ, q_idx) * D;
            const int8_t * krow = k8 + reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t) * D;
            s = reex_sage_dot_i8(qrow, krow, D);
        }
        acc[qi][ki] = s;
    }
#endif
    __syncthreads();

    for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
        const int qi = i / REEX_SAGE_TC_BN;
        const int ki = i % REEX_SAGE_TC_BN;
        const int q_idx = q0 + qi;
        const int t = t0 + ki;
        if (q_idx < NQ && t < NK) {
            char * out = reinterpret_cast<char *>(dst_data) + batch * dst_nb3 + head * dst_nb2 + q_idx * dst_nb1 + t * dst_nb0;
            *reinterpret_cast<float *>(out) = float(acc[qi][ki]) * qsc[qi] * ksc[ki]
                - q_dot_mean[reex_sage_head_row(batch, head, n_head, NQ, q_idx)];
        }
    }
}

__global__ void reex_sage_full_pv_tc64_kernel(
        const char * p_data, const int8_t * v8_all,
        const float * v_scale_all,
        float * dst_data,
        float * part_o,
        const int DV, const int NK, const int NQ, const int GQA, const int n_head, const int n_kv_head,
        const int n_batch, const int n_v_blocks, const int cap_nk, const int p_block,
        const int n_ksplit, const int k_chunk,
        const size_t p_nb0, const size_t p_nb1, const size_t p_nb2, const size_t p_nb3,
        const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2, const size_t dst_nb3) {
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int q0 = int(blockIdx.x) * REEX_SAGE_TC_BM;
    const int c0 = int(blockIdx.y) * REEX_SAGE_TC_BN;
    const int n_hb_real = n_head * n_batch;
    const int ks_i = int(blockIdx.z) / n_hb_real;
    const int hb = int(blockIdx.z) - ks_i * n_hb_real;
    const int head = hb % n_head;
    const int batch = hb / n_head;
    const int t_lo = ks_i * k_chunk;
    const int t_hi = t_lo + k_chunk < NK ? t_lo + k_chunk : NK;
    if (q0 >= NQ || c0 >= DV || t_lo >= NK) {
        return;
    }

    __shared__ float p_tile[REEX_SAGE_TC_BM][REEX_SAGE_TC_TILE];
    __shared__ __align__(16) int8_t p8[REEX_SAGE_TC_BM][REEX_SAGE_TC_TILE];
    __shared__ __align__(16) int8_t v8[REEX_SAGE_TC_TILE][REEX_SAGE_TC_BN];
    __shared__ float p_scale[REEX_SAGE_TC_BM];
    __shared__ float v_scale[REEX_SAGE_TC_BN];
    __shared__ float fout[REEX_SAGE_TC_BM][REEX_SAGE_TC_BN];
    __shared__ __align__(16) int32_t acc[REEX_SAGE_TC_BM][REEX_SAGE_TC_BN];

    const int kv_head = head / GQA;
    const float * vs_head = v_scale_all + (size_t(batch) * n_kv_head + kv_head) * n_v_blocks * DV;
    for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
        fout[i / REEX_SAGE_TC_BN][i % REEX_SAGE_TC_BN] = 0.0f;
    }
    __syncthreads();

    for (int t_base = t_lo; t_base < t_hi; t_base += p_block) {
        const int t_lim = t_base + p_block < t_hi ? t_base + p_block : t_hi;
        const int blk = t_base / p_block;
        if (p_block > REEX_SAGE_TC_TILE) {
            for (int qi = tid; qi < REEX_SAGE_TC_BM; qi += REEX_SAGE_TC_THREADS) {
                const int q_idx = q0 + qi;
                float amax = 0.0f;
                if (q_idx < NQ) {
                    const char * prow = p_data + batch * p_nb3 + head * p_nb2 + q_idx * p_nb1;
                    for (int t = t_base; t < t_lim; ++t) {
                        amax = fmaxf(amax, *reinterpret_cast<const float *>(prow + t * p_nb0));
                    }
                }
                p_scale[qi] = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
            }
            __syncthreads();
        }
        for (int t0 = t_base; t0 < t_lim; t0 += REEX_SAGE_TC_TILE) {
        for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_TILE; i += REEX_SAGE_TC_THREADS) {
            const int qi = i / REEX_SAGE_TC_TILE;
            const int ki = i % REEX_SAGE_TC_TILE;
            const int q_idx = q0 + qi;
            const int t = t0 + ki;
            float pv = 0.0f;
            if (q_idx < NQ && t < NK) {
                pv = *reinterpret_cast<const float *>(
                    p_data + batch * p_nb3 + head * p_nb2 + q_idx * p_nb1 + t * p_nb0);
            }
            p_tile[qi][ki] = pv;
        }
        __syncthreads();
        if (p_block <= REEX_SAGE_TC_TILE) {
            for (int qi = tid; qi < REEX_SAGE_TC_BM; qi += REEX_SAGE_TC_THREADS) {
                float amax = 0.0f;
                for (int ki = 0; ki < REEX_SAGE_TC_TILE; ++ki) {
                    amax = fmaxf(amax, p_tile[qi][ki]);
                }
                p_scale[qi] = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
            }
            __syncthreads();
        }
        for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_TILE; i += REEX_SAGE_TC_THREADS) {
            const int qi = i / REEX_SAGE_TC_TILE;
            const int ki = i % REEX_SAGE_TC_TILE;
            p8[qi][ki] = reex_sage_quant_u7(p_tile[qi][ki], p_scale[qi]);
        }
        for (int ci = tid; ci < REEX_SAGE_TC_BN; ci += REEX_SAGE_TC_THREADS) {
            const int c = c0 + ci;
            v_scale[ci] = (c < DV && blk < n_v_blocks) ? vs_head[size_t(blk) * DV + c] : REEX_SAGE_F32_TINY;
        }
        for (int i = tid; i < REEX_SAGE_TC_TILE * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
            const int ki = i / REEX_SAGE_TC_BN;
            const int ci = i % REEX_SAGE_TC_BN;
            const int t = t0 + ki;
            const int c = c0 + ci;
            const int8_t * vrow = (t < NK)
                ? v8_all + reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t) * DV
                : nullptr;
            v8[ki][ci] = (vrow != nullptr && c < DV) ? vrow[c] : int8_t(0);
        }
        __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, int8_t, nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, int8_t, nvcuda::wmma::row_major> b_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, int32_t> c_frag;
            const int qi0 = warp * REEX_SAGE_TC_TILE;
            nvcuda::wmma::load_matrix_sync(a_frag, &p8[qi0][0], REEX_SAGE_TC_TILE);
            for (int cj = 0; cj < REEX_SAGE_TC_BN; cj += REEX_SAGE_TC_TILE) {
                nvcuda::wmma::fill_fragment(c_frag, 0);
                nvcuda::wmma::load_matrix_sync(b_frag, &v8[0][cj], REEX_SAGE_TC_BN);
                nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                nvcuda::wmma::store_matrix_sync(
                    &acc[qi0][cj], c_frag, REEX_SAGE_TC_BN, nvcuda::wmma::mem_row_major);
            }
        }
#else
        for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
            const int qi = i / REEX_SAGE_TC_BN;
            const int ci = i % REEX_SAGE_TC_BN;
            int32_t s = 0;
            for (int k = 0; k < REEX_SAGE_TC_TILE; ++k) {
                s += int32_t(p8[qi][k]) * int32_t(v8[k][ci]);
            }
            acc[qi][ci] = s;
        }
#endif
        __syncthreads();
        for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
            const int qi = i / REEX_SAGE_TC_BN;
            const int ci = i % REEX_SAGE_TC_BN;
            fout[qi][ci] += float(acc[qi][ci]) * p_scale[qi] * v_scale[ci];
        }
        __syncthreads();
        }
    }

    for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
        const int qi = i / REEX_SAGE_TC_BN;
        const int ci = i % REEX_SAGE_TC_BN;
        const int q_idx = q0 + qi;
        const int c = c0 + ci;
        if (q_idx < NQ && c < DV) {
            if (part_o != nullptr && n_ksplit > 1) {
                part_o[(((size_t(ks_i) * n_batch + batch) * n_head + head) * NQ + q_idx) * DV + c] = fout[qi][ci];
            } else {
                char * out = reinterpret_cast<char *>(dst_data) + batch * dst_nb3 + head * dst_nb2 + q_idx * dst_nb1 + c * dst_nb0;
                *reinterpret_cast<float *>(out) = fout[qi][ci];
            }
        }
    }
}

__global__ void reex_sage_zero_pv_dst_kernel(
        float * dst_data, const int DV, const int NQ, const int n_head,
        const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2, const size_t dst_nb3) {
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int q_idx = int(blockIdx.y);
    const int hb = int(blockIdx.z);
    const int head = hb % n_head;
    const int batch = hb / n_head;
    if (c >= DV || q_idx >= NQ) {
        return;
    }
    char * out = reinterpret_cast<char *>(dst_data) + batch * dst_nb3 + head * dst_nb2 + q_idx * dst_nb1 + c * dst_nb0;
    *reinterpret_cast<float *>(out) = 0.0f;
}

// Left-fold K-tile partials in ks=0..n_ksplit-1 order. add_to_dst continues a previous wave.
__global__ void reex_sage_pv_reduce_ktile_kernel(
        const float * part_o, float * dst_data,
        const int DV, const int NQ, const int n_head, const int n_batch, const int n_ksplit, const int add_to_dst,
        const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2, const size_t dst_nb3) {
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int q_idx = int(blockIdx.y);
    const int hb = int(blockIdx.z);
    const int head = hb % n_head;
    const int batch = hb / n_head;
    if (c >= DV || q_idx >= NQ) {
        return;
    }
    char * out = reinterpret_cast<char *>(dst_data) + batch * dst_nb3 + head * dst_nb2 + q_idx * dst_nb1 + c * dst_nb0;
    float * dst = reinterpret_cast<float *>(out);
    float acc = add_to_dst ? *dst : 0.0f;
    const size_t inner = (size_t(batch) * n_head + head) * NQ + q_idx;
    const size_t plane = size_t(n_batch) * n_head * NQ * DV;
    for (int ks = 0; ks < n_ksplit; ++ks) {
        acc += part_o[size_t(ks) * plane + inner * DV + c];
    }
    *dst = acc;
}

// 2D tile over (Q, K). Pack P once per tile, then sweep DV.
// Each block writes one K-tile partial. Cross-tile FP32 reduction is ordered
// (part_o + left-fold, or a single writer) so atomicAdd order cannot change bits.
__global__ void reex_sage_full_pv_tc64_ktile_kernel(
        const char * p_data, const int8_t * v8_all,
        const float * v_scale_all,
        float * dst_data,
        float * part_o,
        const int DV, const int NK, const int NQ, const int GQA, const int n_head, const int n_kv_head,
        const int n_batch, const int n_v_blocks, const int cap_nk, const int p_block,
        const int ks_off, const int accum_dst,
        const size_t p_nb0, const size_t p_nb1, const size_t p_nb2, const size_t p_nb3,
        const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2, const size_t dst_nb3) {
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int q0 = int(blockIdx.x) * REEX_SAGE_TC_BM;
    const int t0_blk = (ks_off + int(blockIdx.y)) * REEX_SAGE_TC_BN;
    const int head = int(blockIdx.z) % n_head;
    const int batch = int(blockIdx.z) / n_head;
    if (q0 >= NQ || t0_blk >= NK) {
        return;
    }

    __shared__ float p_tile[REEX_SAGE_TC_BM][REEX_SAGE_TC_TILE];
    __shared__ __align__(16) int8_t p8[REEX_SAGE_TC_BM][REEX_SAGE_TC_BN];
    __shared__ float p_scale[REEX_SAGE_TC_BM][4];
    __shared__ __align__(16) int8_t v8[REEX_SAGE_TC_TILE][REEX_SAGE_TC_BN];
    __shared__ float v_scale[REEX_SAGE_TC_BN];
    __shared__ float fout[REEX_SAGE_TC_BM][REEX_SAGE_TC_BN];
    __shared__ __align__(16) int32_t acc[REEX_SAGE_TC_BM][REEX_SAGE_TC_BN];

    const int kv_head = head / GQA;
    const float * vs_head = v_scale_all + (size_t(batch) * n_kv_head + kv_head) * n_v_blocks * DV;
    const int t_hi = t0_blk + REEX_SAGE_TC_BN < NK ? t0_blk + REEX_SAGE_TC_BN : NK;

    if (p_block > REEX_SAGE_TC_TILE) {
        for (int qi = tid; qi < REEX_SAGE_TC_BM; qi += REEX_SAGE_TC_THREADS) {
            const int q_idx = q0 + qi;
            float amax = 0.0f;
            if (q_idx < NQ) {
                const char * prow = p_data + batch * p_nb3 + head * p_nb2 + q_idx * p_nb1;
                for (int t = t0_blk; t < t_hi; ++t) {
                    amax = fmaxf(amax, *reinterpret_cast<const float *>(prow + t * p_nb0));
                }
            }
            const float ps = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
            p_scale[qi][0] = ps;
            p_scale[qi][1] = ps;
            p_scale[qi][2] = ps;
            p_scale[qi][3] = ps;
        }
        __syncthreads();
    }

    for (int g = 0; g < 4; ++g) {
        const int t_base = t0_blk + g * REEX_SAGE_TC_TILE;
        for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_TILE; i += REEX_SAGE_TC_THREADS) {
            const int qi = i / REEX_SAGE_TC_TILE;
            const int ki = i % REEX_SAGE_TC_TILE;
            const int q_idx = q0 + qi;
            const int t = t_base + ki;
            float pv = 0.0f;
            if (q_idx < NQ && t < NK) {
                pv = *reinterpret_cast<const float *>(
                    p_data + batch * p_nb3 + head * p_nb2 + q_idx * p_nb1 + t * p_nb0);
            }
            p_tile[qi][ki] = pv;
        }
        __syncthreads();
        if (p_block <= REEX_SAGE_TC_TILE) {
            for (int qi = tid; qi < REEX_SAGE_TC_BM; qi += REEX_SAGE_TC_THREADS) {
                float amax = 0.0f;
                for (int ki = 0; ki < REEX_SAGE_TC_TILE; ++ki) {
                    amax = fmaxf(amax, p_tile[qi][ki]);
                }
                p_scale[qi][g] = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
            }
            __syncthreads();
        }
        for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_TILE; i += REEX_SAGE_TC_THREADS) {
            const int qi = i / REEX_SAGE_TC_TILE;
            const int ki = i % REEX_SAGE_TC_TILE;
            p8[qi][g * REEX_SAGE_TC_TILE + ki] = reex_sage_quant_u7(p_tile[qi][ki], p_scale[qi][g]);
        }
        __syncthreads();
    }

    for (int c0 = 0; c0 < DV; c0 += REEX_SAGE_TC_BN) {
        for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
            fout[i / REEX_SAGE_TC_BN][i % REEX_SAGE_TC_BN] = 0.0f;
        }
        __syncthreads();
        for (int g = 0; g < 4; ++g) {
            const int t_base = t0_blk + g * REEX_SAGE_TC_TILE;
            const int blk = t_base / p_block;
            for (int ci = tid; ci < REEX_SAGE_TC_BN; ci += REEX_SAGE_TC_THREADS) {
                const int c = c0 + ci;
                v_scale[ci] = (c < DV && blk < n_v_blocks) ? vs_head[size_t(blk) * DV + c] : REEX_SAGE_F32_TINY;
            }
            for (int i = tid; i < REEX_SAGE_TC_TILE * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
                const int ki = i / REEX_SAGE_TC_BN;
                const int ci = i % REEX_SAGE_TC_BN;
                const int t = t_base + ki;
                const int c = c0 + ci;
                const int8_t * vrow = (t < NK)
                    ? v8_all + reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t) * DV
                    : nullptr;
                v8[ki][ci] = (vrow != nullptr && c < DV) ? vrow[c] : int8_t(0);
            }
            __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, int8_t, nvcuda::wmma::row_major> a_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, int8_t, nvcuda::wmma::row_major> b_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, int32_t> c_frag;
                const int qi0 = warp * REEX_SAGE_TC_TILE;
                nvcuda::wmma::load_matrix_sync(a_frag, &p8[qi0][g * REEX_SAGE_TC_TILE], REEX_SAGE_TC_BN);
                for (int cj = 0; cj < REEX_SAGE_TC_BN; cj += REEX_SAGE_TC_TILE) {
                    nvcuda::wmma::fill_fragment(c_frag, 0);
                    nvcuda::wmma::load_matrix_sync(b_frag, &v8[0][cj], REEX_SAGE_TC_BN);
                    nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                    nvcuda::wmma::store_matrix_sync(
                        &acc[qi0][cj], c_frag, REEX_SAGE_TC_BN, nvcuda::wmma::mem_row_major);
                }
            }
#else
            for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
                const int qi = i / REEX_SAGE_TC_BN;
                const int ci = i % REEX_SAGE_TC_BN;
                int32_t s = 0;
                for (int k = 0; k < REEX_SAGE_TC_TILE; ++k) {
                    s += int32_t(p8[qi][g * REEX_SAGE_TC_TILE + k]) * int32_t(v8[k][ci]);
                }
                acc[qi][ci] = s;
            }
#endif
            __syncthreads();
            for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
                const int qi = i / REEX_SAGE_TC_BN;
                const int ci = i % REEX_SAGE_TC_BN;
                fout[qi][ci] += float(acc[qi][ci]) * p_scale[qi][g] * v_scale[ci];
            }
            __syncthreads();
        }
        for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
            const int qi = i / REEX_SAGE_TC_BN;
            const int ci = i % REEX_SAGE_TC_BN;
            const int q_idx = q0 + qi;
            const int c = c0 + ci;
            if (q_idx < NQ && c < DV) {
                if (part_o != nullptr) {
                    part_o[(((size_t(blockIdx.y) * n_batch + batch) * n_head + head) * NQ + q_idx) * DV + c] =
                        fout[qi][ci];
                } else {
                    float * out = reinterpret_cast<float *>(
                        reinterpret_cast<char *>(dst_data) + batch * dst_nb3 + head * dst_nb2 + q_idx * dst_nb1 + c * dst_nb0);
                    if (accum_dst) {
                        *out += fout[qi][ci];
                    } else {
                        *out = fout[qi][ci];
                    }
                }
            }
        }
        __syncthreads();
    }
}

static int32_t reex_sage_mm_tag(const ggml_tensor * dst) {
    int32_t tag = 0;
    memcpy(&tag, reinterpret_cast<const int32_t *>(dst->op_params) + 1, sizeof(tag));
    return tag;
}

static bool reex_sage_full_qk_ok(const ggml_tensor * k, const ggml_tensor * q, const ggml_tensor * dst) {
    return k != nullptr && q != nullptr && dst != nullptr &&
        q->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        (k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32) &&
        k->ne[0] == q->ne[0] && k->ne[0] <= REEX_SAGE_MAX_D &&
        (k->ne[0] % REEX_SAGE_QK) == 0 &&
        k->ne[1] > 0 &&
        q->ne[2] % k->ne[2] == 0 &&
        dst->ne[0] == k->ne[1] && dst->ne[1] == q->ne[1];
}

using reex_sage_full_slot = reex_sage_reg_slot;
using reex_sage_k_slot = reex_sage_reg_slot;

struct reex_sage_stage_time {
    float mean_ms = 0;
    float pack_q_ms = 0;
    float pack_k_ms = 0;
    float qk_ms = 0;
    float pack_v_ms = 0;
    float pv_ms = 0;
    int qk_n = 0;
    int pv_n = 0;
};

static reex_sage_stage_time g_reex_sage_time;

struct reex_sage_ev {
    cudaStream_t stream;
    cudaEvent_t a{};
    cudaEvent_t b{};
    bool on;
    explicit reex_sage_ev(cudaStream_t s) : stream(s), on(reex_sage_time_enabled()) {
        if (!on) {
            return;
        }
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusActive) {
            on = false;
            return;
        }
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
        CUDA_CHECK(cudaEventRecord(a, stream));
    }
    float stop() {
        if (!on) {
            return 0.0f;
        }
        CUDA_CHECK(cudaEventRecord(b, stream));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        CUDA_CHECK(cudaEventDestroy(a));
        CUDA_CHECK(cudaEventDestroy(b));
        on = false;
        return ms;
    }
    ~reex_sage_ev() {
        if (on) {
            cudaEventDestroy(a);
            cudaEventDestroy(b);
        }
    }
};

static void reex_sage_time_dump() {
    const float attn = g_reex_sage_time.mean_ms + g_reex_sage_time.pack_q_ms +
        g_reex_sage_time.pack_k_ms + g_reex_sage_time.qk_ms +
        g_reex_sage_time.pack_v_ms + g_reex_sage_time.pv_ms;
    if (attn <= 0.0f) {
        return;
    }
    fprintf(stderr,
            "reex_sage_time: qk_n=%d pv_n=%d mean=%.2f pack_q=%.2f pack_k=%.2f qk=%.2f pack_v=%.2f pv=%.2f attn=%.2f ms"
            " (%.0f/%.0f/%.0f/%.0f/%.0f/%.0f %%)\n",
            g_reex_sage_time.qk_n, g_reex_sage_time.pv_n,
            g_reex_sage_time.mean_ms, g_reex_sage_time.pack_q_ms, g_reex_sage_time.pack_k_ms,
            g_reex_sage_time.qk_ms, g_reex_sage_time.pack_v_ms, g_reex_sage_time.pv_ms, attn,
            100.0f * g_reex_sage_time.mean_ms / attn,
            100.0f * g_reex_sage_time.pack_q_ms / attn,
            100.0f * g_reex_sage_time.pack_k_ms / attn,
            100.0f * g_reex_sage_time.qk_ms / attn,
            100.0f * g_reex_sage_time.pack_v_ms / attn,
            100.0f * g_reex_sage_time.pv_ms / attn);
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

static void reex_sage_full_slot_release(reex_sage_full_slot & slot) {
    reex_sage_reg_release(slot);
}

static void reex_sage_full_slot_ensure(
        reex_sage_full_slot & slot,
        const int cap_nk, const int DV, const int n_kv, const int batch, const int p_block) {
    if (slot.v8 != nullptr && slot.cap_nk >= cap_nk && slot.dv == DV &&
        slot.n_kv == n_kv && slot.batch == batch && slot.p_block == p_block) {
        return;
    }
    reex_sage_full_slot_release(slot);
    const int n_blocks = cap_nk / p_block;
    const size_t heads = size_t(n_kv) * batch;
    CUDA_CHECK(cudaMalloc(&slot.v8, heads * cap_nk * DV));
    CUDA_CHECK(cudaMalloc(&slot.v_scale, heads * n_blocks * DV * sizeof(float)));
    slot.cap_nk = cap_nk;
    slot.dv = DV;
    slot.n_kv = n_kv;
    slot.batch = batch;
    slot.p_block = p_block;
    slot.packed_nk = 0;
}

static void reex_sage_k_slot_release(reex_sage_k_slot & slot) {
    reex_sage_reg_release(slot);
}

static void reex_sage_hash_prepare(
        unsigned long long * & d_hash, unsigned long long * & h_hash, cudaEvent_t & ev) {
    if (d_hash == nullptr) {
        CUDA_CHECK(cudaMalloc(&d_hash, sizeof(unsigned long long)));
    }
    if (h_hash == nullptr) {
        CUDA_CHECK(cudaHostAlloc((void **) &h_hash, sizeof(unsigned long long), cudaHostAllocPortable));
    }
    if (ev == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    }
}

static void reex_sage_hash_queue(
        cudaStream_t stream, unsigned long long * d_hash, unsigned long long * h_hash, cudaEvent_t ev,
        bool & pending,
        const char * data, const ggml_type type, const int channel_ne0,
        const int dim, const int n_tok, const int n_kv_head, const int n_batch,
        const size_t nb0, const size_t nb1, const size_t nb2, const size_t nb3) {
    CUDA_CHECK(cudaMemsetAsync(d_hash, 0, sizeof(unsigned long long), stream));
    reex_sage_prefix_hash_kernel<<<dim3((unsigned) n_kv_head, (unsigned) n_batch), 128, 0, stream>>>(
        data, d_hash, type, channel_ne0, dim, n_tok, nb0, nb1, nb2, nb3);
    CUDA_CHECK(cudaMemcpyAsync(h_hash, d_hash, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(ev, stream));
    pending = true;
}

static unsigned long long reex_sage_hash_collect(
        bool & pending, cudaEvent_t ev, const unsigned long long * h_hash) {
    if (!pending) {
        return 0;
    }
    CUDA_CHECK(cudaEventSynchronize(ev));
    pending = false;
    return *h_hash;
}

static void reex_sage_k_slot_ensure(
        reex_sage_k_slot & slot,
        const int cap_nk, const int D, const int n_kv, const int batch) {
    if (slot.k8 != nullptr && slot.cap_nk >= cap_nk && slot.d == D &&
        slot.n_kv == n_kv && slot.batch == batch) {
        return;
    }
    reex_sage_k_slot_release(slot);
    const size_t heads = size_t(n_kv) * batch;
    CUDA_CHECK(cudaMalloc(&slot.k8, heads * cap_nk * D));
    CUDA_CHECK(cudaMalloc(&slot.k_scale, heads * cap_nk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&slot.k_mean, heads * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&slot.k_count, heads * sizeof(int)));
    CUDA_CHECK(cudaMemset(slot.k_count, 0, heads * sizeof(int)));
    slot.cap_nk = cap_nk;
    slot.d = D;
    slot.n_kv = n_kv;
    slot.batch = batch;
    slot.packed_nk = 0;
}

static reex_sage_k_slot & reex_sage_k_slot_for(const void * k_ptr, int layer) {
    return reex_sage_reg_acquire(REEX_SAGE_SLOT_FULL_K, k_ptr, layer);
}

static reex_sage_full_slot & reex_sage_full_slot_for(const void * v_ptr, int layer) {
    return reex_sage_reg_acquire(REEX_SAGE_SLOT_FULL_V, v_ptr, layer);
}

static void reex_sage_launch_v_pack(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * v,
        const char * mask_ptr, const ggml_type mask_type,
        const size_t mask_nb0, const size_t mask_nb1, const int n_q_mask,
        float * v_scale, int8_t * v8,
        const int v_fa_layout, const int DV, const int NK, const int cap_nk,
        const int n_blocks, const int t_off, const int n_kv_head, const int n_batch, const int p_block) {
    const int blk0 = t_off / p_block;
    const int n_blk_end = (NK + p_block - 1) / p_block;
    const int n_blk_launch = n_blk_end - blk0;
    if (n_blk_launch > 0) {
        reex_sage_v_scale_kernel<<<dim3((unsigned) n_blk_launch, (unsigned) n_kv_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
            (const char *) v->data, v_scale,
            mask_ptr, mask_type, mask_nb0, mask_nb1, n_q_mask,
            v->type, v_fa_layout, DV, NK, n_kv_head, n_blocks, blk0, p_block,
            v->nb[0], v->nb[1], v->nb[2], v->nb[3]);
    }
    const int n_pack = NK - t_off;
    if (n_pack > 0) {
        reex_sage_pack_v_kernel<<<dim3((unsigned) n_pack, (unsigned) n_kv_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
            (const char *) v->data, v_scale, v8,
            v->type, v_fa_layout, DV, NK, cap_nk, n_blocks, t_off, n_kv_head, p_block,
            v->nb[0], v->nb[1], v->nb[2], v->nb[3]);
    }
}

static bool reex_sage_full_pv_ok(const ggml_tensor * v, const ggml_tensor * p, const ggml_tensor * dst) {
    if (v == nullptr || p == nullptr || dst == nullptr ||
        p->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !(v->type == GGML_TYPE_Q8_0 || v->type == GGML_TYPE_F16 || v->type == GGML_TYPE_F32) ||
        (v->type == GGML_TYPE_Q8_0 && (v->ne[0] % REEX_SAGE_QK) != 0) ||
        p->ne[2] % v->ne[2] != 0 || dst->ne[1] != p->ne[1]) {
        return false;
    }
    const int layout = reex_sage_node_layout(dst);
    if (layout != REEX_SAGE_V_FA && layout != REEX_SAGE_V_TRANS) {
        return false;
    }
    const bool fa = layout == REEX_SAGE_V_FA;
    const int nk = fa ? int(v->ne[1]) : int(v->ne[0]);
    const int dv = fa ? int(v->ne[0]) : int(v->ne[1]);
    return nk == int(p->ne[0]) && dv == int(dst->ne[0]) &&
        nk > 0 && dv <= REEX_SAGE_MAX_D;
}

// Bound part_o workspace so long prefill does not allocate NK/64 full output planes.
static int reex_sage_pv_ktile_wave_ks(
        const int n_ksplit, const int n_batch, const int n_head, const int NQ, const int DV) {
    const size_t plane = size_t(n_batch) * size_t(n_head) * size_t(NQ) * size_t(DV);
    if (n_ksplit <= 1 || plane == 0) {
        return 1;
    }
    constexpr size_t k_max_bytes = 256ull << 20;
    const size_t max_ks = k_max_bytes / (plane * sizeof(float));
    if (max_ks == 0) {
        return 1;
    }
    return max_ks < size_t(n_ksplit) ? int(max_ks) : n_ksplit;
}

static void reex_sage_launch_pv_ktile(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * p,
        const int8_t * v8_ptr,
        const float * vsc_ptr,
        ggml_tensor * dst,
        const int DV, const int NK, const int NQ, const int gqa,
        const int n_head, const int n_kv_head, const int n_batch,
        const int n_blocks, const int cap_nk, const int p_block) {
    const int n_ksplit = (NK + REEX_SAGE_TC_BN - 1) / REEX_SAGE_TC_BN;
    const unsigned grid_x = (unsigned) ((NQ + REEX_SAGE_TC_BM - 1) / REEX_SAGE_TC_BM);
    const unsigned grid_z = (unsigned) (n_head * n_batch);
    const dim3 reduce_grid((unsigned) ((DV + 255) / 256), (unsigned) NQ, grid_z);

    const auto launch_ktile = [&](float * part_o, unsigned grid_y, int ks_off, int accum_dst) {
        reex_sage_full_pv_tc64_ktile_kernel<<<dim3(grid_x, grid_y, grid_z), REEX_SAGE_TC_THREADS, 0, ctx.stream()>>>(
            (const char *) p->data, v8_ptr, vsc_ptr,
            (float *) dst->data, part_o,
            DV, NK, NQ, gqa, n_head, n_kv_head, n_batch,
            n_blocks, cap_nk, p_block, ks_off, accum_dst,
            p->nb[0], p->nb[1], p->nb[2], p->nb[3],
            dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
    };

    if (n_ksplit <= 1) {
        launch_ktile(nullptr, 1, 0, 0);
        return;
    }

    const int wave_ks_mem = reex_sage_pv_ktile_wave_ks(n_ksplit, n_batch, n_head, NQ, DV);
    const int group_tiles = REEX_SAGE_K_GROUP / REEX_SAGE_TC_BN;
    const int wave_ks = wave_ks_mem > group_tiles ? group_tiles : wave_ks_mem;
    if (reex_sage_trace_enabled()) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            fprintf(stderr,
                    "reex_sage_full_pv_ordered: NQ=%d NK=%d DV=%d heads=%d ksplit=%d wave_ks=%d\n",
                    NQ, NK, DV, n_head, n_ksplit, wave_ks);
        }
    }
    if (wave_ks <= 1) {
        reex_sage_zero_pv_dst_kernel<<<reduce_grid, 256, 0, ctx.stream()>>>(
            (float *) dst->data, DV, NQ, n_head,
            dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
        for (int ks = 0; ks < n_ksplit; ++ks) {
            launch_ktile(nullptr, 1, ks, 1);
        }
        return;
    }

    const size_t plane = size_t(n_batch) * n_head * NQ * DV;
    ggml_cuda_pool_alloc<float> part_alloc(ctx.pool(), size_t(wave_ks) * plane);
    float * part_o = part_alloc.get();
    for (int ks0 = 0; ks0 < n_ksplit; ks0 += wave_ks) {
        const int this_ks = n_ksplit - ks0 < wave_ks ? n_ksplit - ks0 : wave_ks;
        launch_ktile(part_o, (unsigned) this_ks, ks0, 0);
        reex_sage_pv_reduce_ktile_kernel<<<reduce_grid, 256, 0, ctx.stream()>>>(
            part_o, (float *) dst->data,
            DV, NQ, n_head, n_batch, this_ks, ks0 > 0 ? 1 : 0,
            dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
    }
}

} // namespace

bool reex_sage_try_full_mm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int32_t tag = reex_sage_mm_tag(dst);
    if (tag == REEX_SAGE_MM_TAG_QK) {
        if (src0 != nullptr && src0->ne[0] > REEX_SAGE_MAX_D) {
            GGML_ABORT("reex_sage: prefill QK head_dim %d exceeds supported %d; refusing generic matmul fallback\n",
                       (int) src0->ne[0], REEX_SAGE_MAX_D);
        }
        if (!reex_sage_full_qk_ok(src0, src1, dst)) {
            GGML_ABORT("reex_sage: tagged prefill QK cannot run the Sage kernel; refusing generic matmul fallback\n");
        }
        const int D = int(src0->ne[0]);
        const int NK = int(src0->ne[1]);
        const int NQ = int(src1->ne[1]);
        const int gqa = int(src1->ne[2] / src0->ne[2]);
        float q_scale_input = 1.0f;
        memcpy(&q_scale_input, reinterpret_cast<const int32_t *>(dst->op_params) + 2, sizeof(q_scale_input));
        if (!(q_scale_input > 0.0f) || !std::isfinite(q_scale_input)) {
            q_scale_input = 1.0f;
        }
        const ggml_tensor * mask = dst->src[2];
        const char * mask_ptr = mask ? (const char *) mask->data : nullptr;
        const ggml_type mask_type = mask ? mask->type : GGML_TYPE_F32;
        const size_t mask_nb0 = mask ? mask->nb[0] : 0;
        const size_t mask_nb1 = mask ? mask->nb[1] : 0;
        const int n_q_mask = mask ? int(mask->ne[1]) : 1;
        const int n_head = int(src1->ne[2]);
        const int n_batch = int(src1->ne[3]);
        const int n_kv_head = int(src0->ne[2]);
        const bool use_tc = reex_sage_tc_enabled() && (D % REEX_SAGE_TC_TILE) == 0 && NQ >= REEX_SAGE_TC_TILE;
        static int logged_nk = -1;
        if (reex_sage_trace_enabled() && logged_nk != NK) {
            logged_nk = NK;
            fprintf(stderr, "reex_sage_full_qk: A8W8 INT32 %s D=%d NQ=%d NK=%d groups=%d group=%d heads=%d scale=%.6f (official softmax)\n",
                    use_tc ? "wmma-packed+k-sidecar" : "dp4a", D, NQ, NK,
                    (NK + REEX_SAGE_K_GROUP - 1) / REEX_SAGE_K_GROUP, REEX_SAGE_K_GROUP,
                    n_head, q_scale_input);
        }
        if (use_tc) {
            const int cap_need = reex_sage_next_cap(NK);
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
            const int sage_layer = reex_sage_node_layer(dst);
            const int sage_swa = reex_sage_node_swa(dst);
            reex_sage_k_slot & kslot = reex_sage_k_slot_for(src0->data, sage_layer);
            const bool slot_ready = kslot.k8 != nullptr && kslot.cap_nk >= cap_need &&
                kslot.d == D && kslot.n_kv == n_kv_head && kslot.batch == n_batch;
            const bool use_slot = capture != cudaStreamCaptureStatusActive || slot_ready;

            int cap_nk = NK;
            int t_off = 0;
            ggml_cuda_pool_alloc<int8_t> k8_alloc(ctx.pool(), use_slot ? 1 : size_t(n_kv_head) * n_batch * NK * D);
            ggml_cuda_pool_alloc<float> ksc_alloc(ctx.pool(), use_slot ? 1 : size_t(n_kv_head) * n_batch * NK);
            int8_t * k8_ptr = k8_alloc.get();
            float * ksc_ptr = ksc_alloc.get();
            if (use_slot) {
                const uint64_t node_epoch = reex_sage_node_epoch(dst);
                const bool epoch_ok = node_epoch != 0 && kslot.epoch == node_epoch;
                const int force = (reex_sage_recompute_enabled() || !epoch_ok || n_batch > 1 || sage_swa) ? 1 : 0;
                if (force) {
                    kslot.packed_nk = 0;
                }
                unsigned long long saved_hash = 0;
                int saved_nk = 0;
                if (reex_sage_prefix_hash_enabled() && capture != cudaStreamCaptureStatusActive && kslot.hash_pending) {
                    saved_hash = reex_sage_hash_collect(kslot.hash_pending, kslot.hash_ev, kslot.h_hash);
                    saved_nk = kslot.packed_nk;
                }
                if (capture != cudaStreamCaptureStatusActive) {
                    reex_sage_k_slot_ensure(kslot, cap_need, D, n_kv_head, n_batch);
                    reex_sage_reg_bind(kslot, REEX_SAGE_SLOT_FULL_K, src0->data, sage_layer, node_epoch);
                    if (reex_sage_prefix_hash_enabled()) {
                        reex_sage_hash_prepare(kslot.d_hash, kslot.h_hash, kslot.hash_ev);
                        if (kslot.packed_nk > 0 && NK > kslot.packed_nk && saved_nk == kslot.packed_nk) {
                            reex_sage_hash_queue(
                                ctx.stream(), kslot.d_hash, kslot.h_hash, kslot.hash_ev, kslot.hash_pending,
                                (const char *) src0->data, src0->type, 1,
                                D, kslot.packed_nk, n_kv_head, n_batch,
                                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3]);
                            const unsigned long long now = reex_sage_hash_collect(
                                kslot.hash_pending, kslot.hash_ev, kslot.h_hash);
                            if (now != saved_hash) {
                                kslot.packed_nk = 0;
                            }
                        }
                    }
                } else {
                    reex_sage_reg_bind(kslot, REEX_SAGE_SLOT_FULL_K, src0->data, sage_layer, node_epoch);
                }
                cap_nk = kslot.cap_nk;
                k8_ptr = kslot.k8;
                ksc_ptr = kslot.k_scale;
                const int prev_last = (!force && kslot.packed_nk > 0) ? kslot.packed_nk - 1 : -1;
                const int length_act = reex_sage_pack_act(
                    force, prev_last, NK > 0 ? NK - 1 : -1, 1, n_batch, sage_swa);
                const int causal = length_act == REEX_SAGE_PACK_REBUILD || capture == cudaStreamCaptureStatusActive
                    ? 1
                    : reex_sage_prefix_causal(
                        ctx.stream(), mask_ptr, (int) mask_type, mask_nb0, mask_nb1, n_q_mask, NK);
                t_off = reex_sage_t_off(kslot.packed_nk, NK, force, n_batch, sage_swa, causal, 1);
            }

            ggml_cuda_pool_alloc<float> mean_alloc(ctx.pool(), use_slot ? 1 : size_t(n_kv_head) * n_batch * D);
            float * mean_ptr = use_slot ? kslot.k_mean : mean_alloc.get();
            int * count_ptr = use_slot ? kslot.k_count : nullptr;
            // Always rescan. An incremental mean follows whichever earlier chunk
            // reset the sum, so a cold context and a reused slot disagree.
            const int mean_old = 0;
            ggml_cuda_pool_alloc<int8_t> q8_alloc(ctx.pool(), size_t(n_head) * n_batch * NQ * D);
            ggml_cuda_pool_alloc<float> qsc_alloc(ctx.pool(), size_t(n_head) * n_batch * NQ);
            ggml_cuda_pool_alloc<float> qdm_alloc(ctx.pool(), size_t(n_head) * n_batch * NQ);
            {
                reex_sage_ev ev(ctx.stream());
                reex_sage_k_mean_kernel<<<dim3((unsigned) n_kv_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
                    (const char *) src0->data, mean_ptr, count_ptr,
                    mask_ptr, mask_type, mask_nb0, mask_nb1, n_q_mask,
                    src0->type, D, NK, mean_old, n_kv_head,
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3]);
                g_reex_sage_time.mean_ms += ev.stop();
            }
            {
                reex_sage_ev ev(ctx.stream());
                reex_sage_pack_q_kernel<<<dim3((unsigned) NQ, (unsigned) n_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
                    (const char *) src1->data, mean_ptr, q8_alloc.get(), qsc_alloc.get(), qdm_alloc.get(),
                    q_scale_input, D, NQ, n_head, gqa, n_kv_head,
                    src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3]);
                g_reex_sage_time.pack_q_ms += ev.stop();
            }
            const int n_pack = NK - t_off;
            if (n_pack > 0) {
                reex_sage_ev ev(ctx.stream());
                reex_sage_pack_k_kernel<<<dim3((unsigned) n_pack, (unsigned) n_kv_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
                    (const char *) src0->data, k8_ptr, ksc_ptr,
                    src0->type, D, NK, cap_nk, t_off, n_kv_head,
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3]);
                g_reex_sage_time.pack_k_ms += ev.stop();
            }
            if (use_slot) {
                if (reex_sage_prefix_hash_enabled() && capture != cudaStreamCaptureStatusActive) {
                    reex_sage_hash_queue(
                        ctx.stream(), kslot.d_hash, kslot.h_hash, kslot.hash_ev, kslot.hash_pending,
                        (const char *) src0->data, src0->type, 1,
                        D, NK, n_kv_head, n_batch,
                        src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3]);
                }
                kslot.packed_nk = NK;
            }
            {
                reex_sage_ev ev(ctx.stream());
                const bool tc64 = NQ >= REEX_SAGE_TC_BM && NK >= REEX_SAGE_TC_BN;
                const int tile = tc64 ? REEX_SAGE_TC_BN : REEX_SAGE_TC_TILE;
                const int q_tile = tc64 ? REEX_SAGE_TC_BM : REEX_SAGE_TC_TILE;
                const unsigned n_q = (unsigned) ((NQ + q_tile - 1) / q_tile);
                const unsigned n_hb = (unsigned) (n_head * n_batch);
                for (int t_lo = 0; t_lo < NK; t_lo += REEX_SAGE_K_GROUP) {
                    const int t_hi = t_lo + REEX_SAGE_K_GROUP < NK ? t_lo + REEX_SAGE_K_GROUP : NK;
                    const int tile0 = t_lo / tile;
                    const unsigned n_tiles = (unsigned) ((t_hi - t_lo + tile - 1) / tile);
                    const dim3 grid(n_q, n_tiles, n_hb);
                    if (tc64) {
                        reex_sage_full_qk_tc64_kernel<<<grid, REEX_SAGE_TC_THREADS, 0, ctx.stream()>>>(
                            q8_alloc.get(), k8_ptr, qsc_alloc.get(), ksc_ptr, qdm_alloc.get(),
                            (float *) dst->data, D, NK, NQ, gqa, n_head, n_kv_head, cap_nk, tile0,
                            dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
                    } else {
                        reex_sage_full_qk_tc_kernel<<<grid, 32, 0, ctx.stream()>>>(
                            q8_alloc.get(), k8_ptr, qsc_alloc.get(), ksc_ptr, qdm_alloc.get(),
                            (float *) dst->data, D, NK, NQ, gqa, n_head, n_kv_head, cap_nk, tile0,
                            dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
                    }
                }
                g_reex_sage_time.qk_ms += ev.stop();
            }
            g_reex_sage_time.qk_n += 1;
            if (reex_sage_time_enabled() && (g_reex_sage_time.qk_n % 16) == 0) {
                reex_sage_time_dump();
            }
        } else {
            const dim3 grid((unsigned) NQ, (unsigned) n_head, (unsigned) n_batch);
            for (int t_lo = 0; t_lo < NK; t_lo += REEX_SAGE_K_GROUP) {
                const int t_hi = t_lo + REEX_SAGE_K_GROUP < NK ? t_lo + REEX_SAGE_K_GROUP : NK;
                reex_sage_full_qk_kernel<<<grid, 256, 0, ctx.stream()>>>(
                    (const char *) src0->data, (const char *) src1->data, (float *) dst->data,
                    mask_ptr, mask_type, mask_nb0, mask_nb1, n_q_mask,
                    src0->type, q_scale_input, D, NK, t_lo, t_hi, NQ, gqa,
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                    src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (tag == REEX_SAGE_MM_TAG_PV) {
        const int sage_layout = reex_sage_node_layout(dst);
        if (sage_layout != REEX_SAGE_V_FA && sage_layout != REEX_SAGE_V_TRANS) {
            GGML_ABORT("reex_sage: prefill PV V layout was not stamped; refusing to guess from strides\n");
        }
        const int v_fa_layout = sage_layout == REEX_SAGE_V_FA ? 1 : 0;
        const int dv_now = src0 == nullptr ? 0 : (v_fa_layout ? (int) src0->ne[0] : (int) src0->ne[1]);
        if (dv_now > REEX_SAGE_MAX_D) {
            GGML_ABORT("reex_sage: prefill PV head_dim %d exceeds supported %d; refusing generic matmul fallback\n",
                       dv_now, REEX_SAGE_MAX_D);
        }
        if (!reex_sage_full_pv_ok(src0, src1, dst)) {
            GGML_ABORT("reex_sage: tagged prefill PV cannot run the Sage kernel; refusing generic matmul fallback\n");
        }
        const int NK = v_fa_layout ? int(src0->ne[1]) : int(src0->ne[0]);
        const int DV = v_fa_layout ? int(src0->ne[0]) : int(src0->ne[1]);
        const int NQ = int(src1->ne[1]);
        const int gqa = int(src1->ne[2] / src0->ne[2]);
        const ggml_tensor * mask = dst->src[2];
        const char * mask_ptr = mask ? (const char *) mask->data : nullptr;
        const ggml_type mask_type = mask ? mask->type : GGML_TYPE_F32;
        const size_t mask_nb0 = mask ? mask->nb[0] : 0;
        const size_t mask_nb1 = mask ? mask->nb[1] : 0;
        const int n_q_mask = mask ? int(mask->ne[1]) : 1;
        const int n_head = int(src1->ne[2]);
        const int n_batch = int(src1->ne[3]);
        const int n_kv_head = int(src0->ne[2]);
        const bool use_tc = reex_sage_tc_enabled() && (DV % REEX_SAGE_TC_TILE) == 0 && NQ >= REEX_SAGE_TC_TILE;
        const int p_block = reex_sage_p_block();
        static int logged_nk = -1;
        if (reex_sage_trace_enabled() && logged_nk != NK) {
            logged_nk = NK;
            fprintf(stderr, "reex_sage_full_pv: A8W8 INT32 %s pblock=%d DV=%d NQ=%d NK=%d groups=%d group=%d heads=%d v_layout=%s type=%s ne=[%lld,%lld,%lld] nb1=%zu nb2=%zu (official softmax)\n",
                    use_tc ? "wmma-packed+v-sidecar" : "dp4a", p_block, DV, NQ, NK,
                    (NK + REEX_SAGE_K_GROUP - 1) / REEX_SAGE_K_GROUP, REEX_SAGE_K_GROUP, n_head,
                    v_fa_layout ? "fa" : "trans", ggml_type_name(src0->type),
                    (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2],
                    src0->nb[1], src0->nb[2]);
        }
        if (use_tc) {
            const int n_blocks_nk = (NK + p_block - 1) / p_block;
            const int cap_need = reex_sage_next_cap(NK);
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
            const int sage_layer = reex_sage_node_layer(dst);
            const int sage_swa = reex_sage_node_swa(dst);
            reex_sage_full_slot & slot = reex_sage_full_slot_for(src0->data, sage_layer);
            const bool slot_ready = slot.v8 != nullptr && slot.cap_nk >= cap_need &&
                slot.dv == DV && slot.n_kv == n_kv_head && slot.batch == n_batch &&
                slot.p_block == p_block;
            const bool use_slot = capture != cudaStreamCaptureStatusActive || slot_ready;

            int cap_nk = NK;
            int n_blocks = n_blocks_nk;
            int t_off = 0;
            ggml_cuda_pool_alloc<float> vscale_alloc(ctx.pool(), use_slot ? 1 : size_t(n_kv_head) * n_batch * n_blocks_nk * DV);
            ggml_cuda_pool_alloc<int8_t> v8_alloc(ctx.pool(), use_slot ? 1 : size_t(n_kv_head) * n_batch * NK * DV);
            int8_t * v8_ptr = v8_alloc.get();
            float * vsc_ptr = vscale_alloc.get();

            if (use_slot) {
                const uint64_t node_epoch = reex_sage_node_epoch(dst);
                const bool epoch_ok = node_epoch != 0 && slot.epoch == node_epoch;
                const int force = (reex_sage_recompute_enabled() || !epoch_ok || n_batch > 1 || sage_swa) ? 1 : 0;
                if (force) {
                    slot.packed_nk = 0;
                }
                unsigned long long saved_hash = 0;
                int saved_nk = 0;
                if (reex_sage_prefix_hash_enabled() && capture != cudaStreamCaptureStatusActive && slot.hash_pending) {
                    saved_hash = reex_sage_hash_collect(slot.hash_pending, slot.hash_ev, slot.h_hash);
                    saved_nk = slot.packed_nk;
                }
                if (capture != cudaStreamCaptureStatusActive) {
                    reex_sage_full_slot_ensure(slot, cap_need, DV, n_kv_head, n_batch, p_block);
                    reex_sage_reg_bind(slot, REEX_SAGE_SLOT_FULL_V, src0->data, sage_layer, node_epoch);
                    if (reex_sage_prefix_hash_enabled()) {
                        reex_sage_hash_prepare(slot.d_hash, slot.h_hash, slot.hash_ev);
                        if (slot.packed_nk > 0 && NK > slot.packed_nk && saved_nk == slot.packed_nk) {
                            reex_sage_hash_queue(
                                ctx.stream(), slot.d_hash, slot.h_hash, slot.hash_ev, slot.hash_pending,
                                (const char *) src0->data, src0->type, v_fa_layout,
                                DV, slot.packed_nk, n_kv_head, n_batch,
                                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3]);
                            const unsigned long long now = reex_sage_hash_collect(
                                slot.hash_pending, slot.hash_ev, slot.h_hash);
                            if (now != saved_hash) {
                                slot.packed_nk = 0;
                            }
                        }
                    }
                } else {
                    reex_sage_reg_bind(slot, REEX_SAGE_SLOT_FULL_V, src0->data, sage_layer, node_epoch);
                }
                cap_nk = slot.cap_nk;
                n_blocks = cap_nk / p_block;
                v8_ptr = slot.v8;
                vsc_ptr = slot.v_scale;
                const int prev_last = (!force && slot.packed_nk > 0) ? slot.packed_nk - 1 : -1;
                const int length_act = reex_sage_pack_act(
                    force, prev_last, NK > 0 ? NK - 1 : -1, 1, n_batch, sage_swa);
                const int causal = length_act == REEX_SAGE_PACK_REBUILD || capture == cudaStreamCaptureStatusActive
                    ? 1
                    : reex_sage_prefix_causal(
                        ctx.stream(), mask_ptr, (int) mask_type, mask_nb0, mask_nb1, n_q_mask, NK);
                t_off = reex_sage_t_off(slot.packed_nk, NK, force, n_batch, sage_swa, causal, p_block);
            }

            {
                reex_sage_ev ev(ctx.stream());
                reex_sage_launch_v_pack(
                    ctx, src0, mask_ptr, mask_type, mask_nb0, mask_nb1, n_q_mask,
                    vsc_ptr, v8_ptr, v_fa_layout, DV, NK, cap_nk, n_blocks, t_off, n_kv_head, n_batch, p_block);
                g_reex_sage_time.pack_v_ms += ev.stop();
            }
            if (use_slot) {
                if (reex_sage_prefix_hash_enabled() && capture != cudaStreamCaptureStatusActive) {
                    reex_sage_hash_queue(
                        ctx.stream(), slot.d_hash, slot.h_hash, slot.hash_ev, slot.hash_pending,
                        (const char *) src0->data, src0->type, v_fa_layout,
                        DV, NK, n_kv_head, n_batch,
                        src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3]);
                }
                slot.packed_nk = NK;
            }

            if (NQ >= REEX_SAGE_TC_BM && NK >= REEX_SAGE_TC_BN && DV >= REEX_SAGE_TC_BN) {
                reex_sage_ev ev(ctx.stream());
                reex_sage_launch_pv_ktile(
                    ctx, src1, v8_ptr, vsc_ptr, dst,
                    DV, NK, NQ, gqa, n_head, n_kv_head, n_batch,
                    n_blocks, cap_nk, p_block);
                g_reex_sage_time.pv_ms += ev.stop();
                g_reex_sage_time.pv_n += 1;
            } else if (NQ >= REEX_SAGE_TC_BM && DV >= REEX_SAGE_TC_BN) {
                reex_sage_ev ev(ctx.stream());
                const dim3 grid(
                    (unsigned) ((NQ + REEX_SAGE_TC_BM - 1) / REEX_SAGE_TC_BM),
                    (unsigned) ((DV + REEX_SAGE_TC_BN - 1) / REEX_SAGE_TC_BN),
                    (unsigned) (n_head * n_batch));
                reex_sage_full_pv_tc64_kernel<<<grid, REEX_SAGE_TC_THREADS, 0, ctx.stream()>>>(
                    (const char *) src1->data, v8_ptr, vsc_ptr,
                    (float *) dst->data, nullptr, DV, NK, NQ, gqa, n_head, n_kv_head,
                    n_batch, n_blocks, cap_nk, p_block, 1, NK,
                    src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
                g_reex_sage_time.pv_ms += ev.stop();
                g_reex_sage_time.pv_n += 1;
            } else {
                ggml_cuda_pool_alloc<int8_t> p8_alloc(ctx.pool(), size_t(n_head) * n_batch * NQ * NK);
                ggml_cuda_pool_alloc<float> psc_alloc(ctx.pool(), size_t(n_head) * n_batch * NQ * n_blocks_nk);
                reex_sage_pack_p_kernel<<<dim3((unsigned) NQ, (unsigned) n_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
                    (const char *) src1->data, p8_alloc.get(), psc_alloc.get(),
                    NK, NQ, n_head, n_blocks_nk, p_block, src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3]);
                const dim3 grid(
                    (unsigned) ((NQ + REEX_SAGE_TC_TILE - 1) / REEX_SAGE_TC_TILE),
                    (unsigned) ((DV + REEX_SAGE_TC_TILE - 1) / REEX_SAGE_TC_TILE),
                    (unsigned) (n_head * n_batch));
                reex_sage_full_pv_tc_kernel<<<grid, 32, 0, ctx.stream()>>>(
                    p8_alloc.get(), v8_ptr, psc_alloc.get(), vsc_ptr,
                    (float *) dst->data, DV, NK, NQ, gqa, n_head, n_kv_head,
                    n_blocks_nk, n_blocks, cap_nk, p_block,
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
            }
        } else {
            const dim3 grid((unsigned) NQ, (unsigned) n_head, (unsigned) n_batch);
            for (int grp = 0, t_lo = 0; t_lo < NK; ++grp, t_lo += REEX_SAGE_K_GROUP) {
                const int t_hi = t_lo + REEX_SAGE_K_GROUP < NK ? t_lo + REEX_SAGE_K_GROUP : NK;
                reex_sage_full_pv_kernel<<<grid, 256, 0, ctx.stream()>>>(
                    (const char *) src0->data, (const char *) src1->data, (float *) dst->data,
                    mask_ptr, mask_type, mask_nb0, mask_nb1, n_q_mask,
                    src0->type, v_fa_layout, DV, NK, t_lo, t_hi, grp > 0 ? 1 : 0,
                    NQ, gqa, p_block,
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                    src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        if (reex_sage_time_enabled() && (g_reex_sage_time.pv_n % 8) == 0) {
            reex_sage_time_dump();
        }
        return true;
    }
    return false;
}

int reex_sage_reg_nslots() {
    static const int n = []() {
        const char * value = std::getenv("LLAMA_REEX_SAGE_SLOTS");
        int count = REEX_SAGE_REG_CAP;
        if (value != nullptr && value[0] != '\0') {
            count = std::atoi(value);
        }
        if (count < 1) {
            count = 1;
        }
        if (count > REEX_SAGE_REG_CAP) {
            count = REEX_SAGE_REG_CAP;
        }
        return count;
    }();
    return n;
}

static reex_sage_reg_slot g_reex_sage_reg[REEX_SAGE_REG_CAP];
static int g_reex_sage_reg_clock = 0;

void reex_sage_reg_release(reex_sage_reg_slot & slot) {
    if (slot.hash_pending && slot.hash_ev != nullptr) {
        cudaEventSynchronize(slot.hash_ev);
    }
    if (slot.hash_ev != nullptr) {
        cudaEventDestroy(slot.hash_ev);
    }
    cudaFree(slot.k8);
    cudaFree(slot.k_scale);
    cudaFree(slot.k_mean);
    cudaFree(slot.k_count);
    cudaFree(slot.v8);
    cudaFree(slot.v_scale);
    cudaFree(slot.logits);
    cudaFree(slot.p8);
    cudaFree(slot.p_scale);
    cudaFree(slot.d_last);
    cudaFree(slot.d_hash);
    cudaFreeHost(slot.h_hash);
    slot = {};
}

reex_sage_reg_slot & reex_sage_reg_acquire(int kind, const void * ptr, int layer) {
    const int nslots = reex_sage_reg_nslots();
    for (int i = 0; i < nslots; ++i) {
        reex_sage_reg_slot & slot = g_reex_sage_reg[i];
        if (slot.kind == kind && slot.ptr == ptr && slot.layer == layer && ptr != nullptr) {
            return slot;
        }
    }
    for (int i = 0; i < nslots; ++i) {
        if (g_reex_sage_reg[i].kind == REEX_SAGE_SLOT_NONE) {
            reex_sage_reg_slot & slot = g_reex_sage_reg[i];
            slot.kind = kind;
            slot.ptr = ptr;
            slot.layer = layer;
            return slot;
        }
    }
    const int victim = g_reex_sage_reg_clock % nslots;
    g_reex_sage_reg_clock = victim + 1;
    reex_sage_reg_release(g_reex_sage_reg[victim]);
    g_reex_sage_reg[victim].kind = kind;
    g_reex_sage_reg[victim].ptr = ptr;
    g_reex_sage_reg[victim].layer = layer;
    return g_reex_sage_reg[victim];
}

__global__ void reex_sage_mask_span_kernel(
        const char * mask, int mask_type, size_t nb0, size_t nb1, int n_q, int nk,
        int * last_out, int * kept_out) {
    int last = -1;
    int kept = 0;
    for (int t = (int) threadIdx.x; t < nk; t += (int) blockDim.x) {
        if (reex_sage_kv_stat_kept(mask, (ggml_type) mask_type, nb0, nb1, n_q, t)) {
            last = t;
            kept += 1;
        }
    }
    __shared__ int s_last[256];
    __shared__ int s_kept[256];
    s_last[threadIdx.x] = last;
    s_kept[threadIdx.x] = kept;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if ((int) threadIdx.x < stride) {
            if (s_last[threadIdx.x + stride] > s_last[threadIdx.x]) {
                s_last[threadIdx.x] = s_last[threadIdx.x + stride];
            }
            s_kept[threadIdx.x] += s_kept[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *last_out = s_last[0];
        *kept_out = s_kept[0];
    }
}

int reex_sage_prefix_causal(
        cudaStream_t stream, const char * mask, int mask_type,
        size_t mask_nb0, size_t mask_nb1, int n_q, int nk) {
    if (mask == nullptr || nk <= 0) {
        return 1;
    }
    static int * d_last = nullptr;
    static int * d_kept = nullptr;
    static int * h_span = nullptr;
    if (d_last == nullptr) {
        CUDA_CHECK(cudaMalloc(&d_last, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_kept, sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&h_span, 2 * sizeof(int)));
    }
    reex_sage_mask_span_kernel<<<1, 256, 0, stream>>>(
        mask, mask_type, mask_nb0, mask_nb1, n_q, nk, d_last, d_kept);
    CUDA_CHECK(cudaMemcpyAsync(h_span, d_last, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_span + 1, d_kept, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int last = h_span[0];
    const int kept = h_span[1];
    return (last >= 0 && kept == last + 1) ? 1 : 0;
}
