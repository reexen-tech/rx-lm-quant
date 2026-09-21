#include "reex_sage_full_mm.cuh"
#include "reex_sage_quant.cuh"

#include <mma.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int REEX_SAGE_MAX_D = 256;
constexpr int REEX_SAGE_MAX_K = 4096;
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

// FA cache keeps V as [head_dim, token] (same as K). Full-attn cache stores
// the transposed [token, head_dim] view. After permute both can look like
// [256, 256, ...] when D == NK; distinguish with nb[1] > nb[2] (llama's v_trans).
static __device__ __forceinline__ float reex_sage_load_v(
        const char * ptr, const ggml_type type,
        const size_t nb0, const size_t nb1,
        const int t, const int c, const int v_fa_layout) {
    return v_fa_layout
        ? reex_sage_load_xy(ptr, type, nb0, nb1, c, t)
        : reex_sage_load_xy(ptr, type, nb0, nb1, t, c);
}

// QK: src0=K [D, NK, kv_head, batch], src1=Q [D, NQ, head, batch], dst [NK, NQ, head, batch]
// Q is scaled before quant (sage_quant q_scale_input). Official softmax then uses scale=1.
__global__ void reex_sage_full_qk_kernel(
        const char * k_data, const char * q_data, float * dst_data,
        const char * mask_data, const ggml_type mask_type, const size_t mask_nb0, const size_t mask_nb1, const int n_q_mask,
        const ggml_type k_type, const float q_scale_input,
        const int D, const int NK, const int NQ, const int GQA,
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

    for (int t = tid; t < NK; t += blockDim.x) {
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
        const int DV, const int NK, const int NQ, const int GQA, const int p_block,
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

    for (int c = tid; c < DV; c += blockDim.x) {
        float outv = 0.0f;
        for (int t0 = 0; t0 < NK; t0 += p_block) {
            const int t1 = t0 + p_block < NK ? t0 + p_block : NK;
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
        char * out = reinterpret_cast<char *>(dst_data) + batch * dst_nb3 + head * dst_nb2 + q_idx * dst_nb1 + c * dst_nb0;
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
        const int cap_nk,
        const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2, const size_t dst_nb3) {
    const int tid = int(threadIdx.x);
    const int q0 = int(blockIdx.x) * REEX_SAGE_TC_TILE;
    const int t0 = int(blockIdx.y) * REEX_SAGE_TC_TILE;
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
        const int cap_nk,
        const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2, const size_t dst_nb3) {
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int q0 = int(blockIdx.x) * REEX_SAGE_TC_BM;
    const int t0 = int(blockIdx.y) * REEX_SAGE_TC_BN;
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
        k->ne[1] <= REEX_SAGE_MAX_K &&
        q->ne[2] % k->ne[2] == 0 &&
        dst->ne[0] == k->ne[1] && dst->ne[1] == q->ne[1];
}

static bool reex_sage_v_fa_layout(const ggml_tensor * v) {
    return v != nullptr && v->nb[1] > v->nb[2];
}

// One INT8 sidecar per distinct K/V cache pointer. 9B/35B full-attn layers
// stay well under this; overflow evicts slot 0.
constexpr int REEX_SAGE_FULL_SLOTS = 48;

struct reex_sage_full_slot {
    const void * v_ptr = nullptr;
    int dv = 0;
    int n_kv = 0;
    int batch = 0;
    int cap_nk = 0;
    int packed_nk = 0;
    int p_block = 0;
    int8_t * v8 = nullptr;
    float * v_scale = nullptr;
};

struct reex_sage_k_slot {
    const void * k_ptr = nullptr;
    int d = 0;
    int n_kv = 0;
    int batch = 0;
    int cap_nk = 0;
    int packed_nk = 0;
    int8_t * k8 = nullptr;
    float * k_scale = nullptr;
    float * k_mean = nullptr;
    int * k_count = nullptr;
};

static reex_sage_full_slot g_reex_sage_full_slots[REEX_SAGE_FULL_SLOTS];
static reex_sage_k_slot g_reex_sage_k_slots[REEX_SAGE_FULL_SLOTS];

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
    (void) nk;
    return REEX_SAGE_MAX_K;
}

static void reex_sage_full_slot_release(reex_sage_full_slot & slot) {
    cudaFree(slot.v8);
    cudaFree(slot.v_scale);
    slot = {};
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
    cudaFree(slot.k8);
    cudaFree(slot.k_scale);
    cudaFree(slot.k_mean);
    cudaFree(slot.k_count);
    slot = {};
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

static reex_sage_k_slot & reex_sage_k_slot_for(const void * k_ptr) {
    for (int i = 0; i < REEX_SAGE_FULL_SLOTS; ++i) {
        if (g_reex_sage_k_slots[i].k_ptr == k_ptr) {
            return g_reex_sage_k_slots[i];
        }
    }
    for (int i = 0; i < REEX_SAGE_FULL_SLOTS; ++i) {
        if (g_reex_sage_k_slots[i].k_ptr == nullptr) {
            return g_reex_sage_k_slots[i];
        }
    }
    reex_sage_k_slot_release(g_reex_sage_k_slots[0]);
    return g_reex_sage_k_slots[0];
}

static reex_sage_full_slot & reex_sage_full_slot_for(const void * v_ptr) {
    for (int i = 0; i < REEX_SAGE_FULL_SLOTS; ++i) {
        if (g_reex_sage_full_slots[i].v_ptr == v_ptr) {
            return g_reex_sage_full_slots[i];
        }
    }
    for (int i = 0; i < REEX_SAGE_FULL_SLOTS; ++i) {
        if (g_reex_sage_full_slots[i].v_ptr == nullptr) {
            return g_reex_sage_full_slots[i];
        }
    }
    reex_sage_full_slot_release(g_reex_sage_full_slots[0]);
    return g_reex_sage_full_slots[0];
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
    const bool fa = reex_sage_v_fa_layout(v);
    const int nk = fa ? int(v->ne[1]) : int(v->ne[0]);
    const int dv = fa ? int(v->ne[0]) : int(v->ne[1]);
    return nk == int(p->ne[0]) && dv == int(dst->ne[0]) &&
        nk <= REEX_SAGE_MAX_K && dv <= REEX_SAGE_MAX_D;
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

    const int wave_ks = reex_sage_pv_ktile_wave_ks(n_ksplit, n_batch, n_head, NQ, DV);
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
        if (!reex_sage_full_qk_ok(src0, src1, dst)) {
            return false;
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
        static bool logged = false;
        if (reex_sage_trace_enabled() && !logged) {
            logged = true;
            fprintf(stderr, "reex_sage_full_qk: A8W8 INT32 %s D=%d NQ=%d NK=%d heads=%d scale=%.6f (official softmax)\n",
                    use_tc ? "wmma-packed+k-sidecar" : "dp4a", D, NQ, NK, n_head, q_scale_input);
        }
        if (use_tc) {
            const int cap_need = reex_sage_next_cap(NK);
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
            reex_sage_k_slot & kslot = reex_sage_k_slot_for(src0->data);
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
                if (capture != cudaStreamCaptureStatusActive) {
                    reex_sage_k_slot_ensure(kslot, cap_need, D, n_kv_head, n_batch);
                    kslot.k_ptr = src0->data;
                }
                cap_nk = kslot.cap_nk;
                k8_ptr = kslot.k8;
                ksc_ptr = kslot.k_scale;
                t_off = (NK < kslot.packed_nk || NK == kslot.packed_nk)
                    ? 0
                    : kslot.packed_nk;
            }

            ggml_cuda_pool_alloc<float> mean_alloc(ctx.pool(), use_slot ? 1 : size_t(n_kv_head) * n_batch * D);
            float * mean_ptr = use_slot ? kslot.k_mean : mean_alloc.get();
            int * count_ptr = use_slot ? kslot.k_count : nullptr;
            const int mean_old = t_off;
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
                kslot.packed_nk = NK;
            }
            {
                reex_sage_ev ev(ctx.stream());
                if (NQ >= REEX_SAGE_TC_BM && NK >= REEX_SAGE_TC_BN) {
                    const dim3 grid(
                        (unsigned) ((NQ + REEX_SAGE_TC_BM - 1) / REEX_SAGE_TC_BM),
                        (unsigned) ((NK + REEX_SAGE_TC_BN - 1) / REEX_SAGE_TC_BN),
                        (unsigned) (n_head * n_batch));
                    reex_sage_full_qk_tc64_kernel<<<grid, REEX_SAGE_TC_THREADS, 0, ctx.stream()>>>(
                        q8_alloc.get(), k8_ptr, qsc_alloc.get(), ksc_ptr, qdm_alloc.get(),
                        (float *) dst->data, D, NK, NQ, gqa, n_head, n_kv_head, cap_nk,
                        dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
                } else {
                    const dim3 grid(
                        (unsigned) ((NQ + REEX_SAGE_TC_TILE - 1) / REEX_SAGE_TC_TILE),
                        (unsigned) ((NK + REEX_SAGE_TC_TILE - 1) / REEX_SAGE_TC_TILE),
                        (unsigned) (n_head * n_batch));
                    reex_sage_full_qk_tc_kernel<<<grid, 32, 0, ctx.stream()>>>(
                        q8_alloc.get(), k8_ptr, qsc_alloc.get(), ksc_ptr, qdm_alloc.get(),
                        (float *) dst->data, D, NK, NQ, gqa, n_head, n_kv_head, cap_nk,
                        dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
                }
                g_reex_sage_time.qk_ms += ev.stop();
            }
            g_reex_sage_time.qk_n += 1;
            if (reex_sage_time_enabled() && (g_reex_sage_time.qk_n % 16) == 0) {
                reex_sage_time_dump();
            }
        } else {
            const dim3 grid((unsigned) NQ, (unsigned) n_head, (unsigned) n_batch);
            reex_sage_full_qk_kernel<<<grid, 256, 0, ctx.stream()>>>(
                (const char *) src0->data, (const char *) src1->data, (float *) dst->data,
                mask_ptr, mask_type, mask_nb0, mask_nb1, n_q_mask,
                src0->type, q_scale_input, D, NK, NQ, gqa,
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (tag == REEX_SAGE_MM_TAG_PV) {
        if (!reex_sage_full_pv_ok(src0, src1, dst)) {
            return false;
        }
        const int v_fa_layout = reex_sage_v_fa_layout(src0) ? 1 : 0;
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
        static bool logged = false;
        if (reex_sage_trace_enabled() && !logged) {
            logged = true;
            fprintf(stderr, "reex_sage_full_pv: A8W8 INT32 %s pblock=%d DV=%d NQ=%d NK=%d heads=%d v_layout=%s type=%s ne=[%lld,%lld,%lld] nb1=%zu nb2=%zu (official softmax)\n",
                    use_tc ? "wmma-packed+v-sidecar" : "dp4a", p_block, DV, NQ, NK, n_head,
                    v_fa_layout ? "fa" : "trans", ggml_type_name(src0->type),
                    (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2],
                    src0->nb[1], src0->nb[2]);
        }
        if (use_tc) {
            const int n_blocks_nk = (NK + p_block - 1) / p_block;
            const int cap_need = reex_sage_next_cap(NK);
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
            reex_sage_full_slot & slot = reex_sage_full_slot_for(src0->data);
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
                if (capture != cudaStreamCaptureStatusActive) {
                    reex_sage_full_slot_ensure(slot, cap_need, DV, n_kv_head, n_batch, p_block);
                    slot.v_ptr = src0->data;
                }
                cap_nk = slot.cap_nk;
                n_blocks = cap_nk / p_block;
                v8_ptr = slot.v8;
                vsc_ptr = slot.v_scale;
                if (NK < slot.packed_nk || NK == slot.packed_nk) {
                    t_off = 0;
                } else {
                    t_off = (slot.packed_nk / p_block) * p_block;
                }
            }

            {
                reex_sage_ev ev(ctx.stream());
                reex_sage_launch_v_pack(
                    ctx, src0, mask_ptr, mask_type, mask_nb0, mask_nb1, n_q_mask,
                    vsc_ptr, v8_ptr, v_fa_layout, DV, NK, cap_nk, n_blocks, t_off, n_kv_head, n_batch, p_block);
                g_reex_sage_time.pack_v_ms += ev.stop();
            }
            if (use_slot) {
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
            reex_sage_full_pv_kernel<<<grid, 256, 0, ctx.stream()>>>(
                (const char *) src0->data, (const char *) src1->data, (float *) dst->data,
                mask_ptr, mask_type, mask_nb0, mask_nb1, n_q_mask,
                src0->type, v_fa_layout, DV, NK, NQ, gqa, p_block,
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
        }
        CUDA_CHECK(cudaGetLastError());
        if (reex_sage_time_enabled() && (g_reex_sage_time.pv_n % 8) == 0) {
            reex_sage_time_dump();
        }
        return true;
    }
    return false;
}
