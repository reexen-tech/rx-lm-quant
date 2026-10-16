#include "reex_sage_fused_prefill.cuh"
#include "reex_sage_quant.cuh"
#include "reex_sage_registry.cuh"

#include <mma.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int REEX_SAGE_MAX_D = 256;
constexpr int REEX_SAGE_VISION_MAX_K = 16384;
constexpr int REEX_SAGE_TC_TILE = 16;
constexpr int REEX_SAGE_TC_BM = 64;
constexpr int REEX_SAGE_TC_BN = 64;
constexpr int REEX_SAGE_TC_THREADS = 128;
// Split-K group. Prefill walks the full KV length in these groups; the
// group size is not a context cap.
constexpr int REEX_SAGE_K_SPLIT = 4096;
constexpr float REEX_SAGE_NEG = -1.0e30f;

static __device__ __forceinline__ size_t reex_sage_head_row(
        const int batch, const int head, const int n_head, const int n_rows, const int row) {
    return (size_t(batch) * n_head + head) * n_rows + row;
}

static __device__ __forceinline__ float reex_sage_mask_val(
        const char * mask_data, const ggml_type mask_type,
        const size_t mask_nb0, const size_t mask_nb1,
        const int t, const int q_idx) {
    if (mask_data == nullptr) {
        return 0.0f;
    }
    const char * ptr = mask_data + t * mask_nb0 + q_idx * mask_nb1;
    return (mask_type == GGML_TYPE_F16)
        ? __half2float(reinterpret_cast<const half *>(ptr)[0])
        : *reinterpret_cast<const float *>(ptr);
}

__global__ void reex_sage_prefill_k_mean_kernel(
        const char * k_data, float * mean_out, int * count_out,
        const char * mask_data, const ggml_type mask_type,
        const size_t mask_nb0, const size_t mask_nb1, const int n_q_mask,
        const ggml_type k_type, const int D, const int NK, const int old_nk, const int n_kv_head,
        const size_t k_nb0, const size_t k_nb1, const size_t k_nb2, const size_t k_nb3) {
    const int tid = int(threadIdx.x);
    const int kv_head = int(blockIdx.x);
    const int batch = int(blockIdx.y);
    const char * k_ptr = k_data + batch * k_nb3 + kv_head * k_nb2;
    const int head_i = batch * n_kv_head + kv_head;
    float * mean = mean_out + size_t(head_i) * D;
    const int n_old = (old_nk > 0 && count_out != nullptr) ? count_out[head_i] : 0;
    int n_new = 0;
    for (int t = old_nk; t < NK; ++t) {
        if (reex_sage_kv_stat_kept(mask_data, mask_type, mask_nb0, mask_nb1, n_q_mask, t)) {
            n_new += 1;
        }
    }
    const int n_all = n_old + n_new;
    for (int d = tid; d < D; d += int(blockDim.x)) {
        float sum = (n_old > 0) ? mean[d] * float(n_old) : 0.0f;
        for (int t = old_nk; t < NK; ++t) {
            if (!reex_sage_kv_stat_kept(mask_data, mask_type, mask_nb0, mask_nb1, n_q_mask, t)) {
                continue;
            }
            sum += reex_sage_load_channel(k_ptr, k_type, k_nb0, k_nb1, t, d);
        }
        mean[d] = n_all > 0 ? sum / float(n_all) : 0.0f;
    }
    if (tid == 0 && count_out != nullptr) {
        count_out[head_i] = n_all;
    }
}

__global__ void reex_sage_prefill_pack_q_kernel(
        const char * q_data, const float * k_mean, int8_t * q8, float * q_scale, float * q_dot_mean,
        const float scale, const int D, const int NQ, const int n_head, const int GQA, const int n_kv_head,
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
        q[d] = *reinterpret_cast<const float *>(q_ptr + d * q_nb0) * scale;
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

__global__ void reex_sage_prefill_pack_k_kernel(
        const char * k_data, int8_t * k8, float * k_scale,
        const ggml_type k_type, const int D, const int NK, const int cap_nk, const int t_off, const int n_kv_head,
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
        kw[d] = reex_sage_load_channel(k_ptr, k_type, k_nb0, k_nb1, t, d);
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

__global__ void reex_sage_prefill_v_scale_kernel(
        const char * v_data, float * scale_out,
        const char * mask_data, const ggml_type mask_type,
        const size_t mask_nb0, const size_t mask_nb1, const int n_q_mask,
        const ggml_type v_type, const int DV, const int NK, const int n_kv_head,
        const int n_blocks, const int blk0, const int p_block,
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
            amax = fmaxf(amax, fabsf(reex_sage_load_channel(v_ptr, v_type, v_nb0, v_nb1, t, c)));
        }
        scale[c] = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
    }
}

__global__ void reex_sage_prefill_pack_v_kernel(
        const char * v_data, const float * v_scale, int8_t * v8,
        const ggml_type v_type, const int DV, const int NK, const int cap_nk, const int n_kv_head, const int n_blocks,
        const int t_off, const int p_block,
        const size_t v_nb0, const size_t v_nb1, const size_t v_nb2, const size_t v_nb3) {
    const int tid = int(threadIdx.x);
    const int t = int(blockIdx.x) + t_off;
    const int kv_head = int(blockIdx.y);
    const int batch = int(blockIdx.z);
    if (t >= NK) {
        return;
    }
    const int blk = t / p_block;
    const float * vs = v_scale + (size_t(batch) * n_kv_head + kv_head) * n_blocks * DV + size_t(blk) * DV;
    const char * v_ptr = v_data + batch * v_nb3 + kv_head * v_nb2;
    int8_t * out = v8 + reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t) * DV;
    for (int c = tid; c < DV; c += int(blockDim.x)) {
        out[c] = reex_sage_quant_s8(reex_sage_load_channel(v_ptr, v_type, v_nb0, v_nb1, t, c), vs[c]);
    }
}

// One block: Q tile (64) x one head x one batch. Online softmax, no full S/P.
__global__ void reex_sage_fused_prefill_kernel(
        const int8_t * q8, const float * q_scale, const float * q_dot_mean,
        const int8_t * k8, const float * k_scale,
        const int8_t * v8, const float * v_scale,
        const char * mask_data, const ggml_type mask_type,
        const float * sinks, float * dst_data,
        const int D, const int DV, const int NK, const int NQ, const int cap_nk,
        const int GQA, const int n_head, const int n_kv_head, const int n_v_blocks, const int p_block,
        const int n_ksplit,
        float * part_o, float * part_m, float * part_l,
        const size_t mask_nb0, const size_t mask_nb1,
        const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2, const size_t dst_nb3) {
    extern __shared__ char smem[];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int q0 = int(blockIdx.x) * REEX_SAGE_TC_BM;
    const int k_split = int(blockIdx.y);
    const int hb = int(blockIdx.z);
    const int head = hb % n_head;
    const int batch = hb / n_head;
    const int t_lo = k_split * REEX_SAGE_K_SPLIT;
    const int t_hi = t_lo + REEX_SAGE_K_SPLIT < NK ? t_lo + REEX_SAGE_K_SPLIT : NK;
    if (q0 >= NQ || t_lo >= NK) {
        return;
    }

    const int kv_head = head / GQA;
    float * O = reinterpret_cast<float *>(smem);
    float * S = O + REEX_SAGE_TC_BM * DV;
    int32_t * acc = reinterpret_cast<int32_t *>(S + REEX_SAGE_TC_BM * REEX_SAGE_TC_BN);
    int8_t * qs8 = reinterpret_cast<int8_t *>(acc + REEX_SAGE_TC_BM * REEX_SAGE_TC_BN);
    int8_t * ks8 = qs8 + REEX_SAGE_TC_BM * REEX_SAGE_TC_BN;
    int8_t * p8 = ks8 + REEX_SAGE_TC_BN * REEX_SAGE_TC_BN;
    int8_t * vs8 = p8 + REEX_SAGE_TC_BM * REEX_SAGE_TC_TILE;
    float * m = reinterpret_cast<float *>(vs8 + REEX_SAGE_TC_TILE * REEX_SAGE_TC_BN);
    float * l = m + REEX_SAGE_TC_BM;
    float * qsc = l + REEX_SAGE_TC_BM;
    float * ksc = qsc + REEX_SAGE_TC_BM;
    float * psc = ksc + REEX_SAGE_TC_BN;
    float * vsc = psc + REEX_SAGE_TC_BM;
    float * alpha = vsc + REEX_SAGE_TC_BN;

    for (int i = tid; i < REEX_SAGE_TC_BM * DV; i += REEX_SAGE_TC_THREADS) {
        O[i] = 0.0f;
    }
    for (int qi = tid; qi < REEX_SAGE_TC_BM; qi += REEX_SAGE_TC_THREADS) {
        const int q_idx = q0 + qi;
        m[qi] = REEX_SAGE_NEG;
        l[qi] = 0.0f;
        qsc[qi] = (q_idx < NQ)
            ? q_scale[reex_sage_head_row(batch, head, n_head, NQ, q_idx)]
            : REEX_SAGE_F32_TINY;
    }
    __syncthreads();

    for (int t0 = t_lo; t0 < t_hi; t0 += REEX_SAGE_TC_BN) {
        for (int i = tid; i < REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
            const int t = t0 + i;
            ksc[i] = (t < NK)
                ? k_scale[reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t)]
                : REEX_SAGE_F32_TINY;
        }
        for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
            acc[i] = 0;
        }
        __syncthreads();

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
                    qs8[qi * REEX_SAGE_TC_BN + d] = (q_idx < NQ && d0 + d < D)
                        ? q8[reex_sage_head_row(batch, head, n_head, NQ, q_idx) * D + d0 + d]
                        : int8_t(0);
                }
                for (int i = tid; i < REEX_SAGE_TC_BN * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
                    const int ki = i / REEX_SAGE_TC_BN;
                    const int d = i % REEX_SAGE_TC_BN;
                    const int t = t0 + ki;
                    ks8[ki * REEX_SAGE_TC_BN + d] = (t < NK && d0 + d < D)
                        ? k8[reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t) * D + d0 + d]
                        : int8_t(0);
                }
                __syncthreads();
                for (int t = 0; t < 4; ++t) {
                    const int kj = t * REEX_SAGE_TC_TILE;
                    for (int d = 0; d < REEX_SAGE_TC_BN; d += REEX_SAGE_TC_TILE) {
                        nvcuda::wmma::load_matrix_sync(a_frag, qs8 + qi0 * REEX_SAGE_TC_BN + d, REEX_SAGE_TC_BN);
                        nvcuda::wmma::load_matrix_sync(b_frag, ks8 + kj * REEX_SAGE_TC_BN + d, REEX_SAGE_TC_BN);
                        nvcuda::wmma::mma_sync(c_frag[t], a_frag, b_frag, c_frag[t]);
                    }
                }
                __syncthreads();
            }
            for (int t = 0; t < 4; ++t) {
                nvcuda::wmma::store_matrix_sync(
                    acc + qi0 * REEX_SAGE_TC_BN + t * REEX_SAGE_TC_TILE,
                    c_frag[t], REEX_SAGE_TC_BN, nvcuda::wmma::mem_row_major);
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
                s = reex_sage_dot_i8(
                    q8 + reex_sage_head_row(batch, head, n_head, NQ, q_idx) * D,
                    k8 + reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t) * D, D);
            }
            acc[i] = s;
        }
#endif
        __syncthreads();

        for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
            const int qi = i / REEX_SAGE_TC_BN;
            const int ki = i % REEX_SAGE_TC_BN;
            const int q_idx = q0 + qi;
            const int t = t0 + ki;
            float s = REEX_SAGE_NEG;
            if (q_idx < NQ && t < NK) {
                s = float(acc[i]) * qsc[qi] * ksc[ki]
                    - q_dot_mean[reex_sage_head_row(batch, head, n_head, NQ, q_idx)];
                s += reex_sage_mask_val(mask_data, mask_type, mask_nb0, mask_nb1, t, q_idx);
                if (!(isfinite(s) && s > REEX_SAGE_NEG * 0.5f)) {
                    s = REEX_SAGE_NEG;
                }
            }
            S[i] = s;
        }
        __syncthreads();

        if (tid < REEX_SAGE_TC_BM) {
            float rowmax = REEX_SAGE_NEG;
            for (int ki = 0; ki < REEX_SAGE_TC_BN; ++ki) {
                rowmax = fmaxf(rowmax, S[tid * REEX_SAGE_TC_BN + ki]);
            }
            const float m_new = fmaxf(m[tid], rowmax);
            const float a = expf(m[tid] - m_new);
            alpha[tid] = a;
            l[tid] = l[tid] * a;
            m[tid] = m_new;
            float rowsum = 0.0f;
            for (int ki = 0; ki < REEX_SAGE_TC_BN; ++ki) {
                const float s = S[tid * REEX_SAGE_TC_BN + ki];
                const float p = (s <= REEX_SAGE_NEG * 0.5f) ? 0.0f : expf(s - m_new);
                S[tid * REEX_SAGE_TC_BN + ki] = p;
                rowsum += p;
            }
            l[tid] += rowsum;
        }
        __syncthreads();
        for (int i = tid; i < REEX_SAGE_TC_BM * DV; i += REEX_SAGE_TC_THREADS) {
            O[i] *= alpha[i / DV];
        }
        __syncthreads();

        for (int t_base = t0; t_base < t0 + REEX_SAGE_TC_BN && t_base < t_hi; t_base += REEX_SAGE_TC_TILE) {
            const int t_lim = t_base + REEX_SAGE_TC_TILE < t_hi ? t_base + REEX_SAGE_TC_TILE : t_hi;
            const int blk = t_base / p_block;
            if (tid < REEX_SAGE_TC_BM) {
                const int grp = (t_base / p_block) * p_block;
                const int ki0 = (grp > t0 ? grp : t0) - t0;
                int ki1 = grp + p_block;
                if (ki1 > t0 + REEX_SAGE_TC_BN) {
                    ki1 = t0 + REEX_SAGE_TC_BN;
                }
                if (ki1 > NK) {
                    ki1 = NK;
                }
                ki1 -= t0;
                float amax = 0.0f;
                for (int ki = ki0; ki < ki1; ++ki) {
                    amax = fmaxf(amax, S[tid * REEX_SAGE_TC_BN + ki]);
                }
                psc[tid] = fmaxf(amax / 127.0f, REEX_SAGE_F32_TINY);
            }
            __syncthreads();
            for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_TILE; i += REEX_SAGE_TC_THREADS) {
                const int qi = i / REEX_SAGE_TC_TILE;
                const int ki = i % REEX_SAGE_TC_TILE;
                const int t = t_base + ki;
                p8[i] = (t < t_lim)
                    ? reex_sage_quant_u7(S[qi * REEX_SAGE_TC_BN + (t_base - t0) + ki], psc[qi])
                    : int8_t(0);
            }

            for (int c0 = 0; c0 < DV; c0 += REEX_SAGE_TC_BN) {
                for (int ci = tid; ci < REEX_SAGE_TC_BN; ci += REEX_SAGE_TC_THREADS) {
                    const int c = c0 + ci;
                    vsc[ci] = (c < DV && blk < n_v_blocks)
                        ? v_scale[(size_t(batch) * n_kv_head + kv_head) * n_v_blocks * DV + size_t(blk) * DV + c]
                        : REEX_SAGE_F32_TINY;
                }
                for (int i = tid; i < REEX_SAGE_TC_TILE * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
                    const int ki = i / REEX_SAGE_TC_BN;
                    const int ci = i % REEX_SAGE_TC_BN;
                    const int t = t_base + ki;
                    const int c = c0 + ci;
                    const int8_t * vrow = (t < t_lim)
                        ? v8 + reex_sage_head_row(batch, kv_head, n_kv_head, cap_nk, t) * DV
                        : nullptr;
                    vs8[i] = (vrow != nullptr && c < DV) ? vrow[c] : int8_t(0);
                }
                __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, int8_t, nvcuda::wmma::row_major> a_frag;
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, int8_t, nvcuda::wmma::row_major> b_frag;
                    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, int32_t> c_frag;
                    const int qi0 = warp * REEX_SAGE_TC_TILE;
                    nvcuda::wmma::load_matrix_sync(a_frag, p8 + qi0 * REEX_SAGE_TC_TILE, REEX_SAGE_TC_TILE);
                    for (int cj = 0; cj < REEX_SAGE_TC_BN; cj += REEX_SAGE_TC_TILE) {
                        nvcuda::wmma::fill_fragment(c_frag, 0);
                        nvcuda::wmma::load_matrix_sync(b_frag, vs8 + cj, REEX_SAGE_TC_BN);
                        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                        nvcuda::wmma::store_matrix_sync(
                            acc + qi0 * REEX_SAGE_TC_BN + cj, c_frag, REEX_SAGE_TC_BN, nvcuda::wmma::mem_row_major);
                    }
                }
#else
                for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
                    const int qi = i / REEX_SAGE_TC_BN;
                    const int ci = i % REEX_SAGE_TC_BN;
                    int32_t s = 0;
                    for (int k = 0; k < REEX_SAGE_TC_TILE; ++k) {
                        s += int32_t(p8[qi * REEX_SAGE_TC_TILE + k]) * int32_t(vs8[k * REEX_SAGE_TC_BN + ci]);
                    }
                    acc[i] = s;
                }
#endif
                __syncthreads();
                for (int i = tid; i < REEX_SAGE_TC_BM * REEX_SAGE_TC_BN; i += REEX_SAGE_TC_THREADS) {
                    const int qi = i / REEX_SAGE_TC_BN;
                    const int ci = i % REEX_SAGE_TC_BN;
                    const int c = c0 + ci;
                    if (c < DV) {
                        O[qi * DV + c] += float(acc[i]) * psc[qi] * vsc[ci];
                    }
                }
                __syncthreads();
            }
        }
    }

    if (n_ksplit > 1) {
        __syncthreads();
        const size_t part =
            (((size_t(batch) * n_head + head) * gridDim.x + blockIdx.x) * n_ksplit + k_split) *
            REEX_SAGE_TC_BM;
        for (int qi = tid; qi < REEX_SAGE_TC_BM; qi += REEX_SAGE_TC_THREADS) {
            if (l[qi] <= 0.0f) {
                m[qi] = REEX_SAGE_NEG;
            }
            part_m[part + qi] = m[qi];
            part_l[part + qi] = l[qi];
        }
        for (int i = tid; i < REEX_SAGE_TC_BM * DV; i += REEX_SAGE_TC_THREADS) {
            part_o[part * DV + i] = O[i];
        }
        return;
    }

    if (tid < REEX_SAGE_TC_BM) {
        float denom = l[tid];
        if (sinks != nullptr) {
            const float sink = sinks[head];
            const float m_new = fmaxf(m[tid], sink);
            const float a = expf(m[tid] - m_new);
            for (int c = 0; c < DV; ++c) {
                O[tid * DV + c] *= a;
            }
            denom = denom * a + expf(sink - m_new);
        }
        const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
        l[tid] = inv;
    }
    __syncthreads();

    for (int i = tid; i < REEX_SAGE_TC_BM * DV; i += REEX_SAGE_TC_THREADS) {
        const int qi = i / DV;
        const int c = i % DV;
        const int q_idx = q0 + qi;
        if (q_idx < NQ) {
            // FA dest is {DV, n_head, n_q, n_batch} = permute(Q, 0,2,1,3).
            char * out = reinterpret_cast<char *>(dst_data) + batch * dst_nb3 + q_idx * dst_nb2 + head * dst_nb1 + c * dst_nb0;
            *reinterpret_cast<float *>(out) = O[qi * DV + c] * l[qi];
        }
    }
}

__global__ void reex_sage_prefill_combine_kernel(
        const float * part_o, const float * part_m, const float * part_l,
        const float * sinks, float * dst_data,
        const int DV, const int NQ, const int n_head, const int n_ksplit,
        const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2, const size_t dst_nb3) {
    const int tid = int(threadIdx.x);
    const int q0 = int(blockIdx.x) * REEX_SAGE_TC_BM;
    const int hb = int(blockIdx.z);
    const int head = hb % n_head;
    const int batch = hb / n_head;
    if (q0 >= NQ) {
        return;
    }
    for (int i = tid; i < REEX_SAGE_TC_BM * DV; i += int(blockDim.x)) {
        const int qi = i / DV;
        const int c = i % DV;
        const int q_idx = q0 + qi;
        if (q_idx >= NQ) {
            continue;
        }
        float m = REEX_SAGE_NEG;
        float lsum = 0.0f;
        float o = 0.0f;
        for (int ks = 0; ks < n_ksplit; ++ks) {
            const size_t part =
                (((size_t(batch) * n_head + head) * gridDim.x + blockIdx.x) * n_ksplit + ks) *
                REEX_SAGE_TC_BM;
            const float m2 = part_m[part + qi];
            const float l2 = part_l[part + qi];
            if (l2 <= 0.0f && m2 <= REEX_SAGE_NEG * 0.5f) {
                continue;
            }
            const float o2 = part_o[part * DV + qi * DV + c];
            const float m_new = fmaxf(m, m2);
            const float a1 = expf(m - m_new);
            const float a2 = expf(m2 - m_new);
            o = o * a1 + o2 * a2;
            lsum = lsum * a1 + l2 * a2;
            m = m_new;
        }
        if (sinks != nullptr) {
            const float sink = sinks[head];
            const float m_new = fmaxf(m, sink);
            const float a = expf(m - m_new);
            o *= a;
            lsum = lsum * a + expf(sink - m_new);
        }
        char * out = reinterpret_cast<char *>(dst_data) + batch * dst_nb3 + q_idx * dst_nb2 + head * dst_nb1 + c * dst_nb0;
        *reinterpret_cast<float *>(out) = lsum > 0.0f ? o / lsum : 0.0f;
    }
}

// Fingerprint of a packed prefix. Four channels per token, K and V both mixed in.
__global__ void reex_sage_prefill_prefix_hash(
        const char * data, unsigned long long * out,
        const ggml_type type, const int dim, const int n_tok, const unsigned long long salt,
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
    unsigned long long h = 1469598103934665603ull ^ salt;
    for (int t = (int) threadIdx.x; t < n_tok; t += (int) blockDim.x) {
        for (int k = 0; k < 4; ++k) {
            const int c = cs[k];
            const float v = reex_sage_load_channel(ptr, type, nb0, nb1, t, c);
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
        atomicXor(out, buf[0] ^ (salt * 0x9e3779b97f4a7c15ull * (unsigned long long) (kv_head + 1 + batch * 17)));
    }
}

using reex_sage_prefill_slot = reex_sage_reg_slot;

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

static void reex_sage_prefill_slot_release(reex_sage_prefill_slot & slot) {
    reex_sage_reg_release(slot);
}

static void reex_sage_prefill_hash_prepare(reex_sage_prefill_slot & slot) {
    if (slot.d_hash == nullptr) {
        CUDA_CHECK(cudaMalloc(&slot.d_hash, sizeof(unsigned long long)));
    }
    if (slot.h_hash == nullptr) {
        CUDA_CHECK(cudaHostAlloc((void **) &slot.h_hash, sizeof(unsigned long long), cudaHostAllocPortable));
    }
    if (slot.hash_ev == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&slot.hash_ev, cudaEventDisableTiming));
    }
}

static unsigned long long reex_sage_prefill_hash_collect(reex_sage_prefill_slot & slot) {
    if (!slot.hash_pending) {
        return 0;
    }
    CUDA_CHECK(cudaEventSynchronize(slot.hash_ev));
    slot.hash_pending = false;
    return *slot.h_hash;
}

static void reex_sage_prefill_hash_queue(
        cudaStream_t stream, reex_sage_prefill_slot & slot,
        const char * k_data, const ggml_type k_type, const int D,
        const char * v_data, const ggml_type v_type, const int DV,
        const int n_tok, const int n_kv_head, const int n_batch,
        const size_t k_nb0, const size_t k_nb1, const size_t k_nb2, const size_t k_nb3,
        const size_t v_nb0, const size_t v_nb1, const size_t v_nb2, const size_t v_nb3) {
    CUDA_CHECK(cudaMemsetAsync(slot.d_hash, 0, sizeof(unsigned long long), stream));
    reex_sage_prefill_prefix_hash<<<dim3((unsigned) n_kv_head, (unsigned) n_batch), 128, 0, stream>>>(
        k_data, slot.d_hash, k_type, D, n_tok, 0x10001ull,
        k_nb0, k_nb1, k_nb2, k_nb3);
    reex_sage_prefill_prefix_hash<<<dim3((unsigned) n_kv_head, (unsigned) n_batch), 128, 0, stream>>>(
        v_data, slot.d_hash, v_type, DV, n_tok, 0x20002ull,
        v_nb0, v_nb1, v_nb2, v_nb3);
    CUDA_CHECK(cudaMemcpyAsync(slot.h_hash, slot.d_hash, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(slot.hash_ev, stream));
    slot.hash_pending = true;
}

static void reex_sage_prefill_slot_ensure(
        reex_sage_prefill_slot & slot,
        const int cap_nk, const int D, const int DV, const int n_kv, const int batch, const int p_block) {
    const int n_v_blocks_cap = (cap_nk + p_block - 1) / p_block;
    if (slot.k8 != nullptr && slot.cap_nk >= cap_nk && slot.d == D && slot.dv == DV &&
        slot.n_kv == n_kv && slot.batch == batch && slot.p_block == p_block) {
        return;
    }
    reex_sage_prefill_slot_release(slot);
    const size_t heads = size_t(n_kv) * batch;
    CUDA_CHECK(cudaMalloc(&slot.k8, heads * cap_nk * D));
    CUDA_CHECK(cudaMalloc(&slot.k_scale, heads * cap_nk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&slot.k_mean, heads * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&slot.k_count, heads * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&slot.v8, heads * cap_nk * DV));
    CUDA_CHECK(cudaMalloc(&slot.v_scale, heads * n_v_blocks_cap * DV * sizeof(float)));
    CUDA_CHECK(cudaMemset(slot.k_count, 0, heads * sizeof(int)));
    slot.cap_nk = cap_nk;
    slot.d = D;
    slot.dv = DV;
    slot.n_kv = n_kv;
    slot.batch = batch;
    slot.p_block = p_block;
    slot.packed_nk = 0;
}

static reex_sage_prefill_slot & reex_sage_prefill_slot_for(const void * k_ptr, int layer) {
    return reex_sage_reg_acquire(REEX_SAGE_SLOT_PREFILL, k_ptr, layer);
}

static size_t reex_sage_prefill_smem(const int dv) {
    const size_t o = size_t(REEX_SAGE_TC_BM) * dv * sizeof(float);
    const size_t s = size_t(REEX_SAGE_TC_BM) * REEX_SAGE_TC_BN * sizeof(float);
    const size_t acc = size_t(REEX_SAGE_TC_BM) * REEX_SAGE_TC_BN * sizeof(int32_t);
    const size_t qs = size_t(REEX_SAGE_TC_BM) * REEX_SAGE_TC_BN;
    const size_t ks = size_t(REEX_SAGE_TC_BN) * REEX_SAGE_TC_BN;
    const size_t p8 = size_t(REEX_SAGE_TC_BM) * REEX_SAGE_TC_TILE;
    const size_t vs = size_t(REEX_SAGE_TC_TILE) * REEX_SAGE_TC_BN;
    const size_t scalars = size_t(REEX_SAGE_TC_BM) * 5 * sizeof(float) + size_t(REEX_SAGE_TC_BN) * 2 * sizeof(float);
    return o + s + acc + qs + ks + p8 + vs + scalars + 256;
}

#ifdef REEX_SAGE_VISION
struct reex_sage_vision_workspace {
    size_t q8 = 0;
    size_t q_scale = 0;
    size_t q_dot_mean = 0;
    size_t k8 = 0;
    size_t k_scale = 0;
    size_t k_mean = 0;
    size_t v8 = 0;
    size_t v_scale = 0;
    size_t part_o = 0;
    size_t part_m = 0;
    size_t part_l = 0;
    size_t end = 0;
};

static reex_sage_vision_workspace reex_sage_vision_workspace_layout(const ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const size_t D = size_t(q->ne[0]);
    const size_t DV = size_t(v->ne[0]);
    const size_t NQ = size_t(q->ne[1]);
    const size_t NK = size_t(k->ne[1]);
    const size_t n_head = size_t(q->ne[2]);
    const size_t n_kv_head = size_t(k->ne[2]);
    const size_t n_batch = size_t(q->ne[3]);
    const size_t p_block = size_t(reex_sage_p_block());
    const size_t n_v_blocks = (NK + p_block - 1) / p_block;
    const size_t n_q_tiles = (NQ + REEX_SAGE_TC_BM - 1) / REEX_SAGE_TC_BM;
    const size_t n_ksplit = (NK + REEX_SAGE_K_SPLIT - 1) / REEX_SAGE_K_SPLIT;
    const size_t heads_q = n_batch * n_head;
    const size_t heads_kv = n_batch * n_kv_head;

    reex_sage_vision_workspace ws;
    size_t cursor = ggml_nbytes(dst);
    const auto take = [&cursor](size_t bytes) {
        cursor = GGML_PAD(cursor, 128);
        const size_t offset = cursor;
        cursor += bytes;
        return offset;
    };
    ws.q8 = take(heads_q * NQ * D);
    ws.q_scale = take(heads_q * NQ * sizeof(float));
    ws.q_dot_mean = take(heads_q * NQ * sizeof(float));
    ws.k8 = take(heads_kv * NK * D);
    ws.k_scale = take(heads_kv * NK * sizeof(float));
    ws.k_mean = take(heads_kv * D * sizeof(float));
    ws.v8 = take(heads_kv * NK * DV);
    ws.v_scale = take(heads_kv * n_v_blocks * DV * sizeof(float));
    if (n_ksplit > 1) {
        const size_t n_part = heads_q * n_q_tiles * n_ksplit * REEX_SAGE_TC_BM;
        ws.part_o = take(n_part * DV * sizeof(float));
        ws.part_m = take(n_part * sizeof(float));
        ws.part_l = take(n_part * sizeof(float));
    }
    ws.end = cursor;
    return ws;
}
#endif

} // namespace

#ifdef REEX_SAGE_VISION
bool reex_sage_vision_supported(const ggml_tensor * dst) {
    if (!reex_sage_vision_compiled() || !reex_sage_vision_enabled() ||
        dst == nullptr || dst->op != GGML_OP_FLASH_ATTN_EXT ||
        !ggml_flash_attn_ext_get_reex_sage_vision(dst)) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    if (q == nullptr || k == nullptr || v == nullptr || dst->src[3] != nullptr || dst->src[4] != nullptr) {
        return false;
    }
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    const bool kv_type_supported = k->type == v->type &&
        (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_BF16);
    return q->type == GGML_TYPE_F32 && kv_type_supported &&
        dst->type == GGML_TYPE_F32 &&
        q->ne[0] == 72 && k->ne[0] == q->ne[0] && v->ne[0] == q->ne[0] &&
        q->ne[1] >= REEX_SAGE_TC_BM && q->ne[1] == k->ne[1] && q->ne[1] == v->ne[1] &&
        q->ne[1] <= REEX_SAGE_VISION_MAX_K &&
        q->ne[2] == k->ne[2] && q->ne[2] == v->ne[2] &&
        q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 &&
        q->nb[0] == ggml_type_size(q->type) &&
        k->nb[0] == ggml_type_size(k->type) && v->nb[0] == ggml_type_size(v->type) &&
        dst->ne[0] == v->ne[0] && dst->ne[1] == q->ne[2] &&
        dst->ne[2] == q->ne[1] && dst->ne[3] == q->ne[3] &&
        max_bias == 0.0f && logit_softcap == 0.0f;
}

size_t reex_sage_vision_get_alloc_size(const ggml_tensor * dst) {
    GGML_ASSERT(reex_sage_vision_supported(dst));
    return reex_sage_vision_workspace_layout(dst).end;
}

void reex_sage_vision_trace_fallback(const ggml_tensor * dst) {
    if (!reex_sage_trace_enabled() || dst == nullptr || dst->op != GGML_OP_FLASH_ATTN_EXT ||
        !ggml_flash_attn_ext_get_reex_sage_vision(dst)) {
        return;
    }
    static bool logged = false;
    if (logged) {
        return;
    }
    logged = true;
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    fprintf(stderr,
            "reex_sage_vision: fallback enabled=%d q=[%d,%d,%d,%d]/%s k=%s v=%s mask=%d sinks=%d\n",
            reex_sage_vision_enabled() ? 1 : 0,
            q ? int(q->ne[0]) : 0, q ? int(q->ne[1]) : 0,
            q ? int(q->ne[2]) : 0, q ? int(q->ne[3]) : 0,
            q ? ggml_type_name(q->type) : "null",
            k ? ggml_type_name(k->type) : "null",
            v ? ggml_type_name(v->type) : "null",
            dst->src[3] != nullptr ? 1 : 0, dst->src[4] != nullptr ? 1 : 0);
}

void reex_sage_vision(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const int D = int(q->ne[0]);
    const int DV = int(v->ne[0]);
    const int NQ = int(q->ne[1]);
    const int NK = int(k->ne[1]);
    const int n_head = int(q->ne[2]);
    const int n_batch = int(q->ne[3]);
    const int n_kv_head = int(k->ne[2]);
    const int gqa = n_head / n_kv_head;
    const int p_block = reex_sage_p_block();
    const int n_v_blocks = (NK + p_block - 1) / p_block;
    const int n_q_tiles = (NQ + REEX_SAGE_TC_BM - 1) / REEX_SAGE_TC_BM;
    const int n_ksplit = (NK + REEX_SAGE_K_SPLIT - 1) / REEX_SAGE_K_SPLIT;
    float scale = 1.0f;
    memcpy(&scale, dst->op_params, sizeof(float));

    const reex_sage_vision_workspace ws = reex_sage_vision_workspace_layout(dst);
    char * base = reinterpret_cast<char *>(dst->data);
    int8_t * q8 = reinterpret_cast<int8_t *>(base + ws.q8);
    float * q_scale = reinterpret_cast<float *>(base + ws.q_scale);
    float * q_dot_mean = reinterpret_cast<float *>(base + ws.q_dot_mean);
    int8_t * k8 = reinterpret_cast<int8_t *>(base + ws.k8);
    float * k_scale = reinterpret_cast<float *>(base + ws.k_scale);
    float * k_mean = reinterpret_cast<float *>(base + ws.k_mean);
    int8_t * v8 = reinterpret_cast<int8_t *>(base + ws.v8);
    float * v_scale = reinterpret_cast<float *>(base + ws.v_scale);
    float * part_o = n_ksplit > 1 ? reinterpret_cast<float *>(base + ws.part_o) : nullptr;
    float * part_m = n_ksplit > 1 ? reinterpret_cast<float *>(base + ws.part_m) : nullptr;
    float * part_l = n_ksplit > 1 ? reinterpret_cast<float *>(base + ws.part_l) : nullptr;

    if (reex_sage_trace_enabled()) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            fprintf(stderr,
                    "reex_sage_vision: A8W8 D=%d NQ=%d NK=%d heads=%d k=%s v=%s pblock=%d ksplit=%d scratch=%.2f MiB\n",
                    D, NQ, NK, n_head, ggml_type_name(k->type), ggml_type_name(v->type), p_block, n_ksplit,
                    double(ws.end - ggml_nbytes(dst)) / (1024.0 * 1024.0));
        }
    }

    reex_sage_prefill_k_mean_kernel<<<dim3((unsigned) n_kv_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
        (const char *) k->data, k_mean, nullptr,
        nullptr, GGML_TYPE_F16, 0, 0, NQ,
        k->type, D, NK, 0, n_kv_head, k->nb[0], k->nb[1], k->nb[2], k->nb[3]);
    reex_sage_prefill_pack_q_kernel<<<dim3((unsigned) NQ, (unsigned) n_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
        (const char *) q->data, k_mean, q8, q_scale, q_dot_mean,
        scale, D, NQ, n_head, gqa, n_kv_head, q->nb[0], q->nb[1], q->nb[2], q->nb[3]);
    reex_sage_prefill_pack_k_kernel<<<dim3((unsigned) NK, (unsigned) n_kv_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
        (const char *) k->data, k8, k_scale,
        k->type, D, NK, NK, 0, n_kv_head, k->nb[0], k->nb[1], k->nb[2], k->nb[3]);
    reex_sage_prefill_v_scale_kernel<<<dim3((unsigned) n_v_blocks, (unsigned) n_kv_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
        (const char *) v->data, v_scale,
        nullptr, GGML_TYPE_F16, 0, 0, NQ,
        v->type, DV, NK, n_kv_head, n_v_blocks, 0, p_block,
        v->nb[0], v->nb[1], v->nb[2], v->nb[3]);
    reex_sage_prefill_pack_v_kernel<<<dim3((unsigned) NK, (unsigned) n_kv_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
        (const char *) v->data, v_scale, v8,
        v->type, DV, NK, NK, n_kv_head, n_v_blocks, 0, p_block,
        v->nb[0], v->nb[1], v->nb[2], v->nb[3]);

    const size_t smem = reex_sage_prefill_smem(DV);
    CUDA_CHECK(cudaFuncSetAttribute(
        reex_sage_fused_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    reex_sage_fused_prefill_kernel<<<
        dim3((unsigned) n_q_tiles, (unsigned) n_ksplit, (unsigned) (n_head * n_batch)),
        REEX_SAGE_TC_THREADS, smem, ctx.stream()>>>(
        q8, q_scale, q_dot_mean,
        k8, k_scale,
        v8, v_scale,
        nullptr, GGML_TYPE_F16, nullptr, (float *) dst->data,
        D, DV, NK, NQ, NK, gqa, n_head, n_kv_head, n_v_blocks, p_block,
        n_ksplit, part_o, part_m, part_l,
        0, 0, dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
    if (n_ksplit > 1) {
        reex_sage_prefill_combine_kernel<<<
            dim3((unsigned) n_q_tiles, 1, (unsigned) (n_head * n_batch)), 256, 0, ctx.stream()>>>(
            part_o, part_m, part_l,
            nullptr, (float *) dst->data,
            DV, NQ, n_head, n_ksplit,
            dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif

#ifdef REEX_SAGE_A8W8
bool reex_sage_fused_prefill_required(const ggml_tensor * dst) {
    if (!reex_sage_a8w8_cuda() || dst == nullptr || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    if (q == nullptr || k == nullptr || v == nullptr ||
        k->type != GGML_TYPE_Q8_0 || v->type != GGML_TYPE_Q8_0 ||
        q->ne[1] < 64) {
        return false;
    }
    // try_fused_prefill already returned false. Q8 long prefill must not enter official FA.
    const int d = (int) q->ne[0];
    const int dv = (int) v->ne[0];
    if (d > REEX_SAGE_MAX_D || dv > REEX_SAGE_MAX_D) {
        GGML_ABORT("reex_sage: prefill head_dim D=%d DV=%d exceeds supported %d; refusing official FA fallback\n",
                   d, dv, REEX_SAGE_MAX_D);
    }
    GGML_ABORT("reex_sage: Q8 long prefill must stay on Sage; refusing official FA fallback\n");
    return false;
}

bool reex_sage_fused_prefill_supported(const ggml_tensor * dst) {
    if (!reex_sage_a8w8_cuda() || !reex_sage_fused_prefill_enabled()) {
        return false;
    }
    if (dst == nullptr || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    if (q == nullptr || k == nullptr || v == nullptr) {
        return false;
    }
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    return q->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0 &&
        q->ne[1] >= REEX_SAGE_TC_BM &&
        q->ne[0] <= REEX_SAGE_MAX_D && v->ne[0] <= REEX_SAGE_MAX_D &&
        q->ne[0] == v->ne[0] &&
        (q->ne[0] % REEX_SAGE_QK) == 0 && (v->ne[0] % REEX_SAGE_QK) == 0 &&
        k->ne[1] > 0 &&
        q->ne[2] % k->ne[2] == 0 &&
        max_bias == 0.0f && logit_softcap == 0.0f;
}

void reex_sage_fused_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (reex_sage_node_layout(dst) != REEX_SAGE_V_FA) {
        GGML_ABORT("reex_sage: fused prefill requires the graph to stamp FA V layout\n");
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const int D = int(q->ne[0]);
    const int DV = int(v->ne[0]);
    const int NQ = int(q->ne[1]);
    const int NK = int(k->ne[1]);
    const int n_head = int(q->ne[2]);
    const int n_batch = int(q->ne[3]);
    const int n_kv_head = int(k->ne[2]);
    const int gqa = n_head / n_kv_head;
    const int p_block = reex_sage_p_block();
    const int n_v_blocks = (NK + p_block - 1) / p_block;
    float scale = 1.0f;
    memcpy(&scale, dst->op_params, sizeof(float));

    const char * mask_ptr = mask ? (const char *) mask->data : nullptr;
    const ggml_type mask_type = mask ? mask->type : GGML_TYPE_F16;
    const size_t mask_nb0 = mask ? mask->nb[0] : 0;
    const size_t mask_nb1 = mask ? mask->nb[1] : 0;
    const int n_q_mask = mask ? int(mask->ne[1]) : NQ;
    const float * sink_ptr = (sinks && sinks->data) ? (const float *) sinks->data : nullptr;

    const size_t heads_q = size_t(n_head) * n_batch;
    ggml_cuda_pool_alloc<int8_t> q8_alloc(ctx.pool(), heads_q * NQ * D);
    ggml_cuda_pool_alloc<float> qsc_alloc(ctx.pool(), heads_q * NQ);
    ggml_cuda_pool_alloc<float> qdot_alloc(ctx.pool(), heads_q * NQ);

    const int cap_nk = reex_sage_next_cap(NK);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    const int sage_layer = reex_sage_node_layer(dst);
    const int sage_swa = reex_sage_node_swa(dst);
    reex_sage_prefill_slot & slot = reex_sage_prefill_slot_for(k->data, sage_layer);
    const uint64_t node_epoch = reex_sage_node_epoch(dst);
    const bool epoch_ok = node_epoch != 0 && slot.epoch == node_epoch;
    int force = (reex_sage_recompute_enabled() || !epoch_ok || n_batch > 1 || sage_swa) ? 1 : 0;
    if (force) {
        slot.packed_nk = 0;
    }
    unsigned long long saved_hash = 0;
    int saved_nk = 0;
    if (reex_sage_prefix_hash_enabled() && capture != cudaStreamCaptureStatusActive && slot.hash_pending) {
        saved_hash = reex_sage_prefill_hash_collect(slot);
        saved_nk = slot.packed_nk;
    }
    reex_sage_prefill_slot_ensure(slot, cap_nk, D, DV, n_kv_head, n_batch, p_block);
    reex_sage_reg_bind(slot, REEX_SAGE_SLOT_PREFILL, k->data, sage_layer, node_epoch);
    if (reex_sage_prefix_hash_enabled() && capture != cudaStreamCaptureStatusActive) {
        reex_sage_prefill_hash_prepare(slot);
        if (slot.packed_nk > 0 && NK > slot.packed_nk && saved_nk == slot.packed_nk) {
            reex_sage_prefill_hash_queue(
                ctx.stream(), slot,
                (const char *) k->data, k->type, D,
                (const char *) v->data, v->type, DV,
                slot.packed_nk, n_kv_head, n_batch,
                k->nb[0], k->nb[1], k->nb[2], k->nb[3],
                v->nb[0], v->nb[1], v->nb[2], v->nb[3]);
            const unsigned long long now = reex_sage_prefill_hash_collect(slot);
            if (now != saved_hash) {
                slot.packed_nk = 0;
                force = 1;
            }
        }
    }
    // Mean is always a full scan. Growth of more than one token rebuilds.
    const int prev_last = (!force && slot.packed_nk > 0) ? slot.packed_nk - 1 : -1;
    const int length_act = reex_sage_pack_act(
        force, prev_last, NK > 0 ? NK - 1 : -1, 1, n_batch, sage_swa);
    const int causal = length_act == REEX_SAGE_PACK_REBUILD || capture == cudaStreamCaptureStatusActive
        ? 1
        : reex_sage_prefix_causal(
            ctx.stream(), mask_ptr, (int) mask_type, mask_nb0, mask_nb1, n_q_mask, NK);
    const int k_from = reex_sage_t_off(slot.packed_nk, NK, force, n_batch, sage_swa, causal, 1);
    const int v_from = reex_sage_t_off(slot.packed_nk, NK, force, n_batch, sage_swa, causal, p_block);
    const int n_k_pack = NK - k_from;
    const int n_v_pack = NK - v_from;
    const int blk0 = v_from / p_block;
    const int n_v_stride = (slot.cap_nk + p_block - 1) / p_block;
    const int n_blk_launch = n_v_blocks - blk0;

    static bool logged = false;
    if (!logged) {
        logged = true;
        fprintf(stderr, "reex_sage_fused_prefill: A8W8 split-K online-softmax D=%d NQ=%d NK=%d cap=%d heads=%d kvh=%d pblock=%d ksplit=%d dst_ne=[%d,%d,%d,%d] sinks=%d\n",
                D, NQ, NK, slot.cap_nk, n_head, n_kv_head, p_block,
                (NK + REEX_SAGE_K_SPLIT - 1) / REEX_SAGE_K_SPLIT,
                int(dst->ne[0]), int(dst->ne[1]), int(dst->ne[2]), int(dst->ne[3]),
                sink_ptr != nullptr ? 1 : 0);
    }

    reex_sage_prefill_k_mean_kernel<<<dim3((unsigned) n_kv_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
        (const char *) k->data, slot.k_mean, slot.k_count,
        mask_ptr, mask_type, mask_nb0, mask_nb1, n_q_mask,
        k->type, D, NK, 0, n_kv_head, k->nb[0], k->nb[1], k->nb[2], k->nb[3]);
    reex_sage_prefill_pack_q_kernel<<<dim3((unsigned) NQ, (unsigned) n_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
        (const char *) q->data, slot.k_mean, q8_alloc.get(), qsc_alloc.get(), qdot_alloc.get(),
        scale, D, NQ, n_head, gqa, n_kv_head, q->nb[0], q->nb[1], q->nb[2], q->nb[3]);
    if (n_k_pack > 0) {
        reex_sage_prefill_pack_k_kernel<<<dim3((unsigned) n_k_pack, (unsigned) n_kv_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
            (const char *) k->data, slot.k8, slot.k_scale,
            k->type, D, NK, slot.cap_nk, k_from, n_kv_head,
            k->nb[0], k->nb[1], k->nb[2], k->nb[3]);
    }
    if (n_blk_launch > 0) {
        reex_sage_prefill_v_scale_kernel<<<dim3((unsigned) n_blk_launch, (unsigned) n_kv_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
            (const char *) v->data, slot.v_scale,
            mask_ptr, mask_type, mask_nb0, mask_nb1, n_q_mask,
            v->type, DV, NK, n_kv_head, n_v_stride, blk0, p_block,
            v->nb[0], v->nb[1], v->nb[2], v->nb[3]);
    }
    if (n_v_pack > 0) {
        reex_sage_prefill_pack_v_kernel<<<dim3((unsigned) n_v_pack, (unsigned) n_kv_head, (unsigned) n_batch), 256, 0, ctx.stream()>>>(
            (const char *) v->data, slot.v_scale, slot.v8,
            v->type, DV, NK, slot.cap_nk, n_kv_head, n_v_stride, v_from, p_block,
            v->nb[0], v->nb[1], v->nb[2], v->nb[3]);
    }
    if (reex_sage_prefix_hash_enabled() && capture != cudaStreamCaptureStatusActive) {
        reex_sage_prefill_hash_queue(
            ctx.stream(), slot,
            (const char *) k->data, k->type, D,
            (const char *) v->data, v->type, DV,
            NK, n_kv_head, n_batch,
            k->nb[0], k->nb[1], k->nb[2], k->nb[3],
            v->nb[0], v->nb[1], v->nb[2], v->nb[3]);
    }
    slot.packed_nk = NK;

    const int n_q_tiles = (NQ + REEX_SAGE_TC_BM - 1) / REEX_SAGE_TC_BM;
    const int n_ksplit = (NK + REEX_SAGE_K_SPLIT - 1) / REEX_SAGE_K_SPLIT;
    const size_t n_part = size_t(n_batch) * n_head * n_q_tiles * n_ksplit * REEX_SAGE_TC_BM;
    ggml_cuda_pool_alloc<float> part_o_alloc(ctx.pool(), n_ksplit > 1 ? n_part * DV : 1);
    ggml_cuda_pool_alloc<float> part_m_alloc(ctx.pool(), n_ksplit > 1 ? n_part : 1);
    ggml_cuda_pool_alloc<float> part_l_alloc(ctx.pool(), n_ksplit > 1 ? n_part : 1);

    const size_t smem = reex_sage_prefill_smem(DV);
    CUDA_CHECK(cudaFuncSetAttribute(
        reex_sage_fused_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    const dim3 grid((unsigned) n_q_tiles, (unsigned) n_ksplit, (unsigned) (n_head * n_batch));
    reex_sage_fused_prefill_kernel<<<grid, REEX_SAGE_TC_THREADS, smem, ctx.stream()>>>(
        q8_alloc.get(), qsc_alloc.get(), qdot_alloc.get(),
        slot.k8, slot.k_scale,
        slot.v8, slot.v_scale,
        mask_ptr, mask_type, sink_ptr, (float *) dst->data,
        D, DV, NK, NQ, slot.cap_nk, gqa, n_head, n_kv_head, n_v_stride, p_block,
        n_ksplit,
        n_ksplit > 1 ? part_o_alloc.get() : nullptr,
        n_ksplit > 1 ? part_m_alloc.get() : nullptr,
        n_ksplit > 1 ? part_l_alloc.get() : nullptr,
        mask_nb0, mask_nb1, dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
    if (n_ksplit > 1) {
        reex_sage_prefill_combine_kernel<<<dim3((unsigned) n_q_tiles, 1, (unsigned) (n_head * n_batch)), 256, 0, ctx.stream()>>>(
            part_o_alloc.get(), part_m_alloc.get(), part_l_alloc.get(),
            sink_ptr, (float *) dst->data,
            DV, NQ, n_head, n_ksplit,
            dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif
