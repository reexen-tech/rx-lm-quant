// INT16 x INT4 for GGML_TYPE_Q4_0_64, group 64.
//
// out = d_w * d_a * sum_i(q_w[i] * q_a[i])
//   q_w: signed nibble, ((b & 0xF) ^ 8) - 8 and ((b >> 4) ^ 8) - 8
//   q_a: nearest int16 of the group, scale amax/32767, clamp [-32767, 32767]
//   the 64 products accumulate in int32, then one scale multiply
//
// Decode (M <= 16): one warp per output row, 32 lanes split one group of 64.
// Prefill: 64x64 tile, each thread owns a 4x4 accumulator in registers.
// Weights stay Q4_0_64. This file does not modify the int8 MMVQ path.

#include "reex_a16w4g64.cuh"

#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "reex/ggml-reex-q64-common.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

bool ggml_reex_a16w4g64_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char * v = getenv("LLAMA_REEX_A16W4G64");
        cached = (v != nullptr && v[0] == '1') ? 1 : 0;
    }
    return cached == 1;
}

static int reex_a16w4_psum_bits(void) {
    static int cached = -2;
    if (cached == -2) {
        const char * e = getenv("REEX_Q64_PSUM_BITS");
        const int v = (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
        cached = v > 0 ? v : 0;
    }
    return cached;
}

static void reex_a16w4_log_once(void) {
    static int logged = 0;
    if (logged) {
        return;
    }
    logged = 1;
    fprintf(stderr, "reex: A16W4G64 CUDA path on (Q4_0_64 int4 x int16, group 64, CUDA core)\n");
}

__device__ __forceinline__ int reex_a16_sext4(int nibble) {
    return ((nibble & 0xF) ^ 0x8) - 0x8;
}

__device__ __forceinline__ int reex_a16_nearest(float fval) {
    const float val = fval + 12582912.f;
    const int i = __float_as_int(val);
    return (i & 0x007fffff) - 0x00400000;
}

__device__ __forceinline__ float reex_a16_d_from_bits(uint16_t bits) {
    ggml_q64_scale_t s;
#if defined(GGML_REEX_BF16_SCALE)
    s.bits = bits;
#else
    s = bits;
#endif
    return q64_scale_to_fp32(s);
}

__device__ __forceinline__ float reex_a16_load_d(const char * block) {
    return reex_a16_d_from_bits(__ldg(reinterpret_cast<const uint16_t *>(block)));
}

// One warp per (column, group). Decode has M=1, so the groups themselves have to
// fill the GPU; a single warp walking K is latency-bound.
static __global__ void reex_a16w4_quant(
        const float * __restrict__ x,
        int64_t s1, int64_t s2, int64_t s3,
        int ne1, int ne2,
        int16_t * __restrict__ q, float * __restrict__ scale,
        int K, int nblk, int ncols) {
    const int lane = threadIdx.x;
    const int warp_id = blockIdx.x * blockDim.y + threadIdx.y;
    const int nwarps = nblk * ncols;
    if (warp_id >= nwarps) {
        return;
    }
    const int col = warp_id / nblk;
    const int g = warp_id - col * nblk;

    const int i1 = ne1 > 0 ? col % ne1 : 0;
    const int i2 = ne2 > 0 ? (col / ne1) % ne2 : 0;
    const int i3 = (ne1 > 0 && ne2 > 0) ? col / (ne1 * ne2) : 0;
    const float * src = x + (int64_t) i3 * s3 + (int64_t) i2 * s2 + (int64_t) i1 * s1 + (int64_t) g * 64;
    int16_t * y = q + ((int64_t) col * K + (int64_t) g * 64);
    const float a0 = __ldg(src + lane);
    const float a1 = __ldg(src + 32 + lane);
    const float amax = warp_reduce_max(fmaxf(fabsf(a0), fabsf(a1)));
    const float d = amax / 32767.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const int q0 = min(32767, max(-32767, reex_a16_nearest(a0 * id)));
    const int q1 = min(32767, max(-32767, reex_a16_nearest(a1 * id)));
    y[lane] = (int16_t) q0;
    y[32 + lane] = (int16_t) q1;
    if (lane == 0) {
        scale[(int64_t) col * nblk + g] = d;
    }
}

// Decode, M == 1. Eight warps, one output row each. A warp splits groups across
// its 32 lanes. Weight bytes are staged with 8-byte loads. Activations are
// transposed so lane L reads sE[*][L]: consecutive lanes hit consecutive
// addresses, instead of a 128-byte stride that lands every lane on one bank.
template <bool Trunc>
static __global__ void __launch_bounds__(256, 4)
reex_a16w4_gemv1(
        const char * __restrict__ w, int64_t row_stride,
        const int16_t * __restrict__ aq, const float * __restrict__ ad,
        float * __restrict__ dst, int64_t stride_dst,
        int N, int K, int nblk, int psum_bits) {
    constexpr int NW = 8;
    constexpr int G  = 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tid  = threadIdx.x;
    const int row  = blockIdx.x * NW + warp;
    if constexpr (!Trunc) {
        (void) psum_bits;
    }

    __shared__ __align__(16) uint8_t sW[NW][G * 34 + 16];
    __shared__ int16_t sE[64][32];

    const char * rowp = (row < N) ? w + (int64_t) row * row_stride : nullptr;
    float acc = 0.0f;

#pragma unroll 1
    for (int g0 = 0; g0 < nblk; g0 += G) {
        const int gcount = min(G, nblk - g0);
        if (row < N) {
            const char * src = rowp + (int64_t) g0 * (int64_t) sizeof(block_q4_0_64);
            const int nbytes = gcount * (int) sizeof(block_q4_0_64);
            if (((uintptr_t) src & 7u) == 0) {
                const int n2 = nbytes >> 3;
                const uint2 * gsrc = reinterpret_cast<const uint2 *>(src);
                uint2 * dstw = reinterpret_cast<uint2 *>(sW[warp]);
                for (int i = lane; i < n2; i += 32) {
                    dstw[i] = __ldg(gsrc + i);
                }
                for (int i = (n2 << 3) + lane; i < nbytes; i += 32) {
                    sW[warp][i] = __ldg(src + i);
                }
            } else {
                for (int i = lane; i < nbytes; i += 32) {
                    sW[warp][i] = __ldg(src + i);
                }
            }
        }
        __syncthreads();

        {
            const int n4 = gcount * 8; // 64 int16 == 8 x 16-byte
            const uint4 * asrc = reinterpret_cast<const uint4 *>(aq + (int64_t) g0 * 64);
            for (int i = tid; i < n4; i += NW * 32) {
                const uint4 v = __ldg(asrc + i);
                const int group = i >> 3;
                const int elem = (i & 7) << 3;
                const uint32_t p[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    sE[elem + t * 2][group]     = (int16_t) (p[t] & 0xffffu);
                    sE[elem + t * 2 + 1][group] = (int16_t) (p[t] >> 16);
                }
            }
        }
        __syncthreads();

        if (row < N && lane < gcount) {
            const uint8_t * blk = sW[warp] + lane * sizeof(block_q4_0_64);
            const uint8_t * qs = blk + sizeof(ggml_q64_scale_t);
            uint32_t qb[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                uint32_t v = 0;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    v |= (uint32_t) qs[t * 4 + b] << (8 * b);
                }
                qb[t] = v;
            }
            int sum = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const uint32_t v = qb[t];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int j = t * 4 + b;
                    const int nib = (int) ((v >> (8 * b)) & 0xffu);
                    const int a0 = (int) sE[j][lane];
                    const int a1 = (int) sE[j + 32][lane];
                    sum += reex_a16_sext4(nib) * a0;
                    sum += reex_a16_sext4(nib >> 4) * a1;
                }
            }
            if constexpr (Trunc) {
                sum = reex_q64_psum_trunc_b(sum, psum_bits);
            }
            const float wd = reex_a16_d_from_bits(*reinterpret_cast<const uint16_t *>(blk));
            const float as = __ldg(ad + g0 + lane);
            acc += wd * as * (float) sum;
        }
        __syncthreads();
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0 && row < N) {
        dst[row] = acc;
        (void) stride_dst;
        (void) K;
    }
}

// Decode / small M. Eight warps in a block, one output row each. A warp splits
// the K groups across its 32 lanes. Weight bytes are staged with coalesced
// loads; the activation tile is shared by every row in the block. Each lane
// finishes a whole group in int32, then applies that group's two scales.
template <int COLS, bool Trunc>
static __global__ void reex_a16w4_gemv(
        const char * __restrict__ w, int64_t row_stride,
        const int16_t * __restrict__ aq, const float * __restrict__ ad,
        float * __restrict__ dst, int64_t stride_dst,
        int N, int M, int K, int nblk, int psum_bits) {
    constexpr int NW = 8;
    constexpr int G  = 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tid  = threadIdx.x;
    const int row  = blockIdx.x * NW + warp;
    if constexpr (!Trunc) {
        (void) psum_bits;
    }

    __shared__ __align__(16) uint8_t sW[NW][G * sizeof(block_q4_0_64)];
    __shared__ __align__(16) int16_t sA[G * 64];

    const char * rowp = (row < N) ? w + (int64_t) row * row_stride : nullptr;
    float acc[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        acc[c] = 0.0f;
    }

#pragma unroll 1
    for (int g0 = 0; g0 < nblk; g0 += G) {
        const int gcount = min(G, nblk - g0);
        if (row < N) {
            const char * src = rowp + (int64_t) g0 * (int64_t) sizeof(block_q4_0_64);
            const int n16 = (gcount * (int) sizeof(block_q4_0_64)) >> 1;
            uint16_t * dstw = reinterpret_cast<uint16_t *>(sW[warp]);
            for (int i = lane; i < n16; i += 32) {
                dstw[i] = __ldg(reinterpret_cast<const uint16_t *>(src) + i);
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int c = 0; c < COLS; ++c) {
            if (c < M) {
                const int n4 = gcount * 8; // 64 int16 == 8 x int4
                const int4 * asrc = reinterpret_cast<const int4 *>(aq + ((int64_t) c * K + (int64_t) g0 * 64));
                int4 * adst = reinterpret_cast<int4 *>(sA);
                for (int i = tid; i < n4; i += NW * 32) {
                    adst[i] = __ldg(asrc + i);
                }
                __syncthreads();

                if (row < N && lane < gcount) {
                    const uint8_t * blk = sW[warp] + lane * sizeof(block_q4_0_64);
                    const uint8_t * qs = blk + sizeof(ggml_q64_scale_t);
                    const int16_t * a = sA + lane * 64;
                    int sum = 0;
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const int b = qs[j];
                        sum += reex_a16_sext4(b & 0xF) * (int) a[j];
                        sum += reex_a16_sext4(b >> 4) * (int) a[j + 32];
                    }
                    if constexpr (Trunc) {
                        sum = reex_q64_psum_trunc_b(sum, psum_bits);
                    }
                    const float wd = reex_a16_d_from_bits(*reinterpret_cast<const uint16_t *>(blk));
                    const float as = __ldg(ad + ((int64_t) c * nblk + g0 + lane));
                    acc[c] += wd * as * (float) sum;
                }
                __syncthreads();
            }
        }
    }

    if (row < N) {
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const float sum = warp_reduce_sum(acc[c]);
            if (lane == 0 && c < M) {
                dst[(int64_t) c * stride_dst + row] = sum;
            }
        }
    }
}

// 64x64 output tile. thread (tx, ty) owns 4 columns x 4 rows.
// Group sums stay in int32 until that group's two scales are applied.
template <bool Trunc>
static __global__ void __launch_bounds__(256, 2)
reex_a16w4_gemm(
        const char * __restrict__ w, int64_t row_stride,
        const int16_t * __restrict__ aq, const float * __restrict__ ad,
        float * __restrict__ dst, int64_t stride_dst,
        int N, int M, int K, int nblk, int psum_bits) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int TM = 4;
    constexpr int TN = 4;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * (BN / TN) + tx;
    if constexpr (!Trunc) {
        (void) psum_bits;
    }
    const int row0 = blockIdx.x * BM;
    const int col0 = blockIdx.y * BN;

    __shared__ __align__(16) int8_t sW[BK][BM];
    __shared__ __align__(16) int16_t sA[BK][BN];
    __shared__ float sWs[BM];
    __shared__ float sAs[BN];

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

#pragma unroll 1
    for (int g = 0; g < nblk; ++g) {
        {
            // qs starts at byte 2 of a 34-byte block, so it is 2-byte aligned, not 4.
            // Four threads cover the 32 qs bytes with uint16 loads.
            const int local_row = tid >> 2;
            const int off = (tid & 3) * 8;
            const int grow = row0 + local_row;
            uint16_t h[4];
            if (grow < N) {
                const char * blk = w + (int64_t) grow * row_stride + (int64_t) g * (int64_t) sizeof(block_q4_0_64);
                const uint8_t * qs = reinterpret_cast<const uint8_t *>(blk + sizeof(ggml_q64_scale_t));
                const uint16_t * p = reinterpret_cast<const uint16_t *>(qs + off);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h[i] = __ldg(p + i);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h[i] = 0;
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t b0 = (uint8_t) h[i];
                const uint8_t b1 = (uint8_t) (h[i] >> 8);
                const int o = off + i * 2;
                sW[o][local_row]          = (int8_t) reex_a16_sext4(b0 & 0xF);
                sW[o + 1][local_row]      = (int8_t) reex_a16_sext4(b1 & 0xF);
                sW[o + 32][local_row]     = (int8_t) reex_a16_sext4(b0 >> 4);
                sW[o + 32 + 1][local_row] = (int8_t) reex_a16_sext4(b1 >> 4);
            }
        }
        if (tid < BM) {
            const int grow = row0 + tid;
            float s = 0.0f;
            if (grow < N) {
                const char * blk = w + (int64_t) grow * row_stride + (int64_t) g * (int64_t) sizeof(block_q4_0_64);
                s = reex_a16_load_d(blk);
            }
            sWs[tid] = s;
        }
        {
            const int e = tid * 16;
            const int local_col = e >> 6;
            const int local_k = e & 63;
            const int gcol = col0 + local_col;
            int16_t tmp[16];
            if (gcol < M) {
                const int16_t * src = aq + ((int64_t) gcol * K + (int64_t) g * 64 + local_k);
                const int4 v0 = *reinterpret_cast<const int4 *>(src);
                const int4 v1 = *reinterpret_cast<const int4 *>(src + 8);
                tmp[0]  = (int16_t) (v0.x & 0xffff);
                tmp[1]  = (int16_t) (v0.x >> 16);
                tmp[2]  = (int16_t) (v0.y & 0xffff);
                tmp[3]  = (int16_t) (v0.y >> 16);
                tmp[4]  = (int16_t) (v0.z & 0xffff);
                tmp[5]  = (int16_t) (v0.z >> 16);
                tmp[6]  = (int16_t) (v0.w & 0xffff);
                tmp[7]  = (int16_t) (v0.w >> 16);
                tmp[8]  = (int16_t) (v1.x & 0xffff);
                tmp[9]  = (int16_t) (v1.x >> 16);
                tmp[10] = (int16_t) (v1.y & 0xffff);
                tmp[11] = (int16_t) (v1.y >> 16);
                tmp[12] = (int16_t) (v1.z & 0xffff);
                tmp[13] = (int16_t) (v1.z >> 16);
                tmp[14] = (int16_t) (v1.w & 0xffff);
                tmp[15] = (int16_t) (v1.w >> 16);
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    tmp[i] = 0;
                }
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                sA[local_k + i][local_col] = tmp[i];
            }
        }
        if (tid < BN) {
            const int gcol = col0 + tid;
            float s = 0.0f;
            if (gcol < M) {
                s = ad[(int64_t) gcol * nblk + g];
            }
            sAs[tid] = s;
        }
        __syncthreads();

        const int rowi = ty * TM;
        const int coli = tx * TN;
        float ws[TM];
        float as[TN];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            ws[i] = sWs[rowi + i];
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            as[j] = sAs[coli + j];
        }

        int iacc[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                iacc[i][j] = 0;
            }
        }

#pragma unroll 8
        for (int k = 0; k < BK; ++k) {
            const unsigned wpack = *reinterpret_cast<const unsigned *>(&sW[k][rowi]);
            const int wv0 = (int) (int8_t) (wpack & 0xff);
            const int wv1 = (int) (int8_t) ((wpack >> 8) & 0xff);
            const int wv2 = (int) (int8_t) ((wpack >> 16) & 0xff);
            const int wv3 = (int) (int8_t) ((wpack >> 24) & 0xff);
            const unsigned * ap = reinterpret_cast<const unsigned *>(&sA[k][coli]);
            const unsigned ap0 = ap[0];
            const unsigned ap1 = ap[1];
            const int av0 = (int) (int16_t) (ap0 & 0xffff);
            const int av1 = (int) (int16_t) (ap0 >> 16);
            const int av2 = (int) (int16_t) (ap1 & 0xffff);
            const int av3 = (int) (int16_t) (ap1 >> 16);
            iacc[0][0] += wv0 * av0; iacc[0][1] += wv0 * av1; iacc[0][2] += wv0 * av2; iacc[0][3] += wv0 * av3;
            iacc[1][0] += wv1 * av0; iacc[1][1] += wv1 * av1; iacc[1][2] += wv1 * av2; iacc[1][3] += wv1 * av3;
            iacc[2][0] += wv2 * av0; iacc[2][1] += wv2 * av1; iacc[2][2] += wv2 * av2; iacc[2][3] += wv2 * av3;
            iacc[3][0] += wv3 * av0; iacc[3][1] += wv3 * av1; iacc[3][2] += wv3 * av2; iacc[3][3] += wv3 * av3;
        }

#pragma unroll
        for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                int sum = iacc[i][j];
                if constexpr (Trunc) {
                    sum = reex_q64_psum_trunc_b(sum, psum_bits);
                }
                acc[i][j] += ws[i] * as[j] * (float) sum;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int r = row0 + ty * TM + i;
            const int c = col0 + tx * TN + j;
            if (r < N && c < M) {
                dst[(int64_t) c * stride_dst + r] = acc[i][j];
            }
        }
    }
}

static void reex_a16w4_launch(
        const char * w, int64_t row_stride,
        const int16_t * q, const float * scale,
        float * dst, int64_t stride_dst,
        int N, int M, int K, int nblk, cudaStream_t stream) {
    const int bits = reex_a16w4_psum_bits();
    const bool trunc = bits > 0;

    if (M <= 1) {
        const dim3 grid((N + 7) / 8, 1, 1);
        if (trunc) {
            reex_a16w4_gemv1<true><<<grid, 256, 0, stream>>>(
                w, row_stride, q, scale, dst, stride_dst, N, K, nblk, bits);
        } else {
            reex_a16w4_gemv1<false><<<grid, 256, 0, stream>>>(
                w, row_stride, q, scale, dst, stride_dst, N, K, nblk, 0);
        }
        return;
    }

    if (M <= 16) {
        const dim3 grid((N + 7) / 8, 1, 1);
#define REEX_A16_GEMV(COLS)                                                                 \
        do {                                                                                \
            if (trunc) {                                                                    \
                reex_a16w4_gemv<COLS, true><<<grid, 256, 0, stream>>>(                      \
                    w, row_stride, q, scale, dst, stride_dst, N, M, K, nblk, bits);         \
            } else {                                                                        \
                reex_a16w4_gemv<COLS, false><<<grid, 256, 0, stream>>>(                     \
                    w, row_stride, q, scale, dst, stride_dst, N, M, K, nblk, 0);            \
            }                                                                               \
        } while (0)
        if (M <= 2) {
            REEX_A16_GEMV(2);
        } else if (M <= 4) {
            REEX_A16_GEMV(4);
        } else if (M <= 8) {
            REEX_A16_GEMV(8);
        } else {
            REEX_A16_GEMV(16);
        }
#undef REEX_A16_GEMV
        return;
    }

    const dim3 block(16, 16, 1);
    const dim3 grid((N + 63) / 64, (M + 63) / 64, 1);
    if (trunc) {
        reex_a16w4_gemm<true><<<grid, block, 0, stream>>>(
            w, row_stride, q, scale, dst, stride_dst, N, M, K, nblk, bits);
    } else {
        reex_a16w4_gemm<false><<<grid, block, 0, stream>>>(
            w, row_stride, q, scale, dst, stride_dst, N, M, K, nblk, 0);
    }
}

bool ggml_cuda_reex_a16w4_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_Q4_0_64 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false;
    }

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    if (K <= 0 || (K % 64) != 0 || N <= 0 || ne11 < 0 || ne12 < 1 || ne13 < 1) {
        return false;
    }
    if (src1->ne[0] != K || dst->ne[0] != N) {
        return false;
    }
    const int64_t M = ne11 * ne12 * ne13;
    if (M < 0 || (int64_t) dst->ne[1] * dst->ne[2] * dst->ne[3] != M) {
        return false;
    }
    if (K > INT32_MAX || N > INT32_MAX || M > INT32_MAX) {
        return false;
    }
    if (src0->nb[0] != sizeof(block_q4_0_64)) {
        return false;
    }
    const int64_t row_bytes = (K / 64) * (int64_t) sizeof(block_q4_0_64);
    if ((int64_t) src0->nb[1] < row_bytes) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if ((src1->nb[1] % sizeof(float)) != 0 || (src1->nb[2] % sizeof(float)) != 0 || (src1->nb[3] % sizeof(float)) != 0) {
        return false;
    }
    if (((uintptr_t) src0->data) % sizeof(uint16_t) != 0 ||
        ((uintptr_t) src1->data) % sizeof(float) != 0 ||
        ((uintptr_t) dst->data) % sizeof(float) != 0) {
        return false;
    }
    if ((dst->nb[1] % sizeof(float)) != 0) {
        return false;
    }

    const bool batched = ne12 != 1 || ne13 != 1 || dst->ne[2] != 1 || dst->ne[3] != 1;
    int64_t stride_dst = dst->nb[1] / sizeof(float);
    if (batched) {
        if (dst->nb[1] != (size_t) N * sizeof(float)) {
            return false;
        }
        if (dst->nb[2] != (size_t) dst->ne[1] * dst->nb[1]) {
            return false;
        }
        if (dst->ne[3] > 1 && dst->nb[3] != (size_t) dst->ne[2] * dst->nb[2]) {
            return false;
        }
        stride_dst = N;
    }
    if (M == 0) {
        return true;
    }
    if ((K / 64) * M > 0x7fffffff) {
        return false;
    }

    reex_a16w4_log_once();

    const int Ki = (int) K;
    const int Ni = (int) N;
    const int Mi = (int) M;
    const int nblk = Ki / 64;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int16_t> qalloc(ctx.pool(), (size_t) Mi * (size_t) Ki);
    ggml_cuda_pool_alloc<float>   salloc(ctx.pool(), (size_t) Mi * (size_t) nblk);

    const int nwarps = nblk * Mi;
    const dim3 qblock(32, 4, 1);
    const unsigned qblocks = (unsigned) ((nwarps + 3) / 4);
    reex_a16w4_quant<<<qblocks, qblock, 0, stream>>>(
        (const float *) src1->data,
        src1->nb[1] / sizeof(float), src1->nb[2] / sizeof(float), src1->nb[3] / sizeof(float),
        (int) ne11, (int) ne12,
        qalloc.get(), salloc.get(), Ki, nblk, Mi);
    CUDA_CHECK(cudaGetLastError());

    reex_a16w4_launch(
        (const char *) src0->data, (int64_t) src0->nb[1],
        qalloc.get(), salloc.get(),
        (float *) dst->data, stride_dst,
        Ni, Mi, Ki, nblk, stream);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
