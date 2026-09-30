// Standalone GPU bench for REEX_SAGE_DCIM_DESIGN.md §5.9.
// Not part of the ggml CUDA build (do not add this file to GGML_SOURCES_CUDA).
//   nvcc -O3 -std=c++17 -arch=sm_90 -o reex_sage_page_bench reex_sage_page_attn.cu
//
// One block = one query row, 256 threads.
// K slice [head][page][group][channel i][token u], u fastest.
// V slice [head][page][group][token u][channel i], i fastest.
// sK / sV are FP16, shape [head][page][group][u].
//
// s_ch follows REEX_SAGE_CIM_WR.md §6.3 (the design §4.5 cell is truncated):
//   a_d = max(max_t |X[t,d] - z_d|, 1e-6),  V uses z_d = 0
//   s_ch[d] = clamp(a_d / geomean(a), 0.125, 8)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

static constexpr int kD = 256;
static constexpr float kAlpha = 1.f / 16.f;
static constexpr float kLog2e = 1.4426950408889634f;
static constexpr float kCQ = kAlpha * kLog2e;
static constexpr float kTiny = 1.f / 16384.f;  // 2^-14, FP16 min normal
static constexpr float kTau = 8.f;
static constexpr float kNeg = -1.0e30f;

#ifndef REEX_SAGE_PAGE_LIB
#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err_ = (call);                                                       \
        if (err_ != cudaSuccess) {                                                       \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
            exit(1);                                                                     \
        }                                                                                \
    } while (0)

#define CUDA_LAUNCH()                                                                    \
    do {                                                                                 \
        cudaError_t err_ = cudaGetLastError();                                           \
        if (err_ != cudaSuccess) {                                                        \
            fprintf(stderr, "launch %s:%d %s\n", __FILE__, __LINE__,                     \
                    cudaGetErrorString(err_));                                           \
            exit(1);                                                                     \
        }                                                                                \
    } while (0)
#endif

static int div_up(int a, int b) { return (a + b - 1) / b; }

// gqa==1：prefill 时 nq==n，第 q 行看到 0..q；decode 时 nq==1，看到全部。
// gqa>1：同一 token 的 G 个 Q head 共用一个 KV head。decode 的 nq==gqa，位置都是 n-1；
// prefill 的 nq==n*gqa，第 q 行的位置是 q/gqa。
static int query_pos(int q, int n, int nq, int gqa, int causal) {
    if (gqa < 1) gqa = 1;
    if (!causal || nq == gqa) return n - 1;
    return q / gqa;
}

// ---------------- device helpers ----------------

__device__ void fwht256(float *a) {
    for (int len = 1; len < 256; len <<= 1) {
        if (threadIdx.x < 128) {
            int pos = (threadIdx.x / len) * (2 * len) + (threadIdx.x % len);
            float x = a[pos];
            float y = a[pos + len];
            a[pos] = x + y;
            a[pos + len] = x - y;
        }
        __syncthreads();
    }
    a[threadIdx.x] *= (1.f / 16.f);
    __syncthreads();
}

__device__ void fwht64(float *a) {
    for (int len = 1; len < 64; len <<= 1) {
        if (threadIdx.x < 32) {
            int pos = (threadIdx.x / len) * (2 * len) + (threadIdx.x % len);
            float x = a[pos];
            float y = a[pos + len];
            a[pos] = x + y;
            a[pos + len] = x - y;
        }
        __syncthreads();
    }
    if (threadIdx.x < 64) a[threadIdx.x] *= (1.f / 8.f);
    __syncthreads();
}

__device__ void quant_s8_64(const float *v, int8_t *code, __half *scale) {
    __shared__ float red_max[64];
    __shared__ float red_ss[64];
    __shared__ float s_broadcast;
    int t = threadIdx.x;
    if (t < 64) {
        float x = v[t];
        red_max[t] = fabsf(x);
        red_ss[t] = x * x;
    }
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (t < s) {
            red_max[t] = fmaxf(red_max[t], red_max[t + s]);
            red_ss[t] += red_ss[t + s];
        }
        __syncthreads();
    }
    if (t == 0) {
        float amax = red_max[0];
        float rms = sqrtf(red_ss[0] * (1.f / 64.f));
        float used = amax;
        if (rms > 0.f && amax > 6.f * rms) used = 6.f * rms;
        float sc = fmaxf(used * (1.f / 127.f), kTiny);
        __half h = __float2half(sc);
        *scale = h;
        s_broadcast = __half2float(h);
    }
    __syncthreads();
    if (t < 64) {
        int c = (int)rintf(__fdiv_rn(v[t], s_broadcast));
        if (c > 127) c = 127;
        if (c < -127) c = -127;
        code[t] = (int8_t)c;
    }
    __syncthreads();
}

// 整行一个 sV：256 维共用一条 scale，四组码字仍分开存放。
__device__ void quant_s8_256(const float *v, int8_t *code, __half *scale) {
    __shared__ float red_max[256];
    __shared__ float red_ss[256];
    __shared__ float s_broadcast;
    int t = threadIdx.x;
    float x = v[t];
    red_max[t] = fabsf(x);
    red_ss[t] = x * x;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) {
            red_max[t] = fmaxf(red_max[t], red_max[t + s]);
            red_ss[t] += red_ss[t + s];
        }
        __syncthreads();
    }
    if (t == 0) {
        float amax = red_max[0];
        float rms = sqrtf(red_ss[0] * (1.f / 256.f));
        float used = amax;
        if (rms > 0.f && amax > 6.f * rms) used = 6.f * rms;
        float sc = fmaxf(used * (1.f / 127.f), kTiny);
        __half h = __float2half(sc);
        *scale = h;
        s_broadcast = __half2float(h);
    }
    __syncthreads();
    int c = (int)rintf(__fdiv_rn(v[t], s_broadcast));
    if (c > 127) c = 127;
    if (c < -127) c = -127;
    code[t] = (int8_t)c;
    __syncthreads();
}

__device__ void prep_q(const float *Q, const float *schK, float *qv, int8_t *q8, __half *sQ) {
    qv[threadIdx.x] = Q[threadIdx.x];
    __syncthreads();
    fwht256(qv);
    qv[threadIdx.x] = qv[threadIdx.x] * kCQ * schK[threadIdx.x];
    __syncthreads();
    for (int g = 0; g < 4; ++g) quant_s8_64(qv + g * 64, q8 + g * 64, &sQ[g]);
}

__device__ bool tok_vis(int t, int n, int p, const __half *mask, int mstride, int qcol) {
    if (t < 0 || t >= n) return false;
    if (mask == nullptr) return t <= p;
    return __half2float(mask[(size_t)qcol * (size_t)mstride + t]) > -1.0e5f;
}

__device__ void compute_qk(const int8_t *K, const __half *sK, const int8_t *q8, const __half *sQ,
                           int page, int n, int p, const __half *mask, int mstride, int qcol,
                           float y[][64], float *S) {
    int g = threadIdx.x >> 6;
    int u = threadIdx.x & 63;
    int acc = 0;
    const int8_t *plane = K + (((size_t)page * 4 + g) * 64) * 64;
#pragma unroll 8
    for (int i = 0; i < 64; ++i) acc += (int)q8[g * 64 + i] * (int)plane[i * 64 + u];
    float sq = __half2float(sQ[g]);
    float sk = __half2float(sK[(page * 4 + g) * 64 + u]);
    y[g][u] = __fmul_rn(__fmul_rn(sq, sk), (float)acc);
    __syncthreads();
    if (g == 0) {
        float s = __fadd_rn(__fadd_rn(__fadd_rn(y[0][u], y[1][u]), y[2][u]), y[3][u]);
        int t = page * 64 + u;
        if (!tok_vis(t, n, p, mask, mstride, qcol)) s = kNeg;
        S[u] = s;
    }
    __syncthreads();
}

__device__ float reduce_max_64(const float *v, float *red) {
    if (threadIdx.x < 64) red[threadIdx.x] = v[threadIdx.x];
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    float m = red[0];
    __syncthreads();
    return m;
}

__device__ float reduce_sum_64(const float *v, float *red) {
    if (threadIdx.x < 64) red[threadIdx.x] = v[threadIdx.x];
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float m = red[0];
    __syncthreads();
    return m;
}

__device__ void p8_pv(const int8_t *V, const __half *sV, int page, const float *e, float r, float *O,
                      uint8_t *P8out_page, float *red, int f32_sp, int p_den = 255) {
    __shared__ uint8_t P8[4][64];
    __shared__ __half sP[4];
    __shared__ float sp32[4];
    __shared__ float pmax[4];

    for (int g = 0; g < 4; ++g) {
        float p = 0.f;
        if (threadIdx.x < 64) {
            float sv = __half2float(sV[(page * 4 + g) * 64 + threadIdx.x]);
            p = e[threadIdx.x] * sv;
            red[threadIdx.x] = p;
        }
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float pm = red[0];
            pmax[g] = pm;
            if (pm > 0.f) {
                // f32_sp keeps pmax/255. The FP16 normal floor (kTiny) is larger than
                // pmax/255 on weak pages, so every code rounds to 0 while l still adds e.
                float sp = pm * (1.f / (float)p_den);
                if (f32_sp) {
                    sp32[g] = fmaxf(sp, 1.17549435e-38f);
                } else {
                    sp = fmaxf(sp, kTiny);
                    sP[g] = __float2half(sp);
                    sp32[g] = __half2float(sP[g]);
                }
            } else {
                sP[g] = __float2half(0.f);
                sp32[g] = 0.f;
            }
        }
        __syncthreads();
        if (threadIdx.x < 64) {
            int c = 0;
            if (pmax[g] > 0.f) {
                float sp = sp32[g];
                c = (int)rintf(__fdiv_rn(p, sp));
                if (c > p_den) c = p_den;
                if (c < 0) c = 0;
            }
            P8[g][threadIdx.x] = (uint8_t)c;
            if (P8out_page) P8out_page[g * 64 + threadIdx.x] = (uint8_t)c;
        }
        __syncthreads();
    }

    O[threadIdx.x] *= r;
    __syncthreads();

    int g = threadIdx.x >> 6;
    int ch = threadIdx.x & 63;
    if (pmax[g] > 0.f) {
        int acc = 0;
        const int8_t *base = V + (((size_t)page * 4 + g) * 64) * 64;
#pragma unroll 8
        for (int u = 0; u < 64; ++u) acc += (int)P8[g][u] * (int)base[(size_t)u * 64 + ch];
        O[g * 64 + ch] += __fmul_rn(sp32[g], (float)acc);
    }
    __syncthreads();
}

__device__ void finish_o(float *O, float l, const float *schV, float *out) {
    float inv = (l > 0.f) ? (1.f / l) : 0.f;
    O[threadIdx.x] *= inv * schV[threadIdx.x];
    __syncthreads();
    for (int g = 0; g < 4; ++g) fwht64(O + g * 64);
    // 第 5.10 节：模块出口写成 BF16，内部累加保持 FP32。
    out[threadIdx.x] = __bfloat162float(__float2bfloat16(O[threadIdx.x]));
}

// kOnline = 1: §5.9 running max, delayed rescale τ=8.
// kOnline = 0: same codes, full-row exp2 softmax, then per-page P8.
template <int kOnline, int kF32Sp = 0, int kPden = 255>
__global__ void sage_attn(const int8_t *__restrict__ K, const int8_t *__restrict__ V,
                          const __half *__restrict__ sK, const __half *__restrict__ sV,
                          const float *__restrict__ schK, const float *__restrict__ schV,
                          const float *__restrict__ Q, float *__restrict__ O, float *__restrict__ Swork,
                          uint8_t *__restrict__ P8out, int n, int nq, int np, int causal, int gqa,
                          const __half *mask, int mask_stride, int kv_heads, int mask_batch_stride) {
    const int q = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    if (gqa < 1) gqa = 1;
    const int p = (!causal || nq == gqa) ? (n - 1) : (q / gqa);
    const int qcol = q / gqa;
    const __half *mask_h = mask;
    if (mask && kv_heads > 0) {
        mask_h = mask + ((size_t)(h / kv_heads)) * (size_t)mask_batch_stride;
    }

    const int8_t *Kb = K + (size_t)h * np * 4 * 64 * 64;
    const int8_t *Vb = V + (size_t)h * np * 4 * 64 * 64;
    const __half *sKb = sK + (size_t)h * np * 4 * 64;
    const __half *sVb = sV + (size_t)h * np * 4 * 64;
    const float *schKb = schK + (size_t)h * kD;
    const float *schVb = schV + (size_t)h * kD;
    const float *Qrow = Q + ((size_t)h * nq + q) * kD;
    float *Orow = O + ((size_t)h * nq + q) * kD;
    float *Srow = Swork ? (Swork + ((size_t)h * nq + q) * n) : nullptr;
    uint8_t *P8row = P8out ? (P8out + ((size_t)h * nq + q) * np * 256) : nullptr;

    __shared__ float qv[256];
    __shared__ int8_t q8[256];
    __shared__ __half sQ[4];
    __shared__ float y[4][64];
    __shared__ float S[64];
    __shared__ float e[64];
    __shared__ float Os[256];
    __shared__ float red[256];
    __shared__ float m_s, r_s, l_s;
    __shared__ int m_valid;

    prep_q(Qrow, schKb, qv, q8, sQ);

    if (threadIdx.x == 0) {
        m_valid = 0;
        l_s = 0.f;
        m_s = 0.f;
        r_s = 1.f;
    }
    Os[threadIdx.x] = 0.f;
    __syncthreads();

    if constexpr (!kOnline) {
        for (int page = 0; page < np; ++page) {
            int t0 = page * 64;
            if (t0 >= n) break;
            compute_qk(Kb, sKb, q8, sQ, page, n, p, mask_h, mask_stride, qcol, y, S);
            if (threadIdx.x < 64) {
                int t = t0 + threadIdx.x;
                if (t < n) Srow[t] = S[threadIdx.x];
            }
            __syncthreads();
        }
        float local = kNeg;
        for (int t = threadIdx.x; t < n; t += 256) local = fmaxf(local, Srow[t]);
        red[threadIdx.x] = local;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
            __syncthreads();
        }
        if (threadIdx.x == 0) m_s = red[0];
        __syncthreads();
        for (int page = 0; page < np; ++page) {
            int t0 = page * 64;
            if (t0 >= n || t0 > p) break;
            if (threadIdx.x < 64) {
                int t = t0 + threadIdx.x;
                float sv = (t < n) ? Srow[t] : kNeg;
                bool vis = tok_vis(t, n, p, mask_h, mask_stride, qcol);
                S[threadIdx.x] = sv;
                e[threadIdx.x] = vis ? exp2f(sv - m_s) : 0.f;
            }
            __syncthreads();
            float sum_e = reduce_sum_64(e, red);
            if (threadIdx.x == 0) l_s += sum_e;
            __syncthreads();
            uint8_t *p8page = P8row ? (P8row + (size_t)page * 256) : nullptr;
            p8_pv(Vb, sVb, page, e, 1.f, Os, p8page, red, kF32Sp, kPden);
        }
        finish_o(Os, l_s, schVb, Orow);
        return;
    }

    for (int page = 0; page < np; ++page) {
        int t0 = page * 64;
        if (t0 >= n || t0 > p) break;
        compute_qk(Kb, sKb, q8, sQ, page, n, p, mask_h, mask_stride, qcol, y, S);
        float M = reduce_max_64(S, red);
        // 本行这一页没有可见 token：状态不动，也不做 PV。
        if (M < -1.0e20f) continue;
        if (threadIdx.x == 0) {
            float r, m_new;
            if (!m_valid) {
                m_new = M;
                r = 0.f;
            } else if (M > m_s + kTau) {
                m_new = M;
                r = exp2f(m_s - m_new);
            } else {
                m_new = m_s;
                r = 1.f;
            }
            r_s = r;
            m_s = m_new;
            m_valid = 1;
        }
        __syncthreads();
        if (threadIdx.x < 64) {
            int t = t0 + threadIdx.x;
            bool vis = tok_vis(t, n, p, mask_h, mask_stride, qcol);
            e[threadIdx.x] = vis ? exp2f(S[threadIdx.x] - m_s) : 0.f;
        }
        __syncthreads();
        float sum_e = reduce_sum_64(e, red);
        if (threadIdx.x == 0) l_s = __fadd_rn(__fmul_rn(l_s, r_s), sum_e);
        __syncthreads();
        uint8_t *p8page = P8row ? (P8row + (size_t)page * 256) : nullptr;
        p8_pv(Vb, sVb, page, e, r_s, Os, p8page, red, kF32Sp, kPden);
    }
    finish_o(Os, l_s, schVb, Orow);
}

// 第 6.3 节：页区间 [page_lo, page_hi) 单独做在线 Softmax，写出折算前的 O、l、m。
// 收尾留到合并之后。P8 按页量化；kF32Sp=1 时 scale 不抬到 FP16 TINY，分段码字与顺序页循环一致。
template <int kF32Sp>
__global__ void sage_attn_segment(const int8_t *__restrict__ K, const int8_t *__restrict__ V,
                                  const __half *__restrict__ sK, const __half *__restrict__ sV,
                                  const float *__restrict__ schK, const float *__restrict__ Q,
                                  float *__restrict__ Oraw, float *__restrict__ l_out, float *__restrict__ m_out,
                                  int *__restrict__ valid_out, uint8_t *__restrict__ P8out, int n, int nq, int np,
                                  int causal, int gqa, int page_lo, int page_hi) {
    const int q = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    if (gqa < 1) gqa = 1;
    const int p = (!causal || nq == gqa) ? (n - 1) : (q / gqa);
    const size_t row = (size_t)h * nq + q;

    __shared__ float qv[256];
    __shared__ int8_t q8[256];
    __shared__ __half sQ[4];
    __shared__ float y[4][64];
    __shared__ float S[64];
    __shared__ float e[64];
    __shared__ float Os[256];
    __shared__ float red[256];
    __shared__ float m_s, r_s, l_s;
    __shared__ int m_valid;

    prep_q(Q + row * kD, schK + (size_t)h * kD, qv, q8, sQ);
    if (threadIdx.x == 0) {
        m_valid = 0;
        l_s = 0.f;
        m_s = 0.f;
        r_s = 1.f;
    }
    Os[threadIdx.x] = 0.f;
    __syncthreads();

    const int8_t *Kb = K + (size_t)h * np * 4 * 64 * 64;
    const int8_t *Vb = V + (size_t)h * np * 4 * 64 * 64;
    const __half *sKb = sK + (size_t)h * np * 4 * 64;
    const __half *sVb = sV + (size_t)h * np * 4 * 64;
    uint8_t *P8row = P8out ? P8out + row * np * 256 : nullptr;

    for (int page = page_lo; page < page_hi && page < np; ++page) {
        int t0 = page * 64;
        if (t0 >= n || t0 > p) break;
        compute_qk(Kb, sKb, q8, sQ, page, n, p, nullptr, 0, 0, y, S);
        float M = reduce_max_64(S, red);
        if (threadIdx.x == 0) {
            float r, m_new;
            if (!m_valid) {
                m_new = M;
                r = 0.f;
            } else if (M > m_s + kTau) {
                m_new = M;
                r = exp2f(m_s - m_new);
            } else {
                m_new = m_s;
                r = 1.f;
            }
            r_s = r;
            m_s = m_new;
            m_valid = 1;
        }
        __syncthreads();
        if (threadIdx.x < 64) {
            int t = t0 + threadIdx.x;
            bool vis = t < n && t <= p;
            e[threadIdx.x] = vis ? exp2f(S[threadIdx.x] - m_s) : 0.f;
        }
        __syncthreads();
        float sum_e = reduce_sum_64(e, red);
        if (threadIdx.x == 0) l_s = __fadd_rn(__fmul_rn(l_s, r_s), sum_e);
        __syncthreads();
        uint8_t *p8page = P8row ? P8row + (size_t)page * 256 : nullptr;
        p8_pv(Vb, sVb, page, e, r_s, Os, p8page, red, kF32Sp);
    }

    Oraw[row * kD + threadIdx.x] = Os[threadIdx.x];
    if (threadIdx.x == 0) {
        l_out[row] = l_s;
        m_out[row] = m_s;
        valid_out[row] = m_valid;
    }
}

// m = max m_i；l、O 乘 2^(m_i − m) 后相加，再做收尾。
__global__ void sage_merge_finish(const float *__restrict__ Oseg, const float *__restrict__ lseg,
                                  const float *__restrict__ mseg, const int *__restrict__ vseg,
                                  const float *__restrict__ schV, float *__restrict__ O, int nseg, int nq) {
    const int q = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const size_t row = (size_t)h * nq + q;
    __shared__ float Os[256];
    __shared__ float m_s, l_s;

    float local_m = kNeg;
    int any = 0;
    for (int s = 0; s < nseg; ++s) {
        size_t sr = ((size_t)s * gridDim.y + h) * nq + q;
        if (vseg[sr]) {
            local_m = any ? fmaxf(local_m, mseg[sr]) : mseg[sr];
            any = 1;
        }
    }
    if (threadIdx.x == 0) {
        m_s = any ? local_m : 0.f;
        l_s = 0.f;
    }
    Os[threadIdx.x] = 0.f;
    __syncthreads();
    if (any) {
        for (int s = 0; s < nseg; ++s) {
            size_t sr = ((size_t)s * gridDim.y + h) * nq + q;
            if (!vseg[sr]) continue;
            float r = exp2f(mseg[sr] - m_s);
            if (threadIdx.x == 0) l_s += lseg[sr] * r;
            Os[threadIdx.x] += Oseg[sr * kD + threadIdx.x] * r;
        }
    }
    __syncthreads();
    finish_o(Os, l_s, schV + (size_t)h * kD, O + row * kD);
}

__global__ void round_bf16(float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __bfloat162float(__float2bfloat16(x[i]));
}

__global__ void hadamard_k(const float *K, float *Kh, int n) {
    int h = (int)blockIdx.y;
    int t = (int)blockIdx.x;
    __shared__ float a[256];
    size_t off = ((size_t)h * n + t) * 256;
    a[threadIdx.x] = K[off + threadIdx.x];
    __syncthreads();
    fwht256(a);
    Kh[off + threadIdx.x] = a[threadIdx.x];
}

__global__ void hadamard_v(const float *V, float *Vh, int n) {
    int h = (int)blockIdx.y;
    int t = (int)blockIdx.x;
    __shared__ float a[64];
    size_t off = ((size_t)h * n + t) * 256;
    for (int g = 0; g < 4; ++g) {
        if (threadIdx.x < 64) a[threadIdx.x] = V[off + g * 64 + threadIdx.x];
        __syncthreads();
        fwht64(a);
        if (threadIdx.x < 64) Vh[off + g * 64 + threadIdx.x] = a[threadIdx.x];
        __syncthreads();
    }
}

__device__ int page_row_lim(int n, int h, const int *n_lim, int n_kv_heads) {
    if (!n_lim) return n;
    int b = n_kv_heads > 0 ? h / n_kv_heads : 0;
    int lim = n_lim[b];
    if (lim < 0) lim = 0;
    if (lim > n) lim = n;
    return lim;
}

__global__ void kernel_z(const float *Kh, float *z, int n, const int *n_lim = nullptr, int n_kv_heads = 1) {
    int h = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    int lim = page_row_lim(n, h, n_lim, n_kv_heads);
    const float *base = Kh + (size_t)h * n * 256;
    float s = 0.f;
    for (int t = 0; t < lim; ++t) s += base[(size_t)t * 256 + d];
    z[h * 256 + d] = lim > 0 ? s / (float)lim : 0.f;
}

__global__ void kernel_sch(const float *X, const float *z, float *sch, int n, int use_z, const int *n_lim = nullptr, int n_kv_heads = 1) {
    int h = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    int lim = page_row_lim(n, h, n_lim, n_kv_heads);
    const float *base = X + (size_t)h * n * 256;
    float zd = (use_z && z) ? z[h * 256 + d] : 0.f;
    float a = 0.f;
    for (int t = 0; t < lim; ++t) a = fmaxf(a, fabsf(base[(size_t)t * 256 + d] - zd));
    a = fmaxf(a, 1e-6f);
    __shared__ float logs[256];
    logs[d] = logf(a);
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (d < s) logs[d] += logs[d + s];
        __syncthreads();
    }
    float abar = expf(logs[0] * (1.f / 256.f));
    float sc = a / abar;
    if (sc < 0.125f) sc = 0.125f;
    if (sc > 8.f) sc = 8.f;
    sch[h * 256 + d] = sc;
}

__global__ void fill_const(float *x, int n, float v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = v;
}

__global__ void kernel_row_sum(const float *X, float *sum, int n, const int *n_lim = nullptr, int n_kv_heads = 1) {
    int h = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    int lim = page_row_lim(n, h, n_lim, n_kv_heads);
    const float *base = X + (size_t)h * n * 256;
    float s = 0.f;
    for (int t = 0; t < lim; ++t) s += base[(size_t)t * 256 + d];
    sum[(size_t)h * 256 + d] = s;
}

__global__ void kernel_row_amax(const float *X, const float *z, float *amax, int n, int use_z, const int *n_lim = nullptr, int n_kv_heads = 1) {
    int h = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    int lim = page_row_lim(n, h, n_lim, n_kv_heads);
    float zd = (use_z && z) ? z[(size_t)h * 256 + d] : 0.f;
    const float *base = X + (size_t)h * n * 256;
    float a = 0.f;
    for (int t = 0; t < lim; ++t) a = fmaxf(a, fabsf(base[(size_t)t * 256 + d] - zd));
    amax[(size_t)h * 256 + d] = a;
}

__global__ void copy_layer_calib(const float *src, float *dst, int n_kv, int n_batch) {
    int h = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    int kv = h % n_kv;
    dst[(size_t)h * 256 + d] = src[(size_t)kv * 256 + d];
}

__global__ void pack_kv(const float *Kh, const float *Vh, const float *z, const float *schK,
                        const float *schV, int8_t *K8, int8_t *V8, __half *sK, __half *sV, int n,
                        int np, int t_base, const int *n_stored, int n_kv_heads, int row_sv, const int *n_use) {
    int h = (int)blockIdx.y;
    int t = t_base + (int)blockIdx.x;
    if (t >= n) return;
    // 已写入的 token 不重打。n_use 是 mask 里真正可见的长度，填出来的空位不写。
    // 整块同一 t，可以在任何 syncthreads 之前返回。
    if (n_use) {
        int b = n_kv_heads > 0 ? h / n_kv_heads : 0;
        if (t >= n_use[b]) return;
    }
    if (n_stored) {
        int b = n_kv_heads > 0 ? h / n_kv_heads : 0;
        if (t < n_stored[b]) return;
    }
    __shared__ float vk[256];
    __shared__ float vv[256];
    __shared__ int8_t ck[256];
    __shared__ int8_t cv[256];
    __shared__ __half sck[4];
    __shared__ __half scv[4];

    size_t off = ((size_t)h * n + t) * 256;
    float zd = z[h * 256 + threadIdx.x];
    float sk = schK[h * 256 + threadIdx.x];
    float sv = schV[h * 256 + threadIdx.x];
    vk[threadIdx.x] = (Kh[off + threadIdx.x] - zd) / sk;
    vv[threadIdx.x] = Vh[off + threadIdx.x] / sv;
    __syncthreads();
    for (int g = 0; g < 4; ++g) quant_s8_64(vk + g * 64, ck + g * 64, &sck[g]);
    if (row_sv) {
        quant_s8_256(vv, cv, &scv[0]);
        if (threadIdx.x == 0) {
            scv[1] = scv[0];
            scv[2] = scv[0];
            scv[3] = scv[0];
        }
        __syncthreads();
    } else {
        for (int g = 0; g < 4; ++g) quant_s8_64(vv + g * 64, cv + g * 64, &scv[g]);
    }

    int page = t >> 6;
    int u = t & 63;
    int g = threadIdx.x >> 6;
    int i = threadIdx.x & 63;
    size_t koff = ((size_t)h * np + page) * (4 * 64 * 64) + ((size_t)g * 64 + i) * 64 + u;
    size_t voff = ((size_t)h * np + page) * (4 * 64 * 64) + ((size_t)g * 64 + u) * 64 + i;
    K8[koff] = ck[threadIdx.x];
    V8[voff] = cv[threadIdx.x];
    if (i == 0) {
        size_t soff = ((size_t)h * np + page) * (4 * 64) + g * 64 + u;
        sK[soff] = sck[g];
        sV[soff] = scv[g];
    }
}

// 每个 token 一份哈希，覆盖该 batch 下全部 KV head 的 K 和 V。
// 前缀相同就停在第一个不同的 token，后面的码字重打，前面的不动。
__global__ void page_tok_hash(const float *Kh, const float *Vh, uint64_t *hash, int n_kv, int n_kv_heads, int cap) {
    const int b = (int)blockIdx.y;
    const int t = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (t >= n_kv) return;
    uint64_t hsh = 1469598103934665603ull;
    for (int kv = 0; kv < n_kv_heads; ++kv) {
        const size_t base = (((size_t)b * (size_t)n_kv_heads + kv) * (size_t)n_kv + t) * 256;
        for (int which = 0; which < 2; ++which) {
            const float *x = (which ? Vh : Kh) + base;
            for (int d = 0; d < 256; ++d) {
                uint32_t bits = __float_as_uint(x[d]);
                hsh ^= (uint64_t)bits + (uint64_t)d * 0x9e3779b97f4a7c15ull;
                hsh *= 1099511628211ull;
            }
        }
    }
    hash[(size_t)b * (size_t)cap + t] = hsh;
}

__global__ void page_cache_cut(const uint64_t *saved, const uint64_t *cur, int *n_stored, const int *n_use, int cap) {
    const int b = (int)blockIdx.x;
    const int nuse = n_use[b];
    const int stored = n_stored[b];
    int lim = stored < nuse ? stored : nuse;
    if (lim < 0) lim = 0;
    __shared__ int cut;
    if (threadIdx.x == 0) cut = lim;
    __syncthreads();
    for (int t = (int)threadIdx.x; t < lim; t += (int)blockDim.x) {
        if (saved[(size_t)b * (size_t)cap + t] != cur[(size_t)b * (size_t)cap + t]) atomicMin(&cut, t);
    }
    __syncthreads();
    if (threadIdx.x == 0) n_stored[b] = nuse <= 0 ? 0 : cut;
}

__global__ void page_cache_store_hash(uint64_t *saved, const uint64_t *cur, int *n_stored, const int *n_use, int cap) {
    const int b = (int)blockIdx.x;
    const int nuse = n_use[b];
    for (int t = (int)threadIdx.x; t < nuse; t += (int)blockDim.x) {
        saved[(size_t)b * (size_t)cap + t] = cur[(size_t)b * (size_t)cap + t];
    }
    if (threadIdx.x == 0) n_stored[b] = nuse > 0 ? nuse : 0;
}

__global__ void page_hash_move(const uint64_t *src, uint64_t *dst, int cap_old, int cap_new, int n_move) {
    const int b = (int)blockIdx.x;
    for (int t = (int)threadIdx.x; t < n_move; t += (int)blockDim.x) {
        dst[(size_t)b * (size_t)cap_new + t] = src[(size_t)b * (size_t)cap_old + t];
    }
}

__global__ void fp32_qk(const float *Q, const float *K, float *S, int n, int nq, int causal, int gqa) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int q = (int)blockIdx.y;
    int h = (int)blockIdx.z;
    if (t >= n || q >= nq) return;
    if (gqa < 1) gqa = 1;
    int p = (!causal || nq == gqa) ? (n - 1) : (q / gqa);
    size_t qoff = ((size_t)h * nq + q) * 256;
    size_t koff = ((size_t)h * n + t) * 256;
    float acc = kNeg;
    if (t <= p) {
        acc = 0.f;
        for (int d = 0; d < 256; ++d) acc += Q[qoff + d] * K[koff + d];
        acc *= kAlpha;
    }
    S[((size_t)h * nq + q) * n + t] = acc;
}

__global__ void fp32_softmax(float *S, int n, int nq) {
    int q = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    float *row = S + ((size_t)h * nq + q) * n;
    __shared__ float red[256];
    float local = kNeg;
    for (int t = threadIdx.x; t < n; t += 256) local = fmaxf(local, row[t]);
    red[threadIdx.x] = local;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    float m = red[0];
    __syncthreads();
    float sum = 0.f;
    for (int t = threadIdx.x; t < n; t += 256) {
        float e = (row[t] < -1.0e20f) ? 0.f : expf(row[t] - m);
        row[t] = e;
        sum += e;
    }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float inv = (red[0] > 0.f) ? (1.f / red[0]) : 0.f;
    for (int t = threadIdx.x; t < n; t += 256) row[t] *= inv;
}

__global__ void fp32_pv(const float *P, const float *V, float *O, int n, int nq) {
    int q = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    int d = (int)threadIdx.x;
    const float *prow = P + ((size_t)h * nq + q) * n;
    const float *Vh = V + (size_t)h * n * 256;
    float acc = 0.f;
    for (int t = 0; t < n; ++t) acc += prow[t] * Vh[(size_t)t * 256 + d];
    O[((size_t)h * nq + q) * 256 + d] = acc;
}

#ifndef REEX_SAGE_PAGE_LIB
// ---------------- host reference ----------------

static float fp16_round(float x) { return __half2float(__float2half(x)); }

static void fwht_host(float *a, int n, float scale) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                float x = a[i + j];
                float y = a[i + j + len];
                a[i + j] = x + y;
                a[i + j + len] = x - y;
            }
        }
    }
    for (int i = 0; i < n; ++i) a[i] *= scale;
}

static void quant_s8_host(const float *v, int8_t *code, float *scale) {
    float amax = 0.f, ss = 0.f;
    for (int i = 0; i < 64; ++i) {
        amax = std::max(amax, fabsf(v[i]));
        ss += v[i] * v[i];
    }
    float rms = sqrtf(ss * (1.f / 64.f));
    float used = amax;
    if (rms > 0.f && amax > 6.f * rms) used = 6.f * rms;
    float sc = std::max(used * (1.f / 127.f), kTiny);
    sc = fp16_round(sc);
    *scale = sc;
    for (int i = 0; i < 64; ++i) {
        int c = (int)rintf(v[i] / sc);
        if (c > 127) c = 127;
        if (c < -127) c = -127;
        code[i] = (int8_t)c;
    }
}

static void test_p8_example() {
    auto run = [](bool via_fp16) {
        struct G {
            float e0, e1, sv0, sv1;
        } gs[2] = {{2.f, 1.f, 0.50f, 0.20f}, {2.f, 1.f, 0.10f, 0.60f}};
        int expect[2][2] = {{255, 51}, {85, 255}};
        bool ok = true;
        for (int g = 0; g < 2; ++g) {
            float p0 = gs[g].e0 * gs[g].sv0;
            float p1 = gs[g].e1 * gs[g].sv1;
            float pmax = std::max(p0, p1);
            float sp = std::max(pmax / 255.f, kTiny);
            if (via_fp16) sp = fp16_round(sp);
            int c0 = std::min(255, std::max(0, (int)rintf(p0 / sp)));
            int c1 = std::min(255, std::max(0, (int)rintf(p1 / sp)));
            if (c0 != expect[g][0] || c1 != expect[g][1]) ok = false;
            printf("  P8 例子 g%d %s: sP=%.8g code=[%d,%d] 期望=[%d,%d]\n", g,
                   via_fp16 ? "fp16" : "fp32", sp, c0, c1, expect[g][0], expect[g][1]);
        }
        return ok;
    };
    bool a = run(false);
    bool b = run(true);
    printf("[单元] 第 3.4 节 P8 数值例子  fp32=%s  fp16=%s\n", a ? "PASS" : "FAIL", b ? "PASS" : "FAIL");
}

// 第 5.4 节的两页例子。延迟折算：第 2 页最大值 3 不超过 2+8，r 保持 1，l、O 是整行基准的 2 倍。
static void test_online_softmax() {
    float m = 0.f, l = 0.f, O[4] = {};
    int valid = 0;
    auto page = [&](float s0, float s1, int base) {
        float M = std::max(s0, s1);
        float r, m_new;
        if (!valid) {
            m_new = M;
            r = 0.f;
        } else if (M > m + kTau) {
            m_new = M;
            r = exp2f(m - m_new);
        } else {
            m_new = m;
            r = 1.f;
        }
        float e0 = exp2f(s0 - m_new);
        float e1 = exp2f(s1 - m_new);
        l = l * r + e0 + e1;
        for (int i = 0; i < 4; ++i) O[i] *= r;
        O[base] += e0;
        O[base + 1] += e1;
        m = m_new;
        valid = 1;
        return r;
    };
    page(2.f, 1.f, 0);
    float r1 = page(3.f, 0.f, 2);
    float w[4] = {exp2f(2.f - 3.f), exp2f(1.f - 3.f), exp2f(0.f), exp2f(0.f - 3.f)};
    float sw = w[0] + w[1] + w[2] + w[3];
    float gap = 0.f;
    for (int i = 0; i < 4; ++i) gap = std::max(gap, fabsf(O[i] / l - w[i] / sw));
    bool ok = fabsf(m - 2.f) < 1e-6f && fabsf(r1 - 1.f) < 1e-6f && fabsf(l - 3.75f) < 1e-5f &&
              fabsf(O[0] - 1.f) < 1e-5f && fabsf(O[1] - 0.5f) < 1e-5f && fabsf(O[2] - 2.f) < 1e-5f &&
              fabsf(O[3] - 0.25f) < 1e-5f && gap < 1e-6f;
    printf("[单元] 第 5.4 节在线 Softmax 延迟折算  m=%.0f r=%.0f l=%.2f  与整行 O/l 差=%.3e %s\n", m, r1, l,
           gap, ok ? "PASS" : "FAIL");
    if (!ok) exit(1);
}

// 两页拆成两段再按第 6.3 节合并，O/l 与延迟折算相同。
static void test_segment_merge() {
    const float m0 = 2.f, l0 = 1.5f, O0[4] = {1.f, 0.5f, 0.f, 0.f};
    const float m1 = 3.f, l1 = 1.125f, O1[4] = {0.f, 0.f, 1.f, 0.125f};
    const float m = std::max(m0, m1);
    const float r0 = exp2f(m0 - m);
    const float r1 = exp2f(m1 - m);
    const float l = l0 * r0 + l1 * r1;
    float O[4];
    for (int i = 0; i < 4; ++i) O[i] = O0[i] * r0 + O1[i] * r1;
    float w[4] = {exp2f(2.f - 3.f), exp2f(1.f - 3.f), exp2f(0.f), exp2f(0.f - 3.f)};
    float sw = w[0] + w[1] + w[2] + w[3];
    float gap = 0.f;
    for (int i = 0; i < 4; ++i) gap = std::max(gap, fabsf(O[i] / l - w[i] / sw));
    bool ok = fabsf(l - 1.875f) < 1e-5f && fabsf(O[0] - 0.5f) < 1e-5f && fabsf(O[2] - 1.f) < 1e-5f &&
              gap < 1e-6f;
    printf("[单元] 第 6.3 节分段合并  l=%.3f O/l 差=%.3e %s\n", l, gap, ok ? "PASS" : "FAIL");
    if (!ok) exit(1);
}

static void test_fwht_host() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    float a[256], b[256];
    for (int i = 0; i < 256; ++i) a[i] = nd(rng);
    memcpy(b, a, sizeof(a));
    fwht_host(b, 256, 1.f / 16.f);
    fwht_host(b, 256, 1.f / 16.f);
    float m = 0.f;
    for (int i = 0; i < 256; ++i) m = std::max(m, fabsf(a[i] - b[i]));
    printf("[单元] H256 两次往返 maxAbs=%.3e %s\n", m, m < 1e-4f ? "PASS" : "FAIL");
    if (m >= 1e-4f) exit(1);
}

struct Metrics {
    double rel = 0, cos = 0, row_cos = 0, amax = 0;
};

static Metrics compare_mat(const float *got, const float *ref, int rows, int dim) {
    double diff = 0, nb = 0, dot = 0, na = 0, amax = 0, row_sum = 0;
    int nrows = 0;
    for (int r = 0; r < rows; ++r) {
        double rd = 0, rna = 0, rnb = 0, rdot = 0;
        for (int d = 0; d < dim; ++d) {
            double gv = got[r * dim + d];
            double rv = ref[r * dim + d];
            double e = gv - rv;
            diff += e * e;
            na += gv * gv;
            nb += rv * rv;
            dot += gv * rv;
            rd += e * e;
            rna += gv * gv;
            rnb += rv * rv;
            rdot += gv * rv;
            amax = std::max(amax, fabs(e));
        }
        if (rna > 0 && rnb > 0) {
            row_sum += rdot / sqrt(rna * rnb);
            nrows++;
        }
    }
    Metrics m;
    m.rel = (nb > 0) ? sqrt(diff / nb) : sqrt(diff);
    m.cos = (na > 0 && nb > 0) ? dot / sqrt(na * nb) : 0;
    m.row_cos = nrows ? row_sum / nrows : 0;
    m.amax = amax;
    return m;
}

static void prep_q_host(const float *Q, const float *schK, int8_t *q8, float *sQ) {
    float qh[256];
    memcpy(qh, Q, sizeof(qh));
    fwht_host(qh, 256, 1.f / 16.f);
    for (int d = 0; d < 256; ++d) qh[d] *= kCQ * schK[d];
    for (int g = 0; g < 4; ++g) quant_s8_host(qh + g * 64, q8 + g * 64, &sQ[g]);
}

static void scores_host(const int8_t *q8, const float *sQ, const int8_t *K8, const std::vector<float> &sK,
                        int n, int p, int np, float *S) {
    for (int t = 0; t < n; ++t) {
        if (t > p) {
            S[t] = kNeg;
            continue;
        }
        int page = t >> 6;
        int u = t & 63;
        float accs = 0.f;
        float y[4];
        for (int g = 0; g < 4; ++g) {
            int sum = 0;
            for (int i = 0; i < 64; ++i) {
                size_t off = ((size_t)page * 4 + g) * 64 * 64 + (size_t)i * 64 + u;
                sum += (int)q8[g * 64 + i] * (int)K8[off];
            }
            float sk = sK[((size_t)page * 4 + g) * 64 + u];
            y[g] = sQ[g] * sk * (float)sum;
        }
        accs = (y[0] + y[1]) + (y[2] + y[3]);
        // Match the device order ((y0+y1)+y2)+y3.
        accs = ((y[0] + y[1]) + y[2]) + y[3];
        (void)page;
        (void)np;
        S[t] = accs;
    }
}

static void page_host(const int8_t *q8, const float *sQ, const int8_t *K8, const int8_t *V8,
                      const std::vector<float> &sK, const std::vector<float> &sV, const float *schV, int n,
                      int p, float *O) {
    int np = div_up(n, 64);
    std::vector<float> S(64);
    float m = 0.f;
    int m_valid = 0;
    float l = 0.f;
    std::vector<float> acc(256, 0.f);
    for (int page = 0; page < np; ++page) {
        int t0 = page * 64;
        if (t0 >= n || t0 > p) break;
        for (int u = 0; u < 64; ++u) {
            int t = t0 + u;
            if (!(t < n && t <= p)) {
                S[u] = kNeg;
                continue;
            }
            float y[4];
            for (int g = 0; g < 4; ++g) {
                int sum = 0;
                for (int i = 0; i < 64; ++i) {
                    size_t off = ((size_t)page * 4 + g) * 64 * 64 + (size_t)i * 64 + u;
                    sum += (int)q8[g * 64 + i] * (int)K8[off];
                }
                float sk = sK[((size_t)page * 4 + g) * 64 + u];
                y[g] = sQ[g] * sk * (float)sum;
            }
            S[u] = ((y[0] + y[1]) + y[2]) + y[3];
        }
        float M = kNeg;
        for (int u = 0; u < 64; ++u) {
            int t = t0 + u;
            if (t < n && t <= p) M = std::max(M, S[u]);
        }
        float r, m_new;
        if (!m_valid) {
            m_new = M;
            r = 0.f;
        } else if (M > m + kTau) {
            m_new = M;
            r = exp2f(m - m_new);
        } else {
            m_new = m;
            r = 1.f;
        }
        m = m_new;
        m_valid = 1;
        float e[64];
        float sum_e = 0.f;
        for (int u = 0; u < 64; ++u) {
            int t = t0 + u;
            e[u] = (t < n && t <= p) ? exp2f(S[u] - m) : 0.f;
            sum_e += e[u];
        }
        l = l * r + sum_e;
        for (int d = 0; d < 256; ++d) acc[d] *= r;
        for (int g = 0; g < 4; ++g) {
            float pmax = 0.f;
            float pg[64];
            for (int u = 0; u < 64; ++u) {
                float sv = sV[((size_t)page * 4 + g) * 64 + u];
                pg[u] = e[u] * sv;
                pmax = std::max(pmax, pg[u]);
            }
            if (!(pmax > 0.f)) continue;
            float sp = fp16_round(std::max(pmax * (1.f / 255.f), kTiny));
            int P8[64];
            for (int u = 0; u < 64; ++u) {
                int c = (int)rintf(pg[u] / sp);
                if (c > 255) c = 255;
                if (c < 0) c = 0;
                P8[u] = c;
            }
            for (int ch = 0; ch < 64; ++ch) {
                int isum = 0;
                for (int u = 0; u < 64; ++u) {
                    size_t off = ((size_t)page * 4 + g) * 64 * 64 + (size_t)u * 64 + ch;
                    isum += P8[u] * (int)V8[off];
                }
                acc[g * 64 + ch] += sp * (float)isum;
            }
        }
    }
    float inv = (l > 0.f) ? (1.f / l) : 0.f;
    for (int d = 0; d < 256; ++d) acc[d] *= inv * schV[d];
    for (int g = 0; g < 4; ++g) fwht_host(acc.data() + g * 64, 64, 1.f / 8.f);
    for (int d = 0; d < 256; ++d) O[d] = __bfloat162float(__float2bfloat16(acc[d]));
}

static void fp32_host_one(const float *Q, const float *K, const float *V, int n, int p, float *O) {
    std::vector<float> e(n);
    float m = kNeg;
    for (int t = 0; t <= p && t < n; ++t) {
        float s = 0.f;
        for (int d = 0; d < 256; ++d) s += Q[d] * K[(size_t)t * 256 + d];
        e[t] = s * kAlpha;
        m = std::max(m, e[t]);
    }
    float sum = 0.f;
    for (int t = 0; t <= p && t < n; ++t) {
        e[t] = expf(e[t] - m);
        sum += e[t];
    }
    float inv = sum > 0.f ? 1.f / sum : 0.f;
    for (int d = 0; d < 256; ++d) O[d] = 0.f;
    for (int t = 0; t <= p && t < n; ++t) {
        float w = e[t] * inv;
        for (int d = 0; d < 256; ++d) O[d] += w * V[(size_t)t * 256 + d];
    }
}

struct CaseCfg {
    const char *name;
    int n;
    int nq;
    int heads;
    int causal;
    int calib;  // 1: in-sample z / s_ch, 0: z=0 s_ch=1
    int sharp;  // plant a matching key so softmax is peaked
    int seed;
    int gqa;  // 0 或 1：每个 Q 行一个位置；>1：G 个 Q head 共用本 KV head
};

static void fill_inputs(CaseCfg c, std::vector<float> &Q, std::vector<float> &K, std::vector<float> &V) {
    std::mt19937 rng(c.seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    Q.assign((size_t)c.heads * c.nq * kD, 0.f);
    K.assign((size_t)c.heads * c.n * kD, 0.f);
    V.assign((size_t)c.heads * c.n * kD, 0.f);
    for (float &x : Q) x = nd(rng);
    for (float &x : K) x = nd(rng);
    for (float &x : V) x = nd(rng);
    if (!c.sharp) return;
    for (int h = 0; h < c.heads; ++h) {
        for (int q = 0; q < c.nq; ++q) {
            int t = query_pos(q, c.n, c.nq, c.gqa, c.causal);
            float *qq = Q.data() + ((size_t)h * c.nq + q) * kD;
            float *kk = K.data() + ((size_t)h * c.n + t) * kD;
            for (int d = 0; d < kD; ++d) kk[d] = qq[d] * 4.f;
        }
    }
}

struct DevBuf {
    int8_t *K8 = nullptr, *V8 = nullptr;
    __half *sK = nullptr, *sV = nullptr;
    float *Q = nullptr, *K = nullptr, *V = nullptr;
    float *Kh = nullptr, *Vh = nullptr;
    float *z = nullptr, *schK = nullptr, *schV = nullptr;
    float *Opage = nullptr, *Ofull = nullptr, *Ofp = nullptr;
    float *Swork = nullptr;
    uint8_t *Ppage = nullptr, *Pfull = nullptr;
    int n = 0, nq = 0, heads = 0, np = 0, gqa = 1, causal = 1;

    void alloc(int n_, int nq_, int heads_) {
        n = n_;
        nq = nq_;
        heads = heads_;
        np = div_up(n, 64);
        size_t tok = (size_t)heads * n * kD;
        size_t qq = (size_t)heads * nq * kD;
        size_t sl = (size_t)heads * np * 4 * 64 * 64;
        size_t sc = (size_t)heads * np * 4 * 64;
        size_t ch = (size_t)heads * kD;
        CUDA_CHECK(cudaMalloc(&Q, qq * 4));
        CUDA_CHECK(cudaMalloc(&K, tok * 4));
        CUDA_CHECK(cudaMalloc(&V, tok * 4));
        CUDA_CHECK(cudaMalloc(&Kh, tok * 4));
        CUDA_CHECK(cudaMalloc(&Vh, tok * 4));
        CUDA_CHECK(cudaMalloc(&z, ch * 4));
        CUDA_CHECK(cudaMalloc(&schK, ch * 4));
        CUDA_CHECK(cudaMalloc(&schV, ch * 4));
        CUDA_CHECK(cudaMalloc(&K8, sl));
        CUDA_CHECK(cudaMalloc(&V8, sl));
        CUDA_CHECK(cudaMalloc(&sK, sc * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&sV, sc * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&Opage, qq * 4));
        CUDA_CHECK(cudaMalloc(&Ofull, qq * 4));
        CUDA_CHECK(cudaMalloc(&Ofp, qq * 4));
        CUDA_CHECK(cudaMemset(K8, 0, sl));
        CUDA_CHECK(cudaMemset(V8, 0, sl));
    }
    void alloc_cmp() {
        size_t sw = (size_t)heads * nq * n;
        size_t p8 = (size_t)heads * nq * np * 256;
        CUDA_CHECK(cudaMalloc(&Swork, sw * 4));
        CUDA_CHECK(cudaMalloc(&Ppage, p8));
        CUDA_CHECK(cudaMalloc(&Pfull, p8));
        CUDA_CHECK(cudaMemset(Swork, 0, sw * 4));
    }
    ~DevBuf() {
        cudaFree(K8);
        cudaFree(V8);
        cudaFree(sK);
        cudaFree(sV);
        cudaFree(Q);
        cudaFree(K);
        cudaFree(V);
        cudaFree(Kh);
        cudaFree(Vh);
        cudaFree(z);
        cudaFree(schK);
        cudaFree(schV);
        cudaFree(Opage);
        cudaFree(Ofull);
        cudaFree(Ofp);
        cudaFree(Swork);
        cudaFree(Ppage);
        cudaFree(Pfull);
    }
};

static void upload_and_pack(DevBuf &d, const std::vector<float> &Q, const std::vector<float> &K,
                            const std::vector<float> &V, int calib) {
    CUDA_CHECK(cudaMemcpy(d.Q, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.K, K.data(), K.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.V, V.data(), V.size() * 4, cudaMemcpyHostToDevice));
    int nqkv = d.heads * d.nq * kD;
    int nkv = d.heads * d.n * kD;
    round_bf16<<<div_up(nqkv, 256), 256>>>(d.Q, nqkv);
    round_bf16<<<div_up(nkv, 256), 256>>>(d.K, nkv);
    round_bf16<<<div_up(nkv, 256), 256>>>(d.V, nkv);
    CUDA_LAUNCH();
    hadamard_k<<<dim3(d.n, d.heads), 256>>>(d.K, d.Kh, d.n);
    hadamard_v<<<dim3(d.n, d.heads), 256>>>(d.V, d.Vh, d.n);
    CUDA_LAUNCH();
    if (calib) {
        kernel_z<<<d.heads, 256>>>(d.Kh, d.z, d.n);
        kernel_sch<<<d.heads, 256>>>(d.Kh, d.z, d.schK, d.n, 1);
        kernel_sch<<<d.heads, 256>>>(d.Vh, nullptr, d.schV, d.n, 0);
    } else {
        CUDA_CHECK(cudaMemset(d.z, 0, (size_t)d.heads * kD * 4));
        fill_const<<<div_up(d.heads * kD, 256), 256>>>(d.schK, d.heads * kD, 1.f);
        fill_const<<<div_up(d.heads * kD, 256), 256>>>(d.schV, d.heads * kD, 1.f);
    }
    CUDA_LAUNCH();
    pack_kv<<<dim3(d.n, d.heads), 256>>>(d.Kh, d.Vh, d.z, d.schK, d.schV, d.K8, d.V8, d.sK, d.sV, d.n,
                                         d.np, 0, nullptr, 1, 0, nullptr);
    CUDA_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
}

static void launch_page(DevBuf &d, int causal, uint8_t *p8) {
    sage_attn<1><<<dim3(d.nq, d.heads), 256>>>(d.K8, d.V8, d.sK, d.sV, d.schK, d.schV, d.Q, d.Opage,
                                                nullptr, p8, d.n, d.nq, d.np, causal, d.gqa, nullptr, 0, 0, 0);
    CUDA_LAUNCH();
}

static void launch_page_f32sp(DevBuf &d, int causal, uint8_t *p8) {
    sage_attn<1, 1><<<dim3(d.nq, d.heads), 256>>>(d.K8, d.V8, d.sK, d.sV, d.schK, d.schV, d.Q, d.Opage,
                                                   nullptr, p8, d.n, d.nq, d.np, causal, d.gqa, nullptr, 0, 0, 0);
    CUDA_LAUNCH();
}

static void launch_full(DevBuf &d, int causal) {
    sage_attn<0><<<dim3(d.nq, d.heads), 256>>>(d.K8, d.V8, d.sK, d.sV, d.schK, d.schV, d.Q, d.Ofull, d.Swork,
                                                d.Pfull, d.n, d.nq, d.np, causal, d.gqa, nullptr, 0, 0, 0);
    CUDA_LAUNCH();
}

static void launch_fp32(DevBuf &d, int causal) {
    fp32_qk<<<dim3(div_up(d.n, 128), d.nq, d.heads), 128>>>(d.Q, d.K, d.Swork, d.n, d.nq, causal, d.gqa);
    CUDA_LAUNCH();
    fp32_softmax<<<dim3(d.nq, d.heads), 256>>>(d.Swork, d.n, d.nq);
    CUDA_LAUNCH();
    fp32_pv<<<dim3(d.nq, d.heads), 256>>>(d.Swork, d.V, d.Ofp, d.n, d.nq);
    CUDA_LAUNCH();
}

static float time_ms(void (*fn)(DevBuf &, int, uint8_t *), DevBuf &d, int causal, int warmup, int reps) {
    for (int i = 0; i < warmup; ++i) fn(d, causal, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    CUDA_CHECK(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i) fn(d, causal, nullptr);
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / reps;
}

static float time_fp32_ms(DevBuf &d, int causal, int warmup, int reps) {
    for (int i = 0; i < warmup; ++i) launch_fp32(d, causal);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    CUDA_CHECK(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i) launch_fp32(d, causal);
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / reps;
}

static int case_gqa(CaseCfg c) { return c.gqa < 1 ? 1 : c.gqa; }

static void run_accuracy(CaseCfg c) {
    const int gqa = case_gqa(c);
    if (c.causal && c.nq != gqa && c.nq != c.n * gqa) {
        fprintf(stderr, "causal 要求 decode 的 nq==gqa，或 prefill 的 nq==n*gqa\n");
        exit(1);
    }
    printf("\n== 精度 %s  n=%d nq=%d gqa=%d heads=%d %s %s ==\n", c.name, c.n, c.nq, gqa, c.heads,
           c.causal ? "causal" : "全可见", c.calib ? "样本内 z/s_ch" : "z=0 s_ch=1");
    std::vector<float> Q, K, V;
    fill_inputs(c, Q, K, V);
    DevBuf d;
    d.gqa = gqa;
    d.causal = c.causal;
    d.alloc(c.n, c.nq, c.heads);
    d.alloc_cmp();
    upload_and_pack(d, Q, K, V, c.calib);

    // Hadamard check on token 0, after device bf16 round.
    std::vector<float> Kround((size_t)c.n * kD), Kh((size_t)c.n * kD);
    CUDA_CHECK(cudaMemcpy(Kround.data(), d.K, Kround.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Kh.data(), d.Kh, Kh.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<float> href(Kround.begin(), Kround.begin() + kD);
    fwht_host(href.data(), 256, 1.f / 16.f);
    float hmax = 0.f;
    for (int i = 0; i < kD; ++i) hmax = std::max(hmax, fabsf(href[i] - Kh[i]));
    printf("  GPU H256 vs CPU maxAbs=%.3e %s\n", hmax, hmax < 1e-4f ? "PASS" : "FAIL");
    if (hmax >= 1e-4f) exit(1);

    launch_page(d, c.causal, d.Ppage);
    launch_full(d, c.causal);
    // fp32 uses Swork; fullrow already finished with it. Re-run fp32 after.
    launch_fp32(d, c.causal);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hPage((size_t)c.nq * kD), hFull((size_t)c.nq * kD), hFp((size_t)c.nq * kD);
    CUDA_CHECK(cudaMemcpy(hPage.data(), d.Opage, hPage.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hFull.data(), d.Ofull, hFull.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hFp.data(), d.Ofp, hFp.size() * 4, cudaMemcpyDeviceToHost));

    // Device bf16 Q/K/V for the CPU fp32 reference (head 0).
    std::vector<float> Qb((size_t)c.nq * kD), Kb((size_t)c.n * kD), Vb((size_t)c.n * kD);
    CUDA_CHECK(cudaMemcpy(Qb.data(), d.Q, Qb.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Kb.data(), d.K, Kb.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Vb.data(), d.V, Vb.size() * 4, cudaMemcpyDeviceToHost));

    std::vector<float> hFpCpu((size_t)c.nq * kD);
    for (int q = 0; q < c.nq; ++q) {
        int p = query_pos(q, c.n, c.nq, gqa, c.causal);
        fp32_host_one(Qb.data() + (size_t)q * kD, Kb.data(), Vb.data(), c.n, p,
                      hFpCpu.data() + (size_t)q * kD);
    }
    Metrics fp_ok = compare_mat(hFp.data(), hFpCpu.data(), c.nq, kD);
    printf("  GPU FP32 vs CPU FP32   relL2=%.3e  cos=%.6f  rowCos=%.6f  maxAbs=%.3e %s\n", fp_ok.rel,
           fp_ok.cos, fp_ok.row_cos, fp_ok.amax, fp_ok.rel < 1e-4 ? "PASS" : "FAIL");
    if (fp_ok.rel >= 1e-4) exit(1);

    Metrics vs_fp = compare_mat(hPage.data(), hFp.data(), c.nq, kD);
    Metrics vs_full = compare_mat(hPage.data(), hFull.data(), c.nq, kD);
    printf("  页循环 vs FP32 注意力  relL2=%.4f  cos=%.6f  rowCos=%.6f  maxAbs=%.4f\n", vs_fp.rel,
           vs_fp.cos, vs_fp.row_cos, vs_fp.amax);
    printf("  页循环 vs 同码整行     relL2=%.4e  cos=%.6f  rowCos=%.6f  maxAbs=%.4e\n", vs_full.rel,
           vs_full.cos, vs_full.row_cos, vs_full.amax);

    std::vector<uint8_t> pPage((size_t)c.nq * d.np * 256), pFull((size_t)c.nq * d.np * 256);
    CUDA_CHECK(cudaMemcpy(pPage.data(), d.Ppage, pPage.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pFull.data(), d.Pfull, pFull.size(), cudaMemcpyDeviceToHost));
    long mism = 0, tot = 0, adiff = 0;
    for (size_t i = 0; i < pPage.size(); ++i) {
        tot++;
        int df = (int)pPage[i] - (int)pFull[i];
        if (df) {
            mism++;
            adiff += std::abs(df);
        }
    }
    printf("  P8 页循环 vs 整行      不一致 %.4f%%  (%ld / %ld)  平均|Δ|=%.3f\n",
           100.0 * mism / std::max(1L, tot), mism, tot, tot ? (double)adiff / tot : 0);

    // CPU page on the same packed codes, head 0.
    std::vector<int8_t> K8((size_t)d.np * 4 * 64 * 64), V8((size_t)d.np * 4 * 64 * 64);
    std::vector<__half> sKh((size_t)d.np * 4 * 64), sVh((size_t)d.np * 4 * 64);
    std::vector<float> schK(kD), schV(kD);
    CUDA_CHECK(cudaMemcpy(K8.data(), d.K8, K8.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(V8.data(), d.V8, V8.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(sKh.data(), d.sK, sKh.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(sVh.data(), d.sV, sVh.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(schK.data(), d.schK, schK.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(schV.data(), d.schV, schV.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<float> sKf(sKh.size()), sVf(sVh.size());
    for (size_t i = 0; i < sKh.size(); ++i) {
        sKf[i] = __half2float(sKh[i]);
        sVf[i] = __half2float(sVh[i]);
    }

    std::vector<float> Sgpu((size_t)c.nq * c.n);
    CUDA_CHECK(cudaMemcpy(Sgpu.data(), d.Swork, Sgpu.size() * 4, cudaMemcpyDeviceToHost));
    // Swork was overwritten by fp32 softmax. Recompute fullrow scores.
    CUDA_CHECK(cudaMemset(d.Swork, 0, (size_t)c.heads * c.nq * c.n * 4));
    launch_full(d, c.causal);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(Sgpu.data(), d.Swork, Sgpu.size() * 4, cudaMemcpyDeviceToHost));

    std::vector<float> hCpu((size_t)c.nq * kD);
    double smax = 0;
    for (int q = 0; q < c.nq; ++q) {
        int8_t q8[256];
        float sQ[4];
        prep_q_host(Qb.data() + (size_t)q * kD, schK.data(), q8, sQ);
        int p = query_pos(q, c.n, c.nq, gqa, c.causal);
        std::vector<float> Scpu(c.n);
        scores_host(q8, sQ, K8.data(), sKf, c.n, p, d.np, Scpu.data());
        for (int t = 0; t < c.n; ++t) {
            if (t <= p) smax = std::max(smax, (double)fabsf(Scpu[t] - Sgpu[(size_t)q * c.n + t]));
        }
        page_host(q8, sQ, K8.data(), V8.data(), sKf, sVf, schV.data(), c.n, p, hCpu.data() + (size_t)q * kD);
    }
    Metrics vs_cpu = compare_mat(hPage.data(), hCpu.data(), c.nq, kD);
    printf("  GPU 页循环 vs CPU 页循环 relL2=%.3e  cos=%.6f  maxAbs=%.3e  QK max|ΔS|=%.3e %s\n",
           vs_cpu.rel, vs_cpu.cos, vs_cpu.amax, smax, (vs_cpu.rel < 2e-4 && smax < 2e-3) ? "PASS" : "FAIL");
    if (!(vs_cpu.rel < 2e-4 && smax < 2e-3)) {
        printf("  第 0 行 GPU:");
        for (int d = 0; d < 8; ++d) printf(" %.4f", hPage[d]);
        printf("\n  第 0 行 CPU:");
        for (int d = 0; d < 8; ++d) printf(" %.4f", hCpu[d]);
        printf("\n  第 0 行 FP32:");
        for (int d = 0; d < 8; ++d) printf(" %.4f", hFp[d]);
        printf("\n");
        exit(1);
    }
    fflush(stdout);
}

static void run_segment_check() {
    CaseCfg c{"分段", 256, 256, 1, 1, 1, 0, 31, 1};
    const int gqa = 1;
    printf("\n== 第 6.3 节分段合并  n=%d causal ==\n", c.n);
    std::vector<float> Q, K, V;
    fill_inputs(c, Q, K, V);
    DevBuf d;
    d.gqa = gqa;
    d.causal = c.causal;
    d.alloc(c.n, c.nq, c.heads);
    d.alloc_cmp();
    upload_and_pack(d, Q, K, V, c.calib);
    launch_page_f32sp(d, c.causal, d.Ppage);
    CUDA_CHECK(cudaDeviceSynchronize());

    const int nseg_max = 4;
    const size_t rows = (size_t)c.heads * c.nq;
    float *Oseg = nullptr, *lseg = nullptr, *mseg = nullptr, *Omerge = nullptr;
    int *vseg = nullptr;
    uint8_t *Pseg = nullptr;
    CUDA_CHECK(cudaMalloc(&Oseg, (size_t)nseg_max * rows * kD * 4));
    CUDA_CHECK(cudaMalloc(&lseg, (size_t)nseg_max * rows * 4));
    CUDA_CHECK(cudaMalloc(&mseg, (size_t)nseg_max * rows * 4));
    CUDA_CHECK(cudaMalloc(&vseg, (size_t)nseg_max * rows * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&Omerge, rows * kD * 4));
    CUDA_CHECK(cudaMalloc(&Pseg, rows * d.np * 256));

    std::vector<float> href(rows * kD), hgot(rows * kD);
    CUDA_CHECK(cudaMemcpy(href.data(), d.Opage, href.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<uint8_t> pref(rows * d.np * 256), pgot(rows * d.np * 256);
    CUDA_CHECK(cudaMemcpy(pref.data(), d.Ppage, pref.size(), cudaMemcpyDeviceToHost));

    for (int nseg : {1, 2, 4}) {
        CUDA_CHECK(cudaMemset(Pseg, 0, rows * d.np * 256));
        const int pages_per = div_up(d.np, nseg);
        for (int s = 0; s < nseg; ++s) {
            int lo = s * pages_per;
            int hi = std::min(d.np, lo + pages_per);
            if (lo >= d.np) {
                CUDA_CHECK(cudaMemset(vseg + (size_t)s * rows, 0, rows * sizeof(int)));
                continue;
            }
            sage_attn_segment<1><<<dim3(c.nq, c.heads), 256>>>(
                d.K8, d.V8, d.sK, d.sV, d.schK, d.Q, Oseg + (size_t)s * rows * kD, lseg + (size_t)s * rows,
                mseg + (size_t)s * rows, vseg + (size_t)s * rows, Pseg, c.n, c.nq, d.np, c.causal, gqa, lo, hi);
            CUDA_LAUNCH();
        }
        sage_merge_finish<<<dim3(c.nq, c.heads), 256>>>(Oseg, lseg, mseg, vseg, d.schV, Omerge, nseg, c.nq);
        CUDA_LAUNCH();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hgot.data(), Omerge, hgot.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(pgot.data(), Pseg, pgot.size(), cudaMemcpyDeviceToHost));
        Metrics out = compare_mat(hgot.data(), href.data(), c.nq, kD);
        long mis = 0, ad = 0, mx = 0;
        for (size_t i = 0; i < pref.size(); ++i) {
            int df = std::abs((int)pref[i] - (int)pgot[i]);
            ad += df;
            if (df) mis++;
            if (df > mx) mx = df;
        }
        const double mean_ad = (double)ad / pref.size();
        const bool pass = out.rel < 5e-3 && out.cos > 0.99999 && mx <= 1;
        printf("  N=%d 段 vs 顺序页循环  relL2=%.3e  cos=%.6f  maxAbs=%.3e  P8不一致 %.4f%%  平均|Δ|=%.3f  最大|Δ|=%ld %s\n",
               nseg, out.rel, out.cos, out.amax, 100.0 * mis / pref.size(), mean_ad, mx, pass ? "PASS" : "FAIL");
        if (!pass) exit(1);
    }
    printf("  FP32 sP：分段与顺序页循环的码字最多差 1（FP32 舍入边界）。\n");
    cudaFree(Oseg);
    cudaFree(lseg);
    cudaFree(mseg);
    cudaFree(vseg);
    cudaFree(Omerge);
    cudaFree(Pseg);
}

static void run_speed(CaseCfg c) {
    const int gqa = case_gqa(c);
    if (c.causal && c.nq != gqa && c.nq != c.n * gqa) {
        fprintf(stderr, "causal 要求 decode 的 nq==gqa，或 prefill 的 nq==n*gqa\n");
        exit(1);
    }
    std::vector<float> Q, K, V;
    fill_inputs(c, Q, K, V);
    DevBuf d;
    d.gqa = gqa;
    d.causal = c.causal;
    d.alloc(c.n, c.nq, c.heads);
    // fp32 reuses Swork as the score matrix
    CUDA_CHECK(cudaMalloc(&d.Swork, (size_t)c.heads * c.nq * c.n * 4));
    upload_and_pack(d, Q, K, V, c.calib);
    int reps = (c.nq * c.heads >= 64) ? 10 : 30;
    int warmup = 5;
    float page_ms = time_ms(launch_page, d, c.causal, warmup, reps);
    float fp_ms = time_fp32_ms(d, c.causal, warmup, reps);
    double queries = (double)c.nq * c.heads;
    double page_bytes = queries * c.n * 528.0;  // K8+V8+sK+sV
    double fp_bytes = queries * c.n * (256.0 * 4.0 * 2.0);
    printf("速度 %-18s n=%-5d nq=%-4d heads=%-2d %-6s  页循环 %8.2f us  (%6.1f GB/s)   FP32 %8.2f us  (%6.1f GB/s)   us/query 页=%.2f FP32=%.2f\n",
           c.name, c.n, c.nq, c.heads, c.causal ? "causal" : "全可见", page_ms * 1000.0,
           page_bytes / (page_ms * 1e-3) / 1e9, fp_ms * 1000.0, fp_bytes / (fp_ms * 1e-3) / 1e9,
           page_ms * 1000.0 / queries, fp_ms * 1000.0 / queries);
    fflush(stdout);
}

static void copy_out(DevBuf & d, std::vector<float> & o) {
    CUDA_CHECK(cudaDeviceSynchronize());
    o.resize((size_t)d.heads * d.nq * kD);
    CUDA_CHECK(cudaMemcpy(o.data(), d.Opage, o.size() * 4, cudaMemcpyDeviceToHost));
}

static void run_v4_v5() {
    printf("\n== V4 整页不可见 / 整页下溢，V5 切段码字 ==\n");
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.f, 1.f);

    {
        const int nq = 1;
        std::vector<float> Q(kD), K128((size_t)128 * kD), V128((size_t)128 * kD);
        for (float & x : Q) x = nd(rng);
        for (float & x : K128) x = nd(rng);
        for (float & x : V128) x = nd(rng);
        std::vector<float> K64(K128.begin(), K128.begin() + 64 * kD);
        std::vector<float> V64(V128.begin(), V128.begin() + 64 * kD);
        DevBuf full, shortb;
        full.gqa = 1;
        full.causal = 0;
        full.alloc(128, nq, 1);
        shortb.gqa = 1;
        shortb.causal = 0;
        shortb.alloc(64, nq, 1);
        upload_and_pack(full, Q, K128, V128, 0);
        upload_and_pack(shortb, Q, K64, V64, 0);
        std::vector<__half> mask(128);
        for (int t = 0; t < 64; ++t) mask[t] = __float2half(0.f);
        for (int t = 64; t < 128; ++t) mask[t] = __float2half(-1.0e30f);
        __half * dmask = nullptr;
        CUDA_CHECK(cudaMalloc(&dmask, mask.size() * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(dmask, mask.data(), mask.size() * sizeof(__half), cudaMemcpyHostToDevice));
        sage_attn<1, 1><<<dim3(nq, 1), 256>>>(full.K8, full.V8, full.sK, full.sV, full.schK, full.schV, full.Q,
                                               full.Opage, nullptr, nullptr, 128, nq, full.np, 0, 1, dmask, 128, 0, 0);
        CUDA_LAUNCH();
        launch_page_f32sp(shortb, 0, nullptr);
        std::vector<float> a, b;
        copy_out(full, a);
        copy_out(shortb, b);
        Metrics m = compare_mat(a.data(), b.data(), nq, kD);
        printf("  整页不可见（mask 掉第二页） relL2=%.3e %s\n", m.rel, m.rel < 1e-6 ? "PASS" : "FAIL");
        if (m.rel >= 1e-6) exit(1);
        cudaFree(dmask);
    }

    {
        const int nq = 1;
        std::vector<float> Q(kD, 0.f), K((size_t)128 * kD, 0.f), V((size_t)128 * kD, 0.f);
        std::vector<float> K0((size_t)64 * kD, 0.f), V0((size_t)64 * kD, 0.f);
        Q[0] = 1.f;
        for (int t = 0; t < 64; ++t) {
            K[(size_t)t * kD] = 1000.f;
            V[(size_t)t * kD] = 1.f;
            K0[(size_t)t * kD] = 1000.f;
            V0[(size_t)t * kD] = 1.f;
        }
        for (int t = 64; t < 128; ++t) {
            K[(size_t)t * kD] = -1000.f;
            V[(size_t)t * kD] = 5.f;
        }
        DevBuf full, shortb;
        full.gqa = 1;
        full.causal = 0;
        full.alloc(128, nq, 1);
        shortb.gqa = 1;
        shortb.causal = 0;
        shortb.alloc(64, nq, 1);
        upload_and_pack(full, Q, K, V, 0);
        upload_and_pack(shortb, Q, K0, V0, 0);
        launch_page_f32sp(full, 0, nullptr);
        launch_page_f32sp(shortb, 0, nullptr);
        std::vector<float> a, b;
        copy_out(full, a);
        copy_out(shortb, b);
        Metrics m = compare_mat(a.data(), b.data(), nq, kD);
        printf("  整页下溢（第二页分数远低于基准） relL2=%.3e %s\n", m.rel, m.rel < 1e-5 ? "PASS" : "FAIL");
        if (m.rel >= 1e-5) exit(1);
    }

    {
        const int n = 128;
        const int heads = 1;
        DevBuf d;
        d.gqa = 1;
        d.causal = 1;
        d.alloc(n, 1, heads);
        std::vector<float> Q(kD), K((size_t)n * kD), V((size_t)n * kD);
        for (float & x : Q) x = nd(rng);
        for (float & x : K) x = nd(rng);
        for (float & x : V) x = nd(rng);
        upload_and_pack(d, Q, K, V, 0);
        const size_t sl = (size_t)heads * d.np * 4 * 64 * 64;
        const size_t sc = (size_t)heads * d.np * 4 * 64;
        std::vector<int8_t> kref(sl), vref(sl), kgot(sl), vgot(sl);
        std::vector<__half> skref(sc), svref(sc), skgot(sc), svgot(sc);
        CUDA_CHECK(cudaMemcpy(kref.data(), d.K8, sl, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vref.data(), d.V8, sl, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(skref.data(), d.sK, sc * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(svref.data(), d.sV, sc * sizeof(__half), cudaMemcpyDeviceToHost));
        for (int step : {1, 17, 64}) {
            CUDA_CHECK(cudaMemset(d.K8, 0, sl));
            CUDA_CHECK(cudaMemset(d.V8, 0, sl));
            CUDA_CHECK(cudaMemset(d.sK, 0, sc * sizeof(__half)));
            CUDA_CHECK(cudaMemset(d.sV, 0, sc * sizeof(__half)));
            for (int t = 0; t < n; t += step) {
                int m = std::min(step, n - t);
                pack_kv<<<dim3(m, heads), 256>>>(d.Kh, d.Vh, d.z, d.schK, d.schV, d.K8, d.V8, d.sK, d.sV, n, d.np, t,
                                                 nullptr, 1, 0, nullptr);
                CUDA_LAUNCH();
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(kgot.data(), d.K8, sl, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vgot.data(), d.V8, sl, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(skgot.data(), d.sK, sc * sizeof(__half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(svgot.data(), d.sV, sc * sizeof(__half), cudaMemcpyDeviceToHost));
            const bool same = kref == kgot && vref == vgot && skref == skgot && svref == svgot;
            printf("  切段 %d token 码字逐字节相同 %s\n", step, same ? "PASS" : "FAIL");
            if (!same) exit(1);
        }
    }

    {
        const int n = 96;
        const int heads = 1;
        DevBuf d;
        d.gqa = 1;
        d.causal = 1;
        d.alloc(n, 1, heads);
        std::vector<float> Q(kD), K((size_t)n * kD), V((size_t)n * kD);
        for (float & x : Q) x = nd(rng);
        for (float & x : K) x = nd(rng);
        for (float & x : V) x = nd(rng);
        upload_and_pack(d, Q, K, V, 0);
        const size_t sl = (size_t)heads * d.np * 4 * 64 * 64;
        const size_t sc = (size_t)heads * d.np * 4 * 64;
        std::vector<int8_t> kref(sl), vref(sl), kgot(sl), vgot(sl);
        CUDA_CHECK(cudaMemcpy(kref.data(), d.K8, sl, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vref.data(), d.V8, sl, cudaMemcpyDeviceToHost));
        int *nst = nullptr;
        CUDA_CHECK(cudaMalloc(&nst, sizeof(int)));
        CUDA_CHECK(cudaMemcpy(nst, &n, sizeof(int), cudaMemcpyHostToDevice));
        for (int t = 0; t < n; ++t) {
            K[(size_t)t * kD] += 10.f;
            V[(size_t)t * kD] += 10.f;
        }
        CUDA_CHECK(cudaMemcpy(d.Kh, K.data(), K.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d.Vh, V.data(), V.size() * 4, cudaMemcpyHostToDevice));
        pack_kv<<<dim3(n, heads), 256>>>(d.Kh, d.Vh, d.z, d.schK, d.schV, d.K8, d.V8, d.sK, d.sV, n, d.np, 0, nst, 1, 0, nullptr);
        CUDA_LAUNCH();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(kgot.data(), d.K8, sl, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vgot.data(), d.V8, sl, cudaMemcpyDeviceToHost));
        const bool kept = kref == kgot && vref == vgot;
        int half = 48;
        CUDA_CHECK(cudaMemcpy(nst, &half, sizeof(int), cudaMemcpyHostToDevice));
        pack_kv<<<dim3(n, heads), 256>>>(d.Kh, d.Vh, d.z, d.schK, d.schV, d.K8, d.V8, d.sK, d.sV, n, d.np, 0, nst, 1, 0, nullptr);
        CUDA_LAUNCH();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(kgot.data(), d.K8, sl, cudaMemcpyDeviceToHost));
        int prefix_same = 0, suffix_diff = 0;
        for (int t = 0; t < n; ++t) {
            int page = t >> 6;
            int u = t & 63;
            bool changed = false;
            for (int g = 0; g < 4 && !changed; ++g) {
                for (int i = 0; i < 64; ++i) {
                    size_t koff = ((size_t)page) * (4 * 64 * 64) + ((size_t)g * 64 + i) * 64 + u;
                    if (kref[koff] != kgot[koff]) changed = true;
                }
            }
            if (t < half && !changed) prefix_same++;
            if (t >= half && changed) suffix_diff++;
        }
        const bool pass = kept && prefix_same == half && suffix_diff == n - half;
        printf("  追加写入：已存码字不动，只重打后缀 %s\n", pass ? "PASS" : "FAIL");
        if (!pass) exit(1);
        cudaFree(nst);
        (void)sc;
    }
    {
        const int n = 96;
        const int kv_heads = 2;
        const int cap = 128;
        std::mt19937 rng(11);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> Kh((size_t)kv_heads * n * kD), Vh(Kh.size());
        for (float & x : Kh) x = nd(rng);
        for (float & x : Vh) x = nd(rng);
        float *dKh = nullptr;
        float *dVh = nullptr;
        uint64_t *cur = nullptr;
        uint64_t *saved = nullptr;
        int *nst = nullptr;
        int *nuse = nullptr;
        CUDA_CHECK(cudaMalloc(&dKh, Kh.size() * 4));
        CUDA_CHECK(cudaMalloc(&dVh, Vh.size() * 4));
        CUDA_CHECK(cudaMalloc(&cur, (size_t)cap * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&saved, (size_t)cap * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&nst, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&nuse, sizeof(int)));
        CUDA_CHECK(cudaMemcpy(dKh, Kh.data(), Kh.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dVh, Vh.data(), Vh.size() * 4, cudaMemcpyHostToDevice));
        int nu = n;
        CUDA_CHECK(cudaMemcpy(nuse, &nu, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(nst, 0, sizeof(int)));
        auto rehash = [&]() {
            page_tok_hash<<<dim3((n + 255) / 256, 1), 256>>>(dKh, dVh, cur, n, kv_heads, cap);
            CUDA_LAUNCH();
        };
        rehash();
        page_cache_store_hash<<<1, 256>>>(saved, cur, nst, nuse, cap);
        CUDA_LAUNCH();
        for (int h = 0; h < kv_heads; ++h) {
            Kh[((size_t)h * n + 40) * kD] += 3.f;
            Vh[((size_t)h * n + 40) * kD] += 3.f;
        }
        CUDA_CHECK(cudaMemcpy(dKh, Kh.data(), Kh.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dVh, Vh.data(), Vh.size() * 4, cudaMemcpyHostToDevice));
        rehash();
        page_cache_cut<<<1, 256>>>(saved, cur, nst, nuse, cap);
        CUDA_LAUNCH();
        CUDA_CHECK(cudaDeviceSynchronize());
        int cut = -1;
        CUDA_CHECK(cudaMemcpy(&cut, nst, sizeof(int), cudaMemcpyDeviceToHost));
        nu = 30;
        CUDA_CHECK(cudaMemcpy(nuse, &nu, sizeof(int), cudaMemcpyHostToDevice));
        page_cache_cut<<<1, 256>>>(saved, cur, nst, nuse, cap);
        CUDA_LAUNCH();
        CUDA_CHECK(cudaDeviceSynchronize());
        int rolled = -1;
        CUDA_CHECK(cudaMemcpy(&rolled, nst, sizeof(int), cudaMemcpyDeviceToHost));
        for (int h = 0; h < kv_heads; ++h) Kh[((size_t)h * n + 10) * kD] += 4.f;
        CUDA_CHECK(cudaMemcpy(dKh, Kh.data(), Kh.size() * 4, cudaMemcpyHostToDevice));
        rehash();
        page_cache_cut<<<1, 256>>>(saved, cur, nst, nuse, cap);
        CUDA_LAUNCH();
        CUDA_CHECK(cudaDeviceSynchronize());
        int mid = -1;
        CUDA_CHECK(cudaMemcpy(&mid, nst, sizeof(int), cudaMemcpyDeviceToHost));
        const bool pass = cut == 40 && rolled == 30 && mid == 10;
        printf("  前缀复用：从第一个变化的 token 重写，回滚只退长度 %s (cut=%d roll=%d mid=%d)\n",
               pass ? "PASS" : "FAIL", cut, rolled, mid);
        if (!pass) exit(1);
        cudaFree(dKh);
        cudaFree(dVh);
        cudaFree(cur);
        cudaFree(saved);
        cudaFree(nst);
        cudaFree(nuse);
    }
}

int main() {
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s  sm_%d%d\n", prop.name, prop.major, prop.minor);
    printf("内核: REEX_SAGE_DCIM_DESIGN.md §5.9 页循环。Softmax 是在线的：跨页保存 m、l、O，exp2，只在 M > m+8 时折算。\n");
    printf("llama-perplexity 在 LLAMA_REEX_SAGE_PAGE=1 时走这条页循环；direct-MMA 仍是整行 expf。\n");
    test_fwht_host();
    test_p8_example();
    test_online_softmax();
    test_segment_merge();
    run_segment_check();

    run_accuracy({"n=1", 1, 1, 1, 1, 1, 0, 21, 1});
    run_accuracy({"n=63", 63, 63, 1, 1, 1, 0, 22, 1});
    run_accuracy({"n=65", 65, 65, 1, 1, 1, 0, 23, 1});
    run_accuracy({"GQA decode", 128, 4, 1, 1, 1, 1, 24, 4});
    run_accuracy({"GQA prefill", 64, 256, 1, 1, 1, 0, 25, 4});
    run_accuracy({"高斯", 64, 64, 1, 1, 1, 0, 1});
    run_accuracy({"高斯", 256, 256, 1, 1, 1, 0, 2});
    run_accuracy({"高斯缺省平滑", 256, 256, 1, 1, 0, 0, 2});
    run_accuracy({"尖峰", 256, 256, 1, 1, 1, 1, 3});
    run_accuracy({"尖峰缺省平滑", 256, 256, 1, 1, 0, 1, 3});
    run_accuracy({"decode", 512, 1, 1, 1, 1, 1, 4});
    run_accuracy({"高斯", 512, 512, 1, 1, 1, 0, 5});
    run_accuracy({"n=64", 64, 64, 1, 1, 1, 0, 27, 1});
    run_accuracy({"对角页", 80, 80, 1, 1, 1, 0, 28, 1});
    run_accuracy({"G=8 prefill", 64, 512, 1, 1, 1, 0, 29, 8});
    run_accuracy({"G=8 decode", 128, 8, 1, 1, 1, 1, 30, 8});
    run_v4_v5();

    printf("\n");
    run_speed({"decode", 4096, 1, 4, 1, 1, 0, 11});
    run_speed({"GQA decode", 4096, 4, 4, 1, 1, 0, 16, 4});
    run_speed({"decode", 16384, 1, 4, 1, 1, 0, 12});
    run_speed({"prefill块", 4096, 64, 4, 0, 1, 0, 13});
    run_speed({"prefill块", 4096, 256, 4, 0, 1, 0, 14});
    run_speed({"causal短prefill", 1024, 1024, 1, 1, 1, 0, 15});
    printf("\n字节按每次 query 读完整 KV 计：页循环 528 B/token，FP32 K+V 2048 B/token。两者都是朴素 kernel，不是 FlashAttention。\n");
    return 0;
}
#endif // REEX_SAGE_PAGE_LIB
