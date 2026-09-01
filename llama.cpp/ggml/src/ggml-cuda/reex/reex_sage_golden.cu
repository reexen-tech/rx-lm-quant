// Standalone GPU golden for REEX Sage A8W8 full-attention QK/PV.
// Not linked into libggml. Compile with nvcc and compare dumps to sage_quant.py.
//
// Contract (matches reex_sage_full_mm.cu / fused decode + sage_quant.py):
//   QK: K mean smoothing, per-token INT8, INT32 MAC
//   full-attn dump uses q_scale_input=1 (legacy files); decode dump uses 1/sqrt(D)
//   PV: per-row unsigned P, per-channel V, INT32 MAC
//   Softmax stays float (host reference, same as fused/official).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

constexpr int QK8 = 32;
constexpr float F32_TINY = 1.17549435e-38f;

#define CUDA_OK(expr)                                                          \
    do {                                                                       \
        cudaError_t _e = (expr);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), \
                    __FILE__, __LINE__);                                       \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

struct block_q8_0 {
    __half d;
    int8_t qs[QK8];
};

static __device__ __host__ __forceinline__ int8_t quant_s8(float x, float scale) {
    const int q = int(rintf(x / scale));
    return int8_t(q < -127 ? -127 : (q > 127 ? 127 : q));
}

static __device__ __host__ __forceinline__ int8_t quant_u7(float x, float scale) {
    const int q = int(rintf(x / scale));
    return int8_t(q < 0 ? 0 : (q > 127 ? 127 : q));
}

static __device__ __forceinline__ float dequant_q8(const block_q8_0 * row, int i0) {
    const block_q8_0 & blk = row[i0 / QK8];
    return float(blk.qs[i0 % QK8]) * __half2float(blk.d);
}

__global__ void pack_q8_along_ne0(const float * src, block_q8_0 * dst, int n0, int n1) {
    const int i1 = int(blockIdx.x);
    const int b = int(threadIdx.x);
    const int nblk = n0 / QK8;
    if (i1 >= n1 || b >= nblk) {
        return;
    }
    const float * x = src + i1 * n0 + b * QK8;
    float amax = 0.0f;
    for (int j = 0; j < QK8; ++j) {
        amax = fmaxf(amax, fabsf(x[j]));
    }
    const float d = amax > 0.0f ? amax / 127.0f : 1.0f;
    block_q8_0 out;
    out.d = __float2half(d);
    const float id = 1.0f / __half2float(out.d);
    for (int j = 0; j < QK8; ++j) {
        int q = int(rintf(x[j] * id));
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        out.qs[j] = int8_t(q);
    }
    dst[i1 * nblk + b] = out;
}

__global__ void dequant_q8_along_ne0(const block_q8_0 * src, float * dst, int n0, int n1) {
    const int i1 = int(blockIdx.x);
    const int i0 = int(threadIdx.x);
    if (i1 >= n1 || i0 >= n0) {
        return;
    }
    dst[i1 * n0 + i0] = dequant_q8(src + i1 * (n0 / QK8), i0);
}

// K is Q8_0 [D, NK] (ne0=D), Q is F32 [D, NQ]
__global__ void sage_qk(
        const block_q8_0 * k, const float * q, float * scores,
        int8_t * q8_out, int8_t * k8_out, float * q_scale_out, float * k_scale_out,
        int D, int NK, int NQ, float q_scale_input) {
    const int q_idx = int(blockIdx.x);
    const int t = int(threadIdx.x);
    if (q_idx >= NQ) {
        return;
    }

    extern __shared__ float smem[];
    float * k_mean = smem;
    float * qv = smem + D;

    if (t < D) {
        qv[t] = q[q_idx * D + t] * q_scale_input;
        float sum = 0.0f;
        for (int tok = 0; tok < NK; ++tok) {
            sum += dequant_q8(k + tok * (D / QK8), t);
        }
        k_mean[t] = NK > 0 ? sum / float(NK) : 0.0f;
    }
    __syncthreads();

    if (t == 0) {
        float amax = 0.0f;
        for (int d = 0; d < D; ++d) {
            amax = fmaxf(amax, fabsf(qv[d]));
        }
        q_scale_out[q_idx] = fmaxf(amax / 127.0f, F32_TINY);
    }
    __syncthreads();
    const float q_scale = q_scale_out[q_idx];
    if (t < D) {
        q8_out[q_idx * D + t] = quant_s8(qv[t], q_scale);
    }
    __syncthreads();

    if (t < NK) {
        float amax = 0.0f;
        for (int d = 0; d < D; ++d) {
            const float k_work = dequant_q8(k + t * (D / QK8), d) - k_mean[d];
            amax = fmaxf(amax, fabsf(k_work));
        }
        const float k_scale = fmaxf(amax / 127.0f, F32_TINY);
        if (q_idx == 0) {
            k_scale_out[t] = k_scale;
        }
        int32_t acc = 0;
        for (int d = 0; d < D; d += 4) {
            int8_t kb[4];
            for (int j = 0; j < 4; ++j) {
                const float k_work = dequant_q8(k + t * (D / QK8), d + j) - k_mean[d + j];
                kb[j] = quant_s8(k_work, k_scale);
                if (q_idx == 0) {
                    k8_out[t * D + d + j] = kb[j];
                }
            }
            const int qa = (int(q8_out[q_idx * D + d]) & 0xff) |
                           ((int(q8_out[q_idx * D + d + 1]) & 0xff) << 8) |
                           ((int(q8_out[q_idx * D + d + 2]) & 0xff) << 16) |
                           ((int(q8_out[q_idx * D + d + 3]) & 0xff) << 24);
            const int kb4 = (int(kb[0]) & 0xff) | ((int(kb[1]) & 0xff) << 8) |
                            ((int(kb[2]) & 0xff) << 16) | ((int(kb[3]) & 0xff) << 24);
            acc = __dp4a(qa, kb4, acc);
        }
        scores[q_idx * NK + t] = float(acc) * q_scale * k_scale;
    }
}

// V is Q8_0 [NK, DV] (ne0=NK), P is F32 [NK, NQ] stored [q, t]
__global__ void sage_pv(
        const block_q8_0 * v, const float * p, float * out,
        int8_t * p8_out, int8_t * v8_out, float * p_scale_out, float * v_scale_out,
        int DV, int NK, int NQ) {
    const int q_idx = int(blockIdx.x);
    const int c = int(threadIdx.x);
    if (q_idx >= NQ) {
        return;
    }

    if (c == 0) {
        float pmax = 0.0f;
        for (int t = 0; t < NK; ++t) {
            pmax = fmaxf(pmax, p[q_idx * NK + t]);
        }
        p_scale_out[q_idx] = fmaxf(pmax / 127.0f, F32_TINY);
    }
    __syncthreads();
    const float p_scale = p_scale_out[q_idx];

    extern __shared__ int8_t p8[];
    if (c < NK) {
        p8[c] = quant_u7(p[q_idx * NK + c], p_scale);
        p8_out[q_idx * NK + c] = p8[c];
    }
    __syncthreads();

    if (c < DV) {
        float amax = 0.0f;
        for (int t = 0; t < NK; ++t) {
            amax = fmaxf(amax, fabsf(dequant_q8(v + c * (NK / QK8), t)));
        }
        const float v_scale = fmaxf(amax / 127.0f, F32_TINY);
        if (q_idx == 0) {
            v_scale_out[c] = v_scale;
        }
        int32_t acc = 0;
        for (int t = 0; t < NK; t += 4) {
            int8_t vb[4];
            for (int j = 0; j < 4; ++j) {
                vb[j] = quant_s8(dequant_q8(v + c * (NK / QK8), t + j), v_scale);
                if (q_idx == 0) {
                    v8_out[(t + j) * DV + c] = vb[j];
                }
            }
            const int pa = (int(p8[t]) & 0xff) | ((int(p8[t + 1]) & 0xff) << 8) |
                           ((int(p8[t + 2]) & 0xff) << 16) | ((int(p8[t + 3]) & 0xff) << 24);
            const int vb4 = (int(vb[0]) & 0xff) | ((int(vb[1]) & 0xff) << 8) |
                            ((int(vb[2]) & 0xff) << 16) | ((int(vb[3]) & 0xff) << 24);
            acc = __dp4a(pa, vb4, acc);
        }
        out[q_idx * DV + c] = float(acc) * p_scale * v_scale;
    }
}

static void write_f32(const std::string & path, const float * data, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "failed to write %s\n", path.c_str());
        std::exit(1);
    }
    fwrite(data, sizeof(float), n, f);
    fclose(f);
}

static void write_i8(const std::string & path, const int8_t * data, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "failed to write %s\n", path.c_str());
        std::exit(1);
    }
    fwrite(data, sizeof(int8_t), n, f);
    fclose(f);
}

static float xorshift_f32(uint32_t & s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    const float u = float(s) / float(UINT32_MAX);
    return 2.0f * u - 1.0f;
}

int main(int argc, char ** argv) {
    const std::string outdir = argc > 1 ? argv[1] : "/tmp/reex_sage_golden";
    const int D = 32;
    const int NK = 32;
    const int NQ = 3;
    const int DV = 32;

    std::vector<float> q(NQ * D), k(NK * D), v(DV * NK), p(NQ * NK);
    uint32_t rng = 23;
    for (float & x : q) {
        x = xorshift_f32(rng);
    }
    for (float & x : k) {
        x = xorshift_f32(rng);
    }
    for (float & x : v) {
        x = xorshift_f32(rng);
    }
    for (int i = 0; i < NQ; ++i) {
        float sum = 0.0f;
        for (int t = 0; t < NK; ++t) {
            p[i * NK + t] = fabsf(xorshift_f32(rng));
            sum += p[i * NK + t];
        }
        for (int t = 0; t < NK; ++t) {
            p[i * NK + t] = sum > 0.0f ? p[i * NK + t] / sum : 0.0f;
        }
    }

    float * dq = nullptr;
    float * dk = nullptr;
    float * dv = nullptr;
    float * dp = nullptr;
    block_q8_0 * dk8 = nullptr;
    block_q8_0 * dv8 = nullptr;
    float * d_k_f32 = nullptr;
    float * d_v_f32 = nullptr;
    float * d_scores = nullptr;
    float * d_out = nullptr;
    int8_t * d_q8 = nullptr;
    int8_t * d_k8p = nullptr;
    int8_t * d_p8 = nullptr;
    int8_t * d_v8p = nullptr;
    float * d_qsc = nullptr;
    float * d_ksc = nullptr;
    float * d_psc = nullptr;
    float * d_vsc = nullptr;

    CUDA_OK(cudaMalloc(&dq, q.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&dk, k.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&dv, v.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&dp, p.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&dk8, (NK * (D / QK8)) * sizeof(block_q8_0)));
    CUDA_OK(cudaMalloc(&dv8, (DV * (NK / QK8)) * sizeof(block_q8_0)));
    CUDA_OK(cudaMalloc(&d_k_f32, k.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_v_f32, v.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_scores, NQ * NK * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_out, NQ * DV * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_q8, NQ * D * sizeof(int8_t)));
    CUDA_OK(cudaMalloc(&d_k8p, NK * D * sizeof(int8_t)));
    CUDA_OK(cudaMalloc(&d_p8, NQ * NK * sizeof(int8_t)));
    CUDA_OK(cudaMalloc(&d_v8p, NK * DV * sizeof(int8_t)));
    CUDA_OK(cudaMalloc(&d_qsc, NQ * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ksc, NK * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_psc, NQ * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_vsc, DV * sizeof(float)));

    CUDA_OK(cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dk, k.data(), k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dv, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dp, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice));

    pack_q8_along_ne0<<<NK, D / QK8>>>(dk, dk8, D, NK);
    pack_q8_along_ne0<<<DV, NK / QK8>>>(dv, dv8, NK, DV);
    CUDA_OK(cudaGetLastError());
    dequant_q8_along_ne0<<<NK, D>>>(dk8, d_k_f32, D, NK);
    dequant_q8_along_ne0<<<DV, NK>>>(dv8, d_v_f32, NK, DV);
    CUDA_OK(cudaGetLastError());

    sage_qk<<<NQ, 256, 2 * D * sizeof(float)>>>(
        dk8, dq, d_scores, d_q8, d_k8p, d_qsc, d_ksc, D, NK, NQ, 1.0f);
    sage_pv<<<NQ, 256, NK * sizeof(int8_t)>>>(
        dv8, dp, d_out, d_p8, d_v8p, d_psc, d_vsc, DV, NK, NQ);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> k_f32(k.size()), v_f32(v.size()), scores(NQ * NK), out(NQ * DV);
    std::vector<int8_t> q8(NQ * D), k8(NK * D), p8(NQ * NK), v8(NK * DV);
    CUDA_OK(cudaMemcpy(k_f32.data(), d_k_f32, k_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> v_ch(v.size());
    CUDA_OK(cudaMemcpy(v_ch.data(), d_v_f32, v_ch.size() * sizeof(float), cudaMemcpyDeviceToHost));
    // GPU V pack is [channel, token]; sage_quant wants [token, channel].
    for (int c = 0; c < DV; ++c) {
        for (int t = 0; t < NK; ++t) {
            v_f32[t * DV + c] = v_ch[c * NK + t];
        }
    }
    CUDA_OK(cudaMemcpy(scores.data(), d_scores, scores.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(q8.data(), d_q8, q8.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(k8.data(), d_k8p, k8.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(p8.data(), d_p8, p8.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(v8.data(), d_v8p, v8.size(), cudaMemcpyDeviceToHost));

    // mkdir via system to keep this file free of POSIX headers on Windows hosts
    const std::string mkdir_cmd = "mkdir -p \"" + outdir + "\"";
    if (system(mkdir_cmd.c_str()) != 0) {
        fprintf(stderr, "mkdir failed: %s\n", outdir.c_str());
        return 1;
    }
    write_f32(outdir + "/q.f32", q.data(), q.size());
    write_f32(outdir + "/k_f32.f32", k_f32.data(), k_f32.size());
    write_f32(outdir + "/v_f32.f32", v_f32.data(), v_f32.size());
    write_f32(outdir + "/p.f32", p.data(), p.size());
    write_f32(outdir + "/qk_gpu.f32", scores.data(), scores.size());
    write_f32(outdir + "/pv_gpu.f32", out.data(), out.size());
    write_i8(outdir + "/q8.i8", q8.data(), q8.size());
    write_i8(outdir + "/k8.i8", k8.data(), k8.size());
    write_i8(outdir + "/p8.i8", p8.data(), p8.size());
    write_i8(outdir + "/v8.i8", v8.data(), v8.size());
    FILE * meta = fopen((outdir + "/meta.txt").c_str(), "w");
    fprintf(meta, "D=%d NK=%d NQ=%d DV=%d seed=23\n", D, NK, NQ, DV);
    fclose(meta);
    printf("GOLDEN_DUMP %s NQ=%d NK=%d D=%d DV=%d\n", outdir.c_str(), NQ, NK, D, DV);

    // Decode fused contract: NQ=1, Q scaled by 1/sqrt(D) before quant, float softmax, then PV.
    const float dec_scale = 1.0f / sqrtf(float(D));
    const int DEC_NQ = 1;
    sage_qk<<<DEC_NQ, 256, 2 * D * sizeof(float)>>>(
        dk8, dq, d_scores, d_q8, d_k8p, d_qsc, d_ksc, D, NK, DEC_NQ, dec_scale);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<float> dec_scores(NK);
    std::vector<int8_t> dec_q8(D), dec_k8(NK * D);
    CUDA_OK(cudaMemcpy(dec_scores.data(), d_scores, NK * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(dec_q8.data(), d_q8, D, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(dec_k8.data(), d_k8p, dec_k8.size(), cudaMemcpyDeviceToHost));

    float max_logit = dec_scores[0];
    for (int t = 1; t < NK; ++t) {
        max_logit = fmaxf(max_logit, dec_scores[t]);
    }
    std::vector<float> dec_p(NK);
    float psum = 0.0f;
    for (int t = 0; t < NK; ++t) {
        dec_p[t] = expf(dec_scores[t] - max_logit);
        psum += dec_p[t];
    }
    const float inv_sum = psum > 0.0f ? 1.0f / psum : 0.0f;
    for (int t = 0; t < NK; ++t) {
        dec_p[t] *= inv_sum;
    }
    CUDA_OK(cudaMemcpy(dp, dec_p.data(), dec_p.size() * sizeof(float), cudaMemcpyHostToDevice));
    sage_pv<<<DEC_NQ, 256, NK * sizeof(int8_t)>>>(
        dv8, dp, d_out, d_p8, d_v8p, d_psc, d_vsc, DV, NK, DEC_NQ);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<float> dec_out(DV);
    std::vector<int8_t> dec_p8(NK), dec_v8(NK * DV);
    CUDA_OK(cudaMemcpy(dec_out.data(), d_out, DV * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(dec_p8.data(), d_p8, NK, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(dec_v8.data(), d_v8p, dec_v8.size(), cudaMemcpyDeviceToHost));

    write_f32(outdir + "/dec_q.f32", q.data(), D);
    write_f32(outdir + "/dec_qk_gpu.f32", dec_scores.data(), dec_scores.size());
    write_f32(outdir + "/dec_p.f32", dec_p.data(), dec_p.size());
    write_f32(outdir + "/dec_pv_gpu.f32", dec_out.data(), dec_out.size());
    write_i8(outdir + "/dec_q8.i8", dec_q8.data(), dec_q8.size());
    write_i8(outdir + "/dec_k8.i8", dec_k8.data(), dec_k8.size());
    write_i8(outdir + "/dec_p8.i8", dec_p8.data(), dec_p8.size());
    write_i8(outdir + "/dec_v8.i8", dec_v8.data(), dec_v8.size());
    FILE * dec_meta = fopen((outdir + "/dec_meta.txt").c_str(), "w");
    fprintf(dec_meta, "D=%d NK=%d NQ=1 DV=%d scale=%.8f seed=23\n", D, NK, DV, dec_scale);
    fclose(dec_meta);
    printf("GOLDEN_DECODE %s NQ=1 NK=%d D=%d scale=%.6f\n", outdir.c_str(), NK, D, dec_scale);
    return 0;
}
