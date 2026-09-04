// CUDA counterpart of q64_scale_dot_experiment.c.
// Build example:
//   nvcc -O3 -std=c++17 -arch=sm_120 q64_scale_dot_experiment.cu -o q64_scale_dot_experiment_cuda
//
// The kernel compares:
//   1) FP32 original scale values;
//   2) FP16/BF16 stored values decoded into FP32 carriers;
//   3) native CUDA BF16 operands with a BF16 product;
//   4) native CUDA BF16 operands accumulated as BF16 (diagnostic only).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Case { float dw, da; int32_t qw[64], qa[64]; };
struct Result {
    float product_ref, product_f16_carrier, product_bf16_carrier, product_bf16_native;
    float dot_ref, dot_f16_carrier, dot_bf16_carrier, dot_bf16_native, dot_bf16_accum;
};

static void check_cuda(cudaError_t e, const char * what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}

__device__ __forceinline__ float f16_to_float(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__global__ void evaluate(const Case * cases, Result * out, int n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const Case & x = cases[c];
    const __nv_bfloat16 dw_b = __float2bfloat16_rn(x.dw);
    const __nv_bfloat16 da_b = __float2bfloat16_rn(x.da);
    const float dw_bf = __bfloat162float(dw_b);
    const float da_bf = __bfloat162float(da_b);
    const __nv_bfloat16 prod_b = __hmul(dw_b, da_b);

    // CUDA FP16 carrier is included as a storage precision control, while the
    // multiply remains FP32, matching the software experiment.
    const __half dw_h = __float2half_rn(x.dw);
    const __half da_h = __float2half_rn(x.da);
    const float dw_f16 = __half2float(dw_h);
    const float da_f16 = __half2float(da_h);

    int32_t psum = 0;
    for (int i = 0; i < 64; ++i) psum += x.qw[i] * x.qa[i];
    const float p_ref = x.dw * x.da;
    const float p_f16 = dw_f16 * da_f16;
    const float p_bf16 = dw_bf * da_bf;
    const float p_bf16_native = __bfloat162float(prod_b);

    __nv_bfloat16 acc_b = __float2bfloat16_rn(0.0f);
    for (int i = 0; i < 64; ++i) {
        const __nv_bfloat16 qw = __float2bfloat16_rn((float)x.qw[i]);
        const __nv_bfloat16 qa = __float2bfloat16_rn((float)x.qa[i]);
        acc_b = __hadd(acc_b, __hmul(qw, qa));
    }
    const float dot_bf16_accum = __bfloat162float(acc_b) * p_bf16_native;

    out[c] = { p_ref, p_f16, p_bf16, p_bf16_native,
               (float)psum * p_ref, (float)psum * p_f16,
               (float)psum * p_bf16, (float)psum * p_bf16_native,
               dot_bf16_accum };
}

int main() {
    constexpr int N = 200000;
    std::vector<Case> h_cases(N);
    uint32_t state = 0x12345678u;
    for (int c = 0; c < N; ++c) {
        state = state * 1664525u + 1013904223u;
        const float u0 = (float)(state & 0xffffu) / 65535.0f;
        state = state * 1664525u + 1013904223u;
        const float u1 = (float)(state & 0xffffu) / 65535.0f;
        h_cases[c].dw = std::exp(-8.0f + 12.0f*u0);
        h_cases[c].da = std::exp(-8.0f + 12.0f*u1);
        if (c & 1) h_cases[c].dw = -h_cases[c].dw;
        if (c & 2) h_cases[c].da = -h_cases[c].da;
        for (int i = 0; i < 64; ++i) {
            state = state * 1664525u + 1013904223u;
            h_cases[c].qw[i] = (int32_t)((state >> 28) & 0xfu) - 8;
            state = state * 1664525u + 1013904223u;
            h_cases[c].qa[i] = (int32_t)((state >> 24) & 0xffu) - 128;
        }
    }

    Case * d_cases = nullptr; Result * d_results = nullptr;
    check_cuda(cudaMalloc(&d_cases, sizeof(Case)*N), "cudaMalloc cases");
    check_cuda(cudaMalloc(&d_results, sizeof(Result)*N), "cudaMalloc results");
    check_cuda(cudaMemcpy(d_cases, h_cases.data(), sizeof(Case)*N, cudaMemcpyHostToDevice), "copy cases");
    evaluate<<<(N + 255)/256, 256>>>(d_cases, d_results, N);
    check_cuda(cudaGetLastError(), "launch");
    check_cuda(cudaDeviceSynchronize(), "synchronize");
    std::vector<Result> h_results(N);
    check_cuda(cudaMemcpy(h_results.data(), d_results, sizeof(Result)*N, cudaMemcpyDeviceToHost), "copy results");

    double max_f16 = 0, max_bf16 = 0, max_native = 0, max_accum = 0;
    double sum_f16 = 0, sum_bf16 = 0, sum_native = 0, sum_accum = 0;
    double max_rel_f16 = 0, max_rel_bf16 = 0, max_rel_native = 0;
    double sum_rel_f16 = 0, sum_rel_bf16 = 0, sum_rel_native = 0;
    double max_prod_bf16 = 0, sum_prod_bf16 = 0;
    for (const Result & r : h_results) {
        double e;
        e = std::fabs((double)r.dot_f16_carrier - r.dot_ref); max_f16 = std::fmax(max_f16, e); sum_f16 += e;
        e = std::fabs((double)r.dot_bf16_carrier - r.dot_ref); max_bf16 = std::fmax(max_bf16, e); sum_bf16 += e;
        e = std::fabs((double)r.dot_bf16_native - r.dot_ref); max_native = std::fmax(max_native, e); sum_native += e;
        e = std::fabs((double)r.dot_bf16_accum - r.dot_ref); max_accum = std::fmax(max_accum, e); sum_accum += e;
        e = std::fabs((double)r.product_bf16_carrier - r.product_ref); max_prod_bf16 = std::fmax(max_prod_bf16, e); sum_prod_bf16 += e;
        const double den = std::fmax(std::fabs((double)r.dot_ref), 1e-30);
        const double rel_f16 = std::fabs((double)r.dot_f16_carrier - r.dot_ref) / den;
        const double rel_bf16 = std::fabs((double)r.dot_bf16_carrier - r.dot_ref) / den;
        const double rel_native = std::fabs((double)r.dot_bf16_native - r.dot_ref) / den;
        max_rel_f16 = std::fmax(max_rel_f16, rel_f16); sum_rel_f16 += rel_f16;
        max_rel_bf16 = std::fmax(max_rel_bf16, rel_bf16); sum_rel_bf16 += rel_bf16;
        max_rel_native = std::fmax(max_rel_native, rel_native); sum_rel_native += rel_native;
    }
    std::printf("CUDA cases=%d qk=64\n", N);
    std::printf("product BF16-carrier: max_abs=%.9e mean_abs=%.9e\n", max_prod_bf16, sum_prod_bf16/N);
    std::printf("dot FP16-carrier:     max_abs=%.9e mean_abs=%.9e max_rel=%.9e mean_rel=%.9e\n",
                max_f16, sum_f16/N, max_rel_f16, sum_rel_f16/N);
    std::printf("dot BF16-carrier:     max_abs=%.9e mean_abs=%.9e max_rel=%.9e mean_rel=%.9e\n",
                max_bf16, sum_bf16/N, max_rel_bf16, sum_rel_bf16/N);
    std::printf("dot BF16-product:     max_abs=%.9e mean_abs=%.9e max_rel=%.9e mean_rel=%.9e\n",
                max_native, sum_native/N, max_rel_native, sum_rel_native/N);
    std::printf("dot BF16-accum:       max_abs=%.9e mean_abs=%.9e\n", max_accum, sum_accum/N);
    cudaFree(d_cases); cudaFree(d_results);
    return 0;
}
