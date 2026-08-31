// === REEX_QOQ BEGIN ===
#pragma once

#include "common.cuh"
#include "ggml-qserve.h"

#ifndef CUDA_DEQUANTIZE_BLOCK_SIZE
#define CUDA_DEQUANTIZE_BLOCK_SIZE 256
#endif

extern __device__ int qserve_s0_bf16_dev;

static __device__ __forceinline__ float qserve_h2f(const ggml_fp16_t h) {
    if (qserve_s0_bf16_dev) {
        return __uint_as_float((unsigned) ((unsigned short) h) << 16);
    }
    return __half2float(__ushort_as_half((unsigned short) h));
}

// getrows-style: iqs in [0, qk/2); writes elements 2*iqs and 2*iqs+1
static __device__ __forceinline__ void dequantize_qserve_g64(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_qserve_g64 * x = (const block_qserve_g64 *) vx;
    const float s0 = qserve_h2f(x[ib].s0);
    const int s1 = x[ib].s1;
    const int z  = (int) (int8_t) x[ib].z; // negated scaled zero
    const uint8_t packed = x[ib].qs[iqs];
    v.x = (float) (((packed & 0x0f) * s1) + z) * s0;
    v.y = (float) ((((packed >> 4) & 0x0f) * s1) + z) * s0;
}

static __device__ __forceinline__ void dequantize_qserve_kv4(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_qserve_kv4 * x = (const block_qserve_kv4 *) vx;
    const float scale = qserve_h2f(x[ib].scale);
    const float zero = qserve_h2f(x[ib].zero);
    const uint8_t packed = x[ib].qs[iqs];
    v.x = (float) (packed & 0x0f) * scale - zero;
    v.y = (float) ((packed >> 4) & 0x0f) * scale - zero;
}

static __device__ __forceinline__ void dequantize_qserve_kv4_128(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_qserve_kv4_128 * x = (const block_qserve_kv4_128 *) vx;
    const float scale = qserve_h2f(x[ib].scale);
    const float zero = qserve_h2f(x[ib].zero);
    const uint8_t packed = x[ib].qs[iqs];
    v.x = (float) (packed & 0x0f) * scale - zero;
    v.y = (float) ((packed >> 4) & 0x0f) * scale - zero;
}

template<typename dst_t>
static __global__ void dequantize_block_qserve_g64(const void * __restrict__ vx, dst_t * __restrict__ yy, int64_t nb) {
    const int64_t i = blockIdx.x;
    if (i >= nb) return;
    const block_qserve_g64 * x = (const block_qserve_g64 *) vx + i;
    const float s0 = qserve_h2f(x->s0);
    const int s1 = x->s1;
    const int z  = (int) (int8_t) x->z; // negated scaled zero
    dst_t * y = yy + i * QK_QSERVE_G64;
    const int j = threadIdx.x; // 0..31
    const uint8_t packed = x->qs[j];
    const int q0 =  packed       & 0x0f;
    const int q1 = (packed >> 4) & 0x0f;
    y[2 * j]     = ggml_cuda_cast<dst_t>((float) (q0 * s1 + z) * s0);
    y[2 * j + 1] = ggml_cuda_cast<dst_t>((float) (q1 * s1 + z) * s0);
}

template<typename dst_t>
static __global__ void dequantize_block_qserve_kv4(const void * __restrict__ vx, dst_t * __restrict__ yy, int64_t nb) {
    const int64_t i = blockIdx.x;
    if (i >= nb) return;
    const block_qserve_kv4 * x = (const block_qserve_kv4 *) vx + i;
    const float scale = qserve_h2f(x->scale);
    const float zero = qserve_h2f(x->zero);
    dst_t * y = yy + i * QK_QSERVE_KV4;
    // 128 threads cover 256 nibbles (2 per thread)
    const int j = threadIdx.x;
    if (j >= QK_QSERVE_KV4 / 2) return;
    const uint8_t packed = x->qs[j];
    const int q0 =  packed       & 0x0f;
    const int q1 = (packed >> 4) & 0x0f;
    y[2 * j]     = ggml_cuda_cast<dst_t>((float) q0 * scale - zero);
    y[2 * j + 1] = ggml_cuda_cast<dst_t>((float) q1 * scale - zero);
}

template<typename dst_t>
static void qserve_to_t_qserve_g64_cuda(const void * vx, dst_t * y, int64_t k, cudaStream_t s) {
    const int64_t nb = k / QK_QSERVE_G64;
    dequantize_block_qserve_g64<<<nb, 32, 0, s>>>(vx, y, nb);
}

template<typename dst_t>
static void qserve_to_t_qserve_kv4_cuda(const void * vx, dst_t * y, int64_t k, cudaStream_t s) {
    const int64_t nb = k / QK_QSERVE_KV4;
    dequantize_block_qserve_kv4<<<nb, 128, 0, s>>>(vx, y, nb);
}

template<typename dst_t>
static __global__ void dequantize_block_qserve_kv4_128(const void * __restrict__ vx, dst_t * __restrict__ yy, int64_t nb) {
    const int64_t i = blockIdx.x;
    if (i >= nb) return;
    const block_qserve_kv4_128 * x = (const block_qserve_kv4_128 *) vx + i;
    const float scale = qserve_h2f(x->scale);
    const float zero = qserve_h2f(x->zero);
    dst_t * y = yy + i * QK_QSERVE_KV4_128;
    const int j = threadIdx.x;
    if (j >= QK_QSERVE_KV4_128 / 2) return;
    const uint8_t packed = x->qs[j];
    const int q0 =  packed       & 0x0f;
    const int q1 = (packed >> 4) & 0x0f;
    y[2 * j]     = ggml_cuda_cast<dst_t>((float) q0 * scale - zero);
    y[2 * j + 1] = ggml_cuda_cast<dst_t>((float) q1 * scale - zero);
}

template<typename dst_t>
static void qserve_to_t_qserve_kv4_128_cuda(const void * vx, dst_t * y, int64_t k, cudaStream_t s) {
    const int64_t nb = k / QK_QSERVE_KV4_128;
    dequantize_block_qserve_kv4_128<<<nb, 64, 0, s>>>(vx, y, nb);
}

static __device__ void quantize_f32_qserve_kv4_block(const float * __restrict__ x, block_qserve_kv4 * __restrict__ y) {
    float lo = x[0], hi = x[0];
#pragma unroll
    for (int j = 1; j < QK_QSERVE_KV4; ++j) {
        lo = fminf(lo, x[j]);
        hi = fmaxf(hi, x[j]);
    }
    const half scale_h = __float2half_rn((hi > lo) ? ((hi - lo) / 15.0f) : 1.0f);
    const half zero_h  = __float2half_rn(-lo);
    const float scale = __half2float(scale_h);
    const float zero  = __half2float(zero_h);
    y->scale = __half_as_ushort(scale_h);
    y->zero  = __half_as_ushort(zero_h);
#pragma unroll
    for (int j = 0; j < QK_QSERVE_KV4 / 2; ++j) {
        int c0 = (int) rintf((x[2 * j]     + zero) / scale);
        int c1 = (int) rintf((x[2 * j + 1] + zero) / scale);
        c0 = max(0, min(15, c0));
        c1 = max(0, min(15, c1));
        y->qs[j] = (uint8_t) (c0 | (c1 << 4));
    }
}

static __device__ void quantize_f32_qserve_kv4_128_block(const float * __restrict__ x, block_qserve_kv4_128 * __restrict__ y) {
    float lo = x[0], hi = x[0];
#pragma unroll
    for (int j = 1; j < QK_QSERVE_KV4_128; ++j) {
        lo = fminf(lo, x[j]);
        hi = fmaxf(hi, x[j]);
    }
    const half scale_h = __float2half_rn((hi > lo) ? ((hi - lo) / 15.0f) : 1.0f);
    const half zero_h  = __float2half_rn(-lo);
    const float scale = __half2float(scale_h);
    const float zero  = __half2float(zero_h);
    y->scale = __half_as_ushort(scale_h);
    y->zero  = __half_as_ushort(zero_h);
#pragma unroll
    for (int j = 0; j < QK_QSERVE_KV4_128 / 2; ++j) {
        int c0 = (int) rintf((x[2 * j]     + zero) / scale);
        int c1 = (int) rintf((x[2 * j + 1] + zero) / scale);
        c0 = max(0, min(15, c0));
        c1 = max(0, min(15, c1));
        y->qs[j] = (uint8_t) (c0 | (c1 << 4));
    }
}
// === REEX_QOQ END ===
