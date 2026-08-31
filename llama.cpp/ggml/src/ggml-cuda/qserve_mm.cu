// === REEX_QOQ BEGIN ===
#include "qserve_mm.cuh"
#include "ggml-qserve.h"

#include <cstdlib>
#include <cstdio>
#include <cstdint>

__device__ int qserve_s0_bf16_dev = 0;

namespace {

constexpr int kThreads = 256;
// One warp per output row; 8 rows share a staged activation vector.
constexpr int kWarpsPerBlock = kThreads / 32; // 8
constexpr int kRowTile = kWarpsPerBlock;

struct reex_qserve_a8_cache_state {
    ggml_backend_cuda_context * owner = nullptr;
    ggml_cuda_pool * pool = nullptr;
    const ggml_tensor * src1 = nullptr;
    const void * data = nullptr;
    cudaStream_t stream = nullptr;
    int64_t k = 0;
    int64_t tokens = 0;
    size_t nb[4] = {};
    int8_t * a_q = nullptr;
    float * a_s = nullptr;
    size_t a_q_size = 0;
    size_t a_s_size = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t calls = 0;
    uint64_t bypasses = 0;
    bool active = false;
};

thread_local reex_qserve_a8_cache_state reex_qserve_a8_cache;

static void reex_qserve_a8_cache_release_entry() {
    // The default CUDA pool is stack-backed, so release in reverse allocation order.
    if (reex_qserve_a8_cache.a_s != nullptr) {
        reex_qserve_a8_cache.pool->free(reex_qserve_a8_cache.a_s, reex_qserve_a8_cache.a_s_size);
    }
    if (reex_qserve_a8_cache.a_q != nullptr) {
        reex_qserve_a8_cache.pool->free(reex_qserve_a8_cache.a_q, reex_qserve_a8_cache.a_q_size);
    }
    reex_qserve_a8_cache.pool = nullptr;
    reex_qserve_a8_cache.src1 = nullptr;
    reex_qserve_a8_cache.data = nullptr;
    reex_qserve_a8_cache.stream = nullptr;
    reex_qserve_a8_cache.k = 0;
    reex_qserve_a8_cache.tokens = 0;
    reex_qserve_a8_cache.a_q = nullptr;
    reex_qserve_a8_cache.a_s = nullptr;
    reex_qserve_a8_cache.a_q_size = 0;
    reex_qserve_a8_cache.a_s_size = 0;
}

static bool reex_qserve_a8_cache_matches(
        const ggml_tensor * src1, cudaStream_t stream, int64_t k, int64_t tokens) {
    if (reex_qserve_a8_cache.src1 != src1 || reex_qserve_a8_cache.data != src1->data ||
        reex_qserve_a8_cache.stream != stream || reex_qserve_a8_cache.k != k ||
        reex_qserve_a8_cache.tokens != tokens) {
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        if (reex_qserve_a8_cache.nb[i] != src1->nb[i]) {
            return false;
        }
    }
    return true;
}

static __device__ __forceinline__ float reex_qserve_h2f_mm(const ggml_fp16_t h) {
    if (qserve_s0_bf16_dev) {
        return __uint_as_float((unsigned) ((unsigned short) h) << 16);
    }
    return __half2float(__ushort_as_half((unsigned short) h));
}

static __device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

static __device__ __forceinline__ int warp_reduce_sum(int v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__global__ void reex_qserve_quantize_a8_kernel(
        const float * __restrict__ src,
        int8_t * __restrict__ dst,
        float * __restrict__ scales,
        int k,
        int tokens) {
    const int token = blockIdx.x;
    if (token >= tokens) return;
    const float * row = src + (size_t) token * k;
    float local = 0.0f;
    for (int col = threadIdx.x; col < k; col += blockDim.x) {
        local = fmaxf(local, fabsf(row[col]));
    }
    local = warp_reduce_max(local);
    __shared__ float warp_max[kThreads / 32];
    if ((threadIdx.x & 31) == 0) {
        warp_max[threadIdx.x / 32] = local;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < (kThreads / 32)) ? warp_max[threadIdx.x] : 0.0f;
        v = warp_reduce_max(v);
        if (threadIdx.x == 0) {
            warp_max[0] = v;
        }
    }
    __syncthreads();
    const float amax = warp_max[0];
    const float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f;
    if (threadIdx.x == 0) {
        scales[token] = scale;
    }
    __syncthreads();
    int8_t * out = dst + (size_t) token * k;
    for (int col = threadIdx.x; col < k; col += blockDim.x) {
        int q = (int) rintf(row[col] / scale);
        q = max(-127, min(127, q));
        out[col] = (int8_t) q;
    }
}

// Warp-parallel multi-row GEMM: stage A once, each warp owns one W row.
// Prefill wins from A reuse; decode keeps row parallelism (unlike serial row-tile).
__global__ void reex_qserve_g64_w4a8_kernel_warp_rows(
        const block_qserve_g64 * __restrict__ w,
        const int8_t * __restrict__ a_q,
        const float * __restrict__ a_scale,
        float * __restrict__ out,
        int n,
        int k,
        int groups) {
    extern __shared__ int8_t a_sm[];

    const int row0 = (int) blockIdx.x * kRowTile;
    const int token = (int) blockIdx.y;
    if (row0 >= n) return;

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int row = row0 + warp;

    // Cooperative load of this token's activation row.
    const int8_t * arow = a_q + (size_t) token * k;
    for (int col = threadIdx.x; col < k; col += blockDim.x) {
        a_sm[col] = arow[col];
    }
    __syncthreads();

    if (row >= n) return;

    const block_qserve_g64 * wrow = w + (size_t) row * groups;
    const float s0 = reex_qserve_h2f_mm(wrow[0].s0);
    const float a_s = a_scale[token];

    int partial = 0;
    // Each lane owns groups stride-32; reuse s1/z for full group of 64.
    for (int g = lane; g < groups; g += 32) {
        const block_qserve_g64 & b = wrow[g];
        const int s1 = (int) b.s1;
        const int z  = (int) (int8_t) b.z;
        const int base = g * QK_QSERVE_G64;
#pragma unroll 4
        for (int j = 0; j < QK_QSERVE_G64; j += 2) {
            const uint8_t packed = b.qs[j >> 1];
            const int q0 =  packed       & 0x0f;
            const int q1 = (packed >> 4) & 0x0f;
            partial += (int) a_sm[base + j]     * (q0 * s1 + z);
            partial += (int) a_sm[base + j + 1] * (q1 * s1 + z);
        }
    }
    partial = warp_reduce_sum(partial);
    if (lane == 0) {
        out[(size_t) token * n + row] = (float) partial * s0 * a_s;
    }
}

} // namespace

void reex_cuda_qserve_a8_cache_begin(ggml_backend_cuda_context & ctx) {
    reex_qserve_a8_cache_release_entry();
    reex_qserve_a8_cache.owner = &ctx;
    reex_qserve_a8_cache.hits = 0;
    reex_qserve_a8_cache.misses = 0;
    reex_qserve_a8_cache.calls = 0;
    reex_qserve_a8_cache.bypasses = 0;
    reex_qserve_a8_cache.active = true;
}

void reex_cuda_qserve_a8_cache_end(ggml_backend_cuda_context & ctx) {
    if (!reex_qserve_a8_cache.active || reex_qserve_a8_cache.owner != &ctx) {
        return;
    }

    const char * trace = std::getenv("QSERVE_A8_CACHE_TRACE");
    if (trace != nullptr && std::atoi(trace) != 0) {
        std::fprintf(stderr,
                "QSERVE A8 cache: calls=%llu hits=%llu misses=%llu bypasses=%llu quantizations_saved=%llu\n",
                (unsigned long long) reex_qserve_a8_cache.calls,
                (unsigned long long) reex_qserve_a8_cache.hits,
                (unsigned long long) reex_qserve_a8_cache.misses,
                (unsigned long long) reex_qserve_a8_cache.bypasses,
                (unsigned long long) reex_qserve_a8_cache.hits);
    }

    reex_qserve_a8_cache_release_entry();
    reex_qserve_a8_cache.owner = nullptr;
    reex_qserve_a8_cache.active = false;
}

void reex_cuda_qserve_a8_cache_pause(ggml_backend_cuda_context & ctx) {
    if (reex_qserve_a8_cache.active && reex_qserve_a8_cache.owner == &ctx) {
        reex_qserve_a8_cache_release_entry();
        reex_qserve_a8_cache.active = false;
    }
}

void reex_cuda_qserve_a8_cache_resume(ggml_backend_cuda_context & ctx) {
    if (!reex_qserve_a8_cache.active && reex_qserve_a8_cache.owner == &ctx) {
        reex_qserve_a8_cache.active = true;
    }
}

void reex_cuda_qserve_g64_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_QSERVE_G64);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t k = src0->ne[0];
    const int64_t n = src0->ne[1];
    // Support batched tokens in ne1 (and collapse ne2/ne3 for simple dense GEMM).
    const int64_t tokens = src1->ne[1] * src1->ne[2] * src1->ne[3];
    GGML_ASSERT(src1->ne[0] == k);
    GGML_ASSERT(dst->ne[0] == n);
    GGML_ASSERT(ggml_nelements(dst) == n * tokens);
    GGML_ASSERT(k % QK_QSERVE_G64 == 0);
    // CUDA grid.y is 16-bit on older devices; keep batches within that limit.
    GGML_ASSERT(tokens > 0 && tokens <= 65535);
    // Shared A staging: Llama-3-8B FFN k=14336 → ~14 KiB.
    GGML_ASSERT(k * (int64_t) sizeof(int8_t) <= 48 * 1024);
    const int groups = (int) (k / QK_QSERVE_G64);
    {
        const int s0_bf16 = ggml_qserve_s0_is_bf16();
        CUDA_CHECK(cudaMemcpyToSymbol(qserve_s0_bf16_dev, &s0_bf16, sizeof(int)));
    }

    cudaStream_t stream = ctx.stream();
    int8_t * a_q = nullptr;
    float * a_s = nullptr;
    ggml_cuda_pool_alloc<int8_t> local_a_q;
    ggml_cuda_pool_alloc<float> local_a_s;

    // MUL_MAT_ID pauses the cache while it builds stack-local expert slices.
    ++reex_qserve_a8_cache.calls;
    const bool cacheable = reex_qserve_a8_cache.active && reex_qserve_a8_cache.owner == &ctx;
    if (cacheable && reex_qserve_a8_cache_matches(src1, stream, k, tokens)) {
        ++reex_qserve_a8_cache.hits;
        a_q = reex_qserve_a8_cache.a_q;
        a_s = reex_qserve_a8_cache.a_s;
    } else if (cacheable) {
        ++reex_qserve_a8_cache.misses;
        reex_qserve_a8_cache_release_entry();
        reex_qserve_a8_cache.pool = &ctx.pool();
        reex_qserve_a8_cache.src1 = src1;
        reex_qserve_a8_cache.data = src1->data;
        reex_qserve_a8_cache.stream = stream;
        reex_qserve_a8_cache.k = k;
        reex_qserve_a8_cache.tokens = tokens;
        for (int i = 0; i < 4; ++i) {
            reex_qserve_a8_cache.nb[i] = src1->nb[i];
        }
        a_q = (int8_t *) reex_qserve_a8_cache.pool->alloc(
                (size_t) tokens * (size_t) k * sizeof(int8_t), &reex_qserve_a8_cache.a_q_size);
        a_s = (float *) reex_qserve_a8_cache.pool->alloc(
                (size_t) tokens * sizeof(float), &reex_qserve_a8_cache.a_s_size);
        reex_qserve_a8_cache.a_q = a_q;
        reex_qserve_a8_cache.a_s = a_s;
        reex_qserve_quantize_a8_kernel<<<(unsigned) tokens, kThreads, 0, stream>>>(
                (const float *) src1->data, a_q, a_s, (int) k, (int) tokens);
    } else {
        ++reex_qserve_a8_cache.bypasses;
        a_q = local_a_q.alloc(ctx.pool(), (size_t) tokens * (size_t) k);
        a_s = local_a_s.alloc(ctx.pool(), (size_t) tokens);
        reex_qserve_quantize_a8_kernel<<<(unsigned) tokens, kThreads, 0, stream>>>(
                (const float *) src1->data, a_q, a_s, (int) k, (int) tokens);
    }

    const int row_blocks = (int) ((n + kRowTile - 1) / kRowTile);
    dim3 grid((unsigned) row_blocks, (unsigned) tokens);
    const size_t smem = (size_t) k * sizeof(int8_t);
    reex_qserve_g64_w4a8_kernel_warp_rows<<<grid, kThreads, smem, stream>>>(
            (const block_qserve_g64 *) src0->data,
            a_q,
            a_s,
            (float *) dst->data,
            (int) n, (int) k, groups);
}
// === REEX_QOQ END ===
