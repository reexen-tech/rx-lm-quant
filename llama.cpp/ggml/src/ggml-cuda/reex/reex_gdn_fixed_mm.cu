#include "reex_gdn_fixed_mm.cuh"
#include "../convert.cuh"

#ifdef GGML_REEX_LINEAR_ATTN_FIXED_SIM

#ifndef GGML_REEX_BF16_SCALE
#error "REEX GDN fixed-point MAC requires GGML_REEX_BF16_SCALE"
#endif

// F32 or BF16 containers (GDN_STEP_BF16 stores canonical state as BF16).
// Values are promoted to F32, then groups of 64 along the reduction dim are
// fake-quantized independently (last group may be short). Integer MAC, then
// BF16 scales.

static __device__ __forceinline__ float reex_fixed_bf16_scale(float value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat162float(__float2bfloat16(value));
#else
    union {
        float    f;
        uint32_t u;
    } bits = { value };
    bits.u += 0x7fffu + ((bits.u >> 16) & 1u);
    bits.u &= 0xffff0000u;
    return bits.f;
#endif
}

static __device__ __forceinline__ int reex_fixed_quant_code(float value, float scale, int qmax) {
    if (scale == 0.0f) {
        return 0;
    }
    return max(-qmax, min(qmax, __float2int_rn(value / scale)));
}

static __device__ __forceinline__ float reex_fixed_block_amax(float * red, float mine, int tid) {
    red[tid] = mine;
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            red[tid] = fmaxf(red[tid], red[tid + stride]);
        }
        __syncthreads();
    }
    const float amax = red[0];
    __syncthreads();
    return amax;
}

static __device__ __forceinline__ int32_t reex_fixed_block_isum(int32_t * ired, int32_t mine, int tid) {
    ired[tid] = mine;
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            ired[tid] += ired[tid + stride];
        }
        __syncthreads();
    }
    const int32_t acc = ired[0];
    __syncthreads();
    return acc;
}

// dst[m, n] = sum_k src0[k, m] * src1[k, n] with per-64 INT fake quant.
// One block per (m, n, batch). 64 threads cover one quant group.
template <typename Ta, typename Tb>
static __global__ void reex_gdn_fixed_mm_kernel(
        const Ta    * a,
        const Tb    * b,
        float       * dst,
        int           K,
        int           M,
        int           N,
        int           a_s1, int a_s2, int a_s3,
        int           b_s1, int b_s2, int b_s3,
        int           d_s1, int d_s2, int d_s3,
        int           ne12, int r2, int r3,
        int           qmax_a, int qmax_b,
        int           batch0) {
    const int m     = (int) blockIdx.x;
    const int n     = (int) blockIdx.y;
    const int batch = batch0 + (int) blockIdx.z;
    const int tid   = (int) threadIdx.x;

    if (m >= M || n >= N) {
        return;
    }

    const int i12 = batch % ne12;
    const int i13 = batch / ne12;
    const int i02 = i12 / r2;
    const int i03 = i13 / r3;

    a   += (int64_t) i02 * a_s2 + (int64_t) i03 * a_s3 + (int64_t) m * a_s1;
    b   += (int64_t) i12 * b_s2 + (int64_t) i13 * b_s3 + (int64_t) n * b_s1;
    dst += (int64_t) i12 * d_s2 + (int64_t) i13 * d_s3 + (int64_t) n * d_s1 + m;

    __shared__ float   red[64];
    __shared__ int32_t ired[64];

    float sum = 0.0f;
    const int n_groups = (K + 63) / 64;
    for (int g = 0; g < n_groups; ++g) {
        const int k = g * 64 + tid;
        const float va = k < K ? ggml_cuda_cast<float>(a[k]) : 0.0f;
        const float vb = k < K ? ggml_cuda_cast<float>(b[k]) : 0.0f;

        const float amax_a = reex_fixed_block_amax(red, k < K ? fabsf(va) : 0.0f, tid);
        const float amax_b = reex_fixed_block_amax(red, k < K ? fabsf(vb) : 0.0f, tid);
        const float scale_a = amax_a == 0.0f ? 0.0f : reex_fixed_bf16_scale(amax_a / (float) qmax_a);
        const float scale_b = amax_b == 0.0f ? 0.0f : reex_fixed_bf16_scale(amax_b / (float) qmax_b);

        const int qa = k < K ? reex_fixed_quant_code(va, scale_a, qmax_a) : 0;
        const int qb = k < K ? reex_fixed_quant_code(vb, scale_b, qmax_b) : 0;
        const int32_t acc = reex_fixed_block_isum(ired, qa * qb, tid);
        sum += (float) acc * scale_a * scale_b;
    }

    if (tid == 0) {
        dst[0] = sum;
    }
}

// AR matmul(S×1, 1×S): k δᵀ. K=1 so the inner product is a single integer
// multiply. Same contract as GEMM: INT codes, then × BF16 scales.
// Quantize k along dim0 as INT8 groups of 64, δ along dim1 as INT16 groups of 64.
template <typename Tk, typename Td>
static __global__ void reex_gdn_fixed_outer_kernel(
        const Tk    * k,
        const Td    * d,
        float       * dst,
        int           S,
        int           k_s2,
        int           d_s1, int d_s2,
        int           o_s1, int o_s2,
        int           qmax_k, int qmax_d) {
    const int batch = (int) blockIdx.x;
    const int tid   = (int) threadIdx.x;

    k   += (int64_t) batch * k_s2;
    d   += (int64_t) batch * d_s2;
    dst += (int64_t) batch * o_s2;

    const int n_groups = (S + 63) / 64;
    extern __shared__ char smem_raw[];
    int32_t * k_code = (int32_t *) smem_raw;
    int32_t * d_code = k_code + S;
    float   * sk_g   = (float *) (d_code + S);
    float   * sd_g   = sk_g + n_groups;
    __shared__ float red[64];

    for (int g = 0; g < n_groups; ++g) {
        const int i = g * 64 + tid;
        const float kv = i < S ? ggml_cuda_cast<float>(k[i]) : 0.0f;           // first column of repeated K
        const float dv = i < S ? ggml_cuda_cast<float>(d[i * d_s1]) : 0.0f;    // δ along ne[1]
        const float amax_k = reex_fixed_block_amax(red, i < S ? fabsf(kv) : 0.0f, tid);
        const float amax_d = reex_fixed_block_amax(red, i < S ? fabsf(dv) : 0.0f, tid);
        const float sk = amax_k == 0.0f ? 0.0f : reex_fixed_bf16_scale(amax_k / (float) qmax_k);
        const float sd = amax_d == 0.0f ? 0.0f : reex_fixed_bf16_scale(amax_d / (float) qmax_d);
        if (i < S) {
            k_code[i] = reex_fixed_quant_code(kv, sk, qmax_k);
            d_code[i] = reex_fixed_quant_code(dv, sd, qmax_d);
        }
        if (tid == 0) {
            sk_g[g] = sk;
            sd_g[g] = sd;
        }
        __syncthreads();
    }

    for (int col = tid; col < S; col += 64) {
        const int32_t dc = d_code[col];
        const float   sd = sd_g[col / 64];
        float * dst_col = dst + (int64_t) col * o_s1;
        for (int row = 0; row < S; ++row) {
            dst_col[row] = (float) (k_code[row] * dc) * sk_g[row / 64] * sd;
        }
    }
}

static bool reex_fixed_bits_ok(int bits) {
    return bits == 8 || bits == 16;
}

bool ggml_cuda_reex_gdn_fixed_mm_tagged(const ggml_tensor * dst) {
    return dst != nullptr &&
           dst->op == GGML_OP_MUL_MAT &&
           ggml_get_op_params_i32(dst, 2) != 0 &&
           reex_fixed_bits_ok(ggml_get_op_params_i32(dst, 3)) &&
           reex_fixed_bits_ok(ggml_get_op_params_i32(dst, 4));
}

bool ggml_cuda_reex_gdn_fixed_mul_tagged(const ggml_tensor * dst) {
    return dst != nullptr &&
           dst->op == GGML_OP_MUL &&
           ggml_get_op_params_i32(dst, 0) != 0 &&
           reex_fixed_bits_ok(ggml_get_op_params_i32(dst, 1)) &&
           reex_fixed_bits_ok(ggml_get_op_params_i32(dst, 2));
}

static int reex_fixed_stride_elems(const ggml_tensor * t, int dim) {
    const size_t ts = ggml_type_size(t->type);
    GGML_ASSERT(ts > 0 && t->nb[dim] % ts == 0);
    return (int) (t->nb[dim] / ts);
}

static bool reex_fixed_type_ok(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_BF16;
}

template <typename Ta, typename Tb>
static void reex_launch_fixed_mm(
        ggml_backend_cuda_context & ctx,
        const Ta * a, const Tb * b, float * d,
        int K, int M, int N,
        int a_s1, int a_s2, int a_s3,
        int b_s1, int b_s2, int b_s3,
        int d_s1, int d_s2, int d_s3,
        int ne12, int r2, int r3,
        int qmax_a, int qmax_b,
        int64_t nbatch) {
    constexpr int64_t max_grid = 65535;
    cudaStream_t stream = ctx.stream();
    int64_t batch0 = 0;
    while (batch0 < nbatch) {
        const int nbatch_this = (int) ((nbatch - batch0) < max_grid ? (nbatch - batch0) : max_grid);
        const dim3 grid((unsigned) M, (unsigned) N, (unsigned) nbatch_this);
        reex_gdn_fixed_mm_kernel<Ta, Tb><<<grid, 64, 0, stream>>>(
            a, b, d, K, M, N,
            a_s1, a_s2, a_s3, b_s1, b_s2, b_s3, d_s1, d_s2, d_s3,
            ne12, r2, r3, qmax_a, qmax_b, (int) batch0);
        batch0 += nbatch_this;
    }
}

void ggml_cuda_op_reex_gdn_fixed_mm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    GGML_ASSERT(reex_fixed_type_ok(src0->type));
    GGML_ASSERT(reex_fixed_type_ok(src1->type));
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == ggml_type_size(src0->type));
    GGML_ASSERT(src1->nb[0] == ggml_type_size(src1->type));
    GGML_ASSERT(dst->nb[0]  == sizeof(float));

    const int src0_bits = ggml_get_op_params_i32(dst, 3);
    const int src1_bits = ggml_get_op_params_i32(dst, 4);
    GGML_ASSERT(reex_fixed_bits_ok(src0_bits));
    GGML_ASSERT(reex_fixed_bits_ok(src1_bits));
    const int qmax_a = src0_bits == 8 ? 127 : 32767;
    const int qmax_b = src1_bits == 8 ? 127 : 32767;

    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    const int N = (int) src1->ne[1];
    GGML_ASSERT(src1->ne[0] == src0->ne[0]);
    GGML_ASSERT(dst->ne[0] == src0->ne[1]);
    GGML_ASSERT(dst->ne[1] == src1->ne[1]);
    GGML_ASSERT(src1->ne[2] % src0->ne[2] == 0);
    GGML_ASSERT(src1->ne[3] % src0->ne[3] == 0);
    GGML_ASSERT(dst->ne[2] == src1->ne[2]);
    GGML_ASSERT(dst->ne[3] == src1->ne[3]);
    GGML_ASSERT(M >= 1 && N >= 1 && K >= 1);
    GGML_ASSERT(M <= 65535 && N <= 65535);

    const int a_s1 = reex_fixed_stride_elems(src0, 1);
    const int a_s2 = reex_fixed_stride_elems(src0, 2);
    const int a_s3 = reex_fixed_stride_elems(src0, 3);
    const int b_s1 = reex_fixed_stride_elems(src1, 1);
    const int b_s2 = reex_fixed_stride_elems(src1, 2);
    const int b_s3 = reex_fixed_stride_elems(src1, 3);
    const int d_s1 = reex_fixed_stride_elems(dst,  1);
    const int d_s2 = reex_fixed_stride_elems(dst,  2);
    const int d_s3 = reex_fixed_stride_elems(dst,  3);
    const int ne12 = (int) src1->ne[2];
    const int r2   = (int) (src1->ne[2] / src0->ne[2]);
    const int r3   = (int) (src1->ne[3] / src0->ne[3]);
    GGML_ASSERT(r2 >= 1 && r3 >= 1);

    const int64_t nbatch = src1->ne[2] * src1->ne[3];
    float * d = (float *) dst->data;
    const bool a_bf16 = src0->type == GGML_TYPE_BF16;
    const bool b_bf16 = src1->type == GGML_TYPE_BF16;
    if (!a_bf16 && !b_bf16) {
        reex_launch_fixed_mm(ctx, (const float *) src0->data, (const float *) src1->data, d,
            K, M, N, a_s1, a_s2, a_s3, b_s1, b_s2, b_s3, d_s1, d_s2, d_s3,
            ne12, r2, r3, qmax_a, qmax_b, nbatch);
    } else if (a_bf16 && !b_bf16) {
        reex_launch_fixed_mm(ctx, (const nv_bfloat16 *) src0->data, (const float *) src1->data, d,
            K, M, N, a_s1, a_s2, a_s3, b_s1, b_s2, b_s3, d_s1, d_s2, d_s3,
            ne12, r2, r3, qmax_a, qmax_b, nbatch);
    } else if (!a_bf16 && b_bf16) {
        reex_launch_fixed_mm(ctx, (const float *) src0->data, (const nv_bfloat16 *) src1->data, d,
            K, M, N, a_s1, a_s2, a_s3, b_s1, b_s2, b_s3, d_s1, d_s2, d_s3,
            ne12, r2, r3, qmax_a, qmax_b, nbatch);
    } else {
        reex_launch_fixed_mm(ctx, (const nv_bfloat16 *) src0->data, (const nv_bfloat16 *) src1->data, d,
            K, M, N, a_s1, a_s2, a_s3, b_s1, b_s2, b_s3, d_s1, d_s2, d_s3,
            ne12, r2, r3, qmax_a, qmax_b, nbatch);
    }
}

template <typename Tk, typename Td>
static void reex_launch_fixed_outer(
        ggml_backend_cuda_context & ctx,
        const Tk * k, const Td * d, float * o,
        int S, int n2, int k_s2, int d_s1, int d_s2, int o_s1, int o_s2,
        int qmax_k, int qmax_d) {
    cudaStream_t stream = ctx.stream();
    const int n_groups = (S + 63) / 64;
    const size_t smem = (size_t) S * 2 * sizeof(int32_t) + (size_t) n_groups * 2 * sizeof(float);
    GGML_ASSERT(n2 <= 65535);
    reex_gdn_fixed_outer_kernel<Tk, Td><<<n2, 64, smem, stream>>>(
        k, d, o, S, k_s2, d_s1, d_s2, o_s1, o_s2, qmax_k, qmax_d);
}

void ggml_cuda_op_reex_gdn_fixed_mul(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    GGML_ASSERT(src0 != nullptr && src1 != nullptr);
    GGML_ASSERT(reex_fixed_type_ok(src0->type) && reex_fixed_type_ok(src1->type) && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == ggml_type_size(src0->type));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    const int src0_bits = ggml_get_op_params_i32(dst, 1);
    const int src1_bits = ggml_get_op_params_i32(dst, 2);
    GGML_ASSERT(reex_fixed_bits_ok(src0_bits));
    GGML_ASSERT(reex_fixed_bits_ok(src1_bits));

    // AR k δᵀ after ggml_repeat(k, s): [S, S, H, n_seqs] * [1, S, H, n_seqs]
    GGML_ASSERT(src1->ne[0] == 1);
    GGML_ASSERT(src0->ne[0] == src0->ne[1]);
    GGML_ASSERT(src1->ne[1] == src0->ne[1]);
    GGML_ASSERT(dst->ne[0] == src0->ne[0] && dst->ne[1] == src0->ne[1]);
    GGML_ASSERT(src0->ne[2] == src1->ne[2] && src0->ne[3] == src1->ne[3]);
    GGML_ASSERT(dst->ne[2] == src0->ne[2] && dst->ne[3] == src0->ne[3]);

    const int S = (int) src0->ne[0];
    GGML_ASSERT(S >= 1 && S <= 4096);

    const int d_s1 = reex_fixed_stride_elems(src1, 1);
    const int o_s1 = reex_fixed_stride_elems(dst, 1);
    GGML_ASSERT(src1->nb[0] == ggml_type_size(src1->type) || src1->ne[0] == 1);

    const int k_s2 = reex_fixed_stride_elems(src0, 2);
    const int k_s3 = reex_fixed_stride_elems(src0, 3);
    const int d_s2 = reex_fixed_stride_elems(src1, 2);
    const int d_s3 = reex_fixed_stride_elems(src1, 3);
    const int o_s2 = reex_fixed_stride_elems(dst, 2);
    const int o_s3 = reex_fixed_stride_elems(dst, 3);

    const int qmax_k = src0_bits == 8 ? 127 : 32767;
    const int qmax_d = src1_bits == 8 ? 127 : 32767;
    const int n2 = (int) src0->ne[2];
    const bool k_bf16 = src0->type == GGML_TYPE_BF16;
    const bool d_bf16 = src1->type == GGML_TYPE_BF16;

    for (int64_t i3 = 0; i3 < src0->ne[3]; ++i3) {
        float * o = (float *) dst->data + i3 * o_s3;
        if (!k_bf16 && !d_bf16) {
            reex_launch_fixed_outer(ctx,
                (const float *) src0->data + i3 * k_s3,
                (const float *) src1->data + i3 * d_s3,
                o, S, n2, k_s2, d_s1, d_s2, o_s1, o_s2, qmax_k, qmax_d);
        } else if (k_bf16 && !d_bf16) {
            reex_launch_fixed_outer(ctx,
                (const nv_bfloat16 *) src0->data + i3 * k_s3,
                (const float *) src1->data + i3 * d_s3,
                o, S, n2, k_s2, d_s1, d_s2, o_s1, o_s2, qmax_k, qmax_d);
        } else if (!k_bf16 && d_bf16) {
            reex_launch_fixed_outer(ctx,
                (const float *) src0->data + i3 * k_s3,
                (const nv_bfloat16 *) src1->data + i3 * d_s3,
                o, S, n2, k_s2, d_s1, d_s2, o_s1, o_s2, qmax_k, qmax_d);
        } else {
            reex_launch_fixed_outer(ctx,
                (const nv_bfloat16 *) src0->data + i3 * k_s3,
                (const nv_bfloat16 *) src1->data + i3 * d_s3,
                o, S, n2, k_s2, d_s1, d_s2, o_s1, o_s2, qmax_k, qmax_d);
        }
    }
}

#endif
