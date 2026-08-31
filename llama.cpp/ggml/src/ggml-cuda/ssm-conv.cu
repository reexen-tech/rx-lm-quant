#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

// === REEX BEGIN: BF16×BF16 Conv MAC (pipeline) and fixed-point operand simulation ===
#ifdef GGML_REEX_BF16_PIPELINE
// Both operands are BF16; the product is also rounded to BF16, then added in F32.
static __device__ __forceinline__ float reex_ssm_conv_bf16xbf16(float x, float w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat162float(__hmul(__float2bfloat16(x), __float2bfloat16(w)));
#else
    union {
        float    f;
        uint32_t u;
    } bx = { x }, bw = { w };
    const uint32_t rx = 0x7fffu + ((bx.u >> 16) & 1u);
    const uint32_t rw = 0x7fffu + ((bw.u >> 16) & 1u);
    bx.u += rx; bx.u &= 0xffff0000u;
    bw.u += rw; bw.u &= 0xffff0000u;
    union {
        float    f;
        uint32_t u;
    } prod = { bx.f * bw.f };
    const uint32_t rp = 0x7fffu + ((prod.u >> 16) & 1u);
    prod.u += rp;
    prod.u &= 0xffff0000u;
    return prod.f;
#endif
}
#endif

#ifdef GGML_REEX_LINEAR_ATTN_FIXED_SIM
static __device__ __forceinline__ float reex_conv_bf16_scale(float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat162float(__float2bfloat16(scale));
#else
    union {
        float    f;
        uint32_t u;
    } bits = { scale };
    const uint32_t rounding_bias = 0x7fffu + ((bits.u >> 16) & 1u);
    bits.u += rounding_bias;
    bits.u &= 0xffff0000u;
    return bits.f;
#endif
}

template <int qmax>
static __device__ __forceinline__ int reex_conv_quant_code(float value, float scale) {
    if (scale == 0.0f) {
        return 0;
    }
    return max(-qmax, min(qmax, __float2int_rn(value / scale)));
}

// INT16 activation x INT8 (or native-dequant) weight: integer MAC, then scale product.
// Q4/Q8 GGUF weights are dequantized to F32 before this kernel and keep those
// reconstructed values (weight_bits != 0) so native integer codes are not requantized.
template <size_t d_conv>
static __device__ __forceinline__ float reex_conv_fixed_mac(
        const float * x,
        const float * w,
        float x_scale,
        float w_scale,
        int weight_bits) {
    int32_t acc = 0;
    float   mixed = 0.0f;
#pragma unroll
    for (size_t j = 0; j < d_conv; ++j) {
        const int qx = reex_conv_quant_code<32767>(x[j], x_scale);
        if (weight_bits == 0) {
            acc += qx * reex_conv_quant_code<127>(w[j], w_scale);
        } else {
            mixed += (float) qx * w[j];
        }
    }
    return weight_bits == 0 ? (float) acc * x_scale * w_scale : mixed * x_scale;
}
#endif
// === REEX END ===

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t, const bool fixed_sim, const int weight_bits) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#ifdef GGML_REEX_LINEAR_ATTN_FIXED_SIM
        if (fixed_sim) {
        float x_win[d_conv];
        float x_amax = 0.0f;
        float w_amax = 0.0f;
        for (size_t j = 0; j < d_conv; j++) {
            x_win[j] = x[(i + j) % d_conv];
            x_amax = fmaxf(x_amax, fabsf(x_win[j]));
            w_amax = fmaxf(w_amax, fabsf(w[j]));
        }
        const float x_scale = x_amax == 0.0f ? 0.0f : reex_conv_bf16_scale(x_amax / 32767.0f);
        const float w_scale = w_amax == 0.0f ? 0.0f : reex_conv_bf16_scale(w_amax / 127.0f);
        sumf = reex_conv_fixed_mac<d_conv>(x_win, w, x_scale, w_scale, weight_bits);
        } else
#endif
        {
        for (size_t j = 0; j < d_conv; j++) {
#ifdef GGML_REEX_BF16_PIPELINE
            sumf += reex_ssm_conv_bf16xbf16(x[(i + j) % d_conv], w[j]);
#else
            sumf += x[(i + j) % d_conv] * w[j];
#endif
        }
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t,
                                               const bool fixed_sim, const int weight_bits) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#ifdef GGML_REEX_LINEAR_ATTN_FIXED_SIM
        if (fixed_sim) {
        float x_win[d_conv];
        float x_amax = 0.0f;
        float w_amax = 0.0f;
        for (size_t j = 0; j < d_conv; j++) {
            x_win[j] = smem[tid * n_cols + i + j];
            x_amax = fmaxf(x_amax, fabsf(x_win[j]));
            w_amax = fmaxf(w_amax, fabsf(w[j]));
        }
        const float x_scale = x_amax == 0.0f ? 0.0f : reex_conv_bf16_scale(x_amax / 32767.0f);
        const float w_scale = w_amax == 0.0f ? 0.0f : reex_conv_bf16_scale(w_amax / 127.0f);
        sumf = reex_conv_fixed_mac<d_conv>(x_win, w, x_scale, w_scale, weight_bits);
        } else
#endif
        {
        for (size_t j = 0; j < d_conv; j++) {
#ifdef GGML_REEX_BF16_PIPELINE
            sumf += reex_ssm_conv_bf16xbf16(smem[tid * n_cols + i + j], w[j]);
#else
            sumf += smem[tid * n_cols + i + j] * w[j];
#endif
        }
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, const bool fixed_sim, const int weight_bits, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t, fixed_sim, weight_bits);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t, fixed_sim, weight_bits);
        }
    };

    switch (nc) {
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 3, 4, 5, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

// === REEX BEGIN: restrict fixed-point convolution simulation to tagged Qwen3.5 nodes ===
#ifdef GGML_REEX_LINEAR_ATTN_FIXED_SIM
    const bool fixed_sim = ggml_get_op_params_i32(dst, 0) != 0;
    const int weight_bits = ggml_get_op_params_i32(dst, 1);
#else
    const bool fixed_sim = false;
    const int weight_bits = 0;
#endif
// === REEX END ===

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, fixed_sim, weight_bits, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, fixed_sim, weight_bits, stream);
    }
}
