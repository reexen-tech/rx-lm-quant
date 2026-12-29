// === REEX BEGIN: SIMT GEMM with BF16 FMA (2D mul_mat + 3D mul_mat_id) ===
#include "reex_bf16_fma_mm.cuh"

#ifdef GGML_REEX_BF16_FMA

#include "../convert.cuh"
#include "../common-arch.cuh"
#include "../common-math.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// One warp per output row x token tile. Inner FMA matches decode mmvf:
// F32 y packed to BF16, nv_bfloat162 acc via ggml_cuda_mad -> HFMA2.BF16_V2,
// then two lanes promoted to float and warp-reduced. dst stays F32.
template <int tile>
static __global__ void reex_bf16_fma_mm_kernel(
        const nv_bfloat16 * x,
        const float       * y,
        float             * dst,
        const int ncols2,
        const int stride_row,
        const int stride_col_y2,
        const int stride_col_dst,
        const int col0,
        const int ncols_this) {
#ifdef AMPERE_MMA_AVAILABLE
    const int row     = blockIdx.x;
    const int tile_id = blockIdx.y;
    const int tid     = threadIdx.x;
    const int j_base  = col0 + tile_id * tile;

    const nv_bfloat162 * x2 = (const nv_bfloat162 *) (x + row * stride_row);
    const float2       * y2 = (const float2 *) y;

    nv_bfloat162 sumb2[tile];
#pragma unroll
    for (int j = 0; j < tile; ++j) {
        sumb2[j] = ggml_cuda_cast<nv_bfloat162>(make_float2(0.0f, 0.0f));
    }

    for (int col2 = tid; col2 < ncols2; col2 += blockDim.x) {
        const nv_bfloat162 tmpx = x2[col2];
#pragma unroll
        for (int j = 0; j < tile; ++j) {
            if (j < ncols_this) {
                const nv_bfloat162 tmpy = ggml_cuda_cast<nv_bfloat162>(
                    y2[(int64_t) (j_base + j) * stride_col_y2 + col2]);
                ggml_cuda_mad(sumb2[j], tmpx, tmpy);
            }
        }
    }

    float sumf[tile];
#pragma unroll
    for (int j = 0; j < tile; ++j) {
        if (j < ncols_this) {
            const float2 tmp = ggml_cuda_cast<float2>(sumb2[j]);
            sumf[j] = warp_reduce_sum(tmp.x + tmp.y);
        }
    }

    if (tid < ncols_this) {
        dst[(int64_t) (j_base + tid) * stride_col_dst + row] = sumf[tid];
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(x, y, dst, ncols2, stride_row, stride_col_y2, stride_col_dst, col0, ncols_this);
#endif // AMPERE_MMA_AVAILABLE
}

template <int tile>
static void launch_reex_bf16_fma_mm(
        const nv_bfloat16 * x, const float * y, float * dst,
        const int64_t nrows, const int64_t ncols2,
        const int64_t stride_row, const int64_t stride_col_y2, const int64_t stride_col_dst,
        const int col0, const int ncols_this, const int ntiles, cudaStream_t stream) {
    if (ntiles <= 0 || ncols_this <= 0) {
        return;
    }
    const dim3 block_nums((unsigned) nrows, (unsigned) ntiles, 1);
    const dim3 block_dims(WARP_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    ggml_cuda_kernel_launch(reex_bf16_fma_mm_kernel<tile>, launch_params,
        x, y, dst, (int) ncols2, (int) stride_row, (int) stride_col_y2, (int) stride_col_dst,
        col0, ncols_this);
}

// One warp per (output row, expert slot, token). Tokens do not share a weight
// matrix, so this matches mmvf's is_multi_token_id indexing, not the 2D tile.
static __global__ void reex_bf16_fma_mm_id_kernel(
        const nv_bfloat16 * x,
        const float       * y,
        const int32_t     * ids,
        float             * dst,
        const int ncols2,
        const int stride_row,
        const int stride_col_y,
        const int stride_col_dst,
        const int stride_channel_x,
        const int stride_channel_y,
        const int stride_channel_dst,
        const int ids_stride,
        const int nchannels_y,
        const int token0) {
#ifdef AMPERE_MMA_AVAILABLE
    const int row   = blockIdx.x;
    const int slot  = blockIdx.y;
    const int token = token0 + (int) blockIdx.z;
    const int tid   = threadIdx.x;

    const int expert    = ids[slot + token * ids_stride];
    const int channel_y = slot % nchannels_y;

    const nv_bfloat162 * x2 = (const nv_bfloat162 *) (
        x + (int64_t) expert * stride_channel_x + (int64_t) row * stride_row);
    const float2 * y2 = (const float2 *) (
        y + (int64_t) token * stride_col_y + (int64_t) channel_y * stride_channel_y);

    nv_bfloat162 sumb2 = ggml_cuda_cast<nv_bfloat162>(make_float2(0.0f, 0.0f));
    for (int col2 = tid; col2 < ncols2; col2 += WARP_SIZE) {
        ggml_cuda_mad(sumb2, x2[col2], ggml_cuda_cast<nv_bfloat162>(y2[col2]));
    }
    const float2 tmp = ggml_cuda_cast<float2>(sumb2);
    const float sumf = warp_reduce_sum(tmp.x + tmp.y);
    if (tid == 0) {
        dst[(int64_t) token * stride_col_dst + (int64_t) slot * stride_channel_dst + row] = sumf;
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(x, y, ids, dst, ncols2, stride_row, stride_col_y, stride_col_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst, ids_stride, nchannels_y, token0);
#endif // AMPERE_MMA_AVAILABLE
}

#endif // !HIP && !MUSA

bool ggml_cuda_should_use_reex_bf16_fma_mm(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(src0, src1, dst, cc);
    return false;
#else
    if (src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !bf16_mma_hardware_available(cc)) {
        return false;
    }
    // TODO(GGML_REEX_BF16_FMA): PREC_F32 skips us (attention KQ). Same packed
    // BF16 FMA is possible for F32×F32 activation GEMM; left for later.
    if (!fast_fp16_available(cc) || ggml_prec_get_acc(dst) != GGML_PREC_UNDEFINED) {
        return false;
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne11 = src1->ne[1];
    // Prefill only (decode 2D stays on mmvf). Any 2D BF16 mul_mat N.
    if (ne11 <= 1 || ne00 % 2 != 0) {
        return false;
    }
    // TODO(GGML_REEX_BF16_FMA): also catch ne[2]!=1 batched 2D (n_seq>1).
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const size_t ts0 = ggml_type_size(src0->type);
    const size_t ts1 = ggml_type_size(src1->type);
    const size_t tsd = ggml_type_size(dst->type);
    if (src0->nb[0] != ts0 || src1->nb[0] != ts1 || dst->nb[0] != tsd) {
        return false;
    }
    if (src0->nb[1] % (2 * ts0) != 0 || src1->nb[1] % (2 * ts1) != 0) {
        return false;
    }
    return true;
#endif
}

void ggml_cuda_op_reex_bf16_fma_mm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    GGML_ABORT("reex BF16 FMA GEMM is NVIDIA-only");
#else
    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t ncols     = src0->ne[0];
    const int64_t nrows     = src0->ne[1];
    const int64_t ncols_dst = src1->ne[1];
    GGML_ASSERT(ncols % 2 == 0);
    GGML_ASSERT(src1->ne[0] == ncols);
    GGML_ASSERT(dst->ne[0] == nrows);
    GGML_ASSERT(dst->ne[1] == ncols_dst);

    const int64_t stride_row     = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t stride_col_y   = src1->nb[1] / ggml_type_size(src1->type);
    const int64_t stride_col_dst = dst->nb[1]  / ggml_type_size(dst->type);
    GGML_ASSERT(stride_row % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);

    constexpr int tile = 8;
    constexpr int64_t max_ntiles_y = 65535; // CUDA grid.y limit
    const int64_t n_full = ncols_dst / tile;
    const int rem        = (int) (ncols_dst % tile);
    cudaStream_t stream = ctx.stream();
    const nv_bfloat16 * x = (const nv_bfloat16 *) src0->data;
    const float       * y = (const float       *) src1->data;
    float             * d = (float             *) dst->data;

    int64_t tile0 = 0;
    while (tile0 < n_full) {
        const int ntiles = (int) ((n_full - tile0) < max_ntiles_y ? (n_full - tile0) : max_ntiles_y);
        launch_reex_bf16_fma_mm<tile>(
            x, y, d, nrows, ncols / 2, stride_row, stride_col_y / 2, stride_col_dst,
            (int) (tile0 * tile), tile, ntiles, stream);
        tile0 += ntiles;
    }
    launch_reex_bf16_fma_mm<tile>(
        x, y, d, nrows, ncols / 2, stride_row, stride_col_y / 2, stride_col_dst,
        (int) (n_full * tile), rem, rem > 0 ? 1 : 0, stream);
#endif
}

bool ggml_cuda_should_use_reex_bf16_fma_mm_id(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, int cc) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(src0, src1, ids, dst, cc);
    return false;
#else
    if (!ids || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !bf16_mma_hardware_available(cc)) {
        return false;
    }
    if (!fast_fp16_available(cc) || ggml_prec_get_acc(dst) != GGML_PREC_UNDEFINED) {
        return false;
    }

    const int64_t ne00 = src0->ne[0];
    if (ne00 % 2 != 0 || src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (src1->ne[0] != ne00 || dst->ne[0] != src0->ne[1]) {
        return false;
    }
    if (ids->ne[0] != dst->ne[1] || ids->ne[1] != src1->ne[2] || dst->ne[2] != src1->ne[2]) {
        return false;
    }
    if (ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    if (src1->ne[1] < 1 || dst->ne[1] % src1->ne[1] != 0) {
        return false;
    }

    const size_t ts0 = ggml_type_size(src0->type);
    const size_t ts1 = ggml_type_size(src1->type);
    const size_t tsd = ggml_type_size(dst->type);
    if (src0->nb[0] != ts0 || src1->nb[0] != ts1 || dst->nb[0] != tsd) {
        return false;
    }
    if (ids->nb[0] != ggml_type_size(ids->type)) {
        return false;
    }
    if (src0->nb[1] % (2 * ts0) != 0 || src0->nb[2] % (2 * ts0) != 0) {
        return false;
    }
    if (src1->nb[1] % (2 * ts1) != 0 || src1->nb[2] % (2 * ts1) != 0) {
        return false;
    }
    return true;
#endif
}

void ggml_cuda_op_reex_bf16_fma_mm_id(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst);
    GGML_ABORT("reex BF16 FMA GEMM is NVIDIA-only");
#else
    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ids && ids->type == GGML_TYPE_I32);

    const int64_t ncols         = src0->ne[0];
    const int64_t nrows         = src0->ne[1];
    const int64_t nchannels_y   = src1->ne[1];
    const int64_t nchannels_dst = dst->ne[1];
    const int64_t n_tokens      = dst->ne[2];
    GGML_ASSERT(ncols % 2 == 0);
    GGML_ASSERT(src1->ne[0] == ncols);
    GGML_ASSERT(dst->ne[0] == nrows);
    GGML_ASSERT(nchannels_dst == ids->ne[0]);
    GGML_ASSERT(n_tokens == src1->ne[2]);
    GGML_ASSERT(nchannels_y >= 1);

    const size_t ts0 = ggml_type_size(src0->type);
    const size_t ts1 = ggml_type_size(src1->type);
    const size_t tsd = ggml_type_size(dst->type);
    const int64_t stride_row         = src0->nb[1] / ts0;
    const int64_t stride_channel_x   = src0->nb[2] / ts0;
    const int64_t stride_channel_y   = nchannels_y == 1 ? 0 : src1->nb[1] / ts1;
    const int64_t stride_col_y       = src1->nb[2] / ts1;
    const int64_t stride_channel_dst = dst->nb[1]  / tsd;
    const int64_t stride_col_dst     = dst->nb[2]  / tsd;
    const int64_t ids_stride         = ids->nb[1] / ggml_type_size(ids->type);
    GGML_ASSERT(stride_row % 2 == 0);
    GGML_ASSERT(stride_channel_x % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    if (stride_channel_y != 0) {
        GGML_ASSERT(stride_channel_y % 2 == 0);
    }

    if (nrows == 0 || nchannels_dst == 0 || n_tokens == 0) {
        return;
    }

    cudaStream_t stream = ctx.stream();
    const nv_bfloat16 * x = (const nv_bfloat16 *) src0->data;
    const float       * y = (const float       *) src1->data;
    const int32_t     * i = (const int32_t     *) ids->data;
    float             * d = (float             *) dst->data;

    constexpr int64_t max_grid = 65535;
    GGML_ASSERT(nrows <= max_grid);
    GGML_ASSERT(nchannels_dst <= max_grid);

    int64_t token0 = 0;
    while (token0 < n_tokens) {
        const int ntok = (int) ((n_tokens - token0) < max_grid ? (n_tokens - token0) : max_grid);
        const dim3 block_nums((unsigned) nrows, (unsigned) nchannels_dst, (unsigned) ntok);
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(reex_bf16_fma_mm_id_kernel, launch_params,
            x, y, i, d, (int) (ncols / 2),
            (int) stride_row, (int) stride_col_y, (int) stride_col_dst,
            (int) stride_channel_x, (int) stride_channel_y, (int) stride_channel_dst,
            (int) ids_stride, (int) nchannels_y, (int) token0);
        token0 += ntok;
    }
#endif
}

#endif // GGML_REEX_BF16_FMA
// === REEX END ===
