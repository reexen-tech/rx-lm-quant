// === REEX BEGIN: GDN BF16×BF16 SIMT GEMM (same inner HFMA2 as reex_bf16_fma_mm) ===
#include "reex_gdn_bf16_mm.cuh"

#ifdef GGML_REEX_GDN_STEP_BF16

#include "../convert.cuh"
#include "../common-arch.cuh"
#include "../common-context.cuh"
#include "../common-math.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// One warp per (output row, token tile, batch). Inner FMA matches
// reex_bf16_fma_mm / decode mmvf: packed nv_bfloat162 acc via ggml_cuda_mad
// -> HFMA2.BF16_V2, then two lanes promoted to float and warp-reduced.
// src0 and src1 are already BF16 (no F32 pack). dst stays F32.
template <int tile>
static __global__ void reex_gdn_bf16_mm_kernel(
        const nv_bfloat16 * x,
        const nv_bfloat16 * y,
        float             * dst,
        const int ncols2,
        const int stride_row,
        const int stride_col_y2,
        const int stride_col_dst,
        const int s02, const int s03,
        const int s12, const int s13,
        const int sd2, const int sd3,
        const int ne12,
        const int r2, const int r3,
        const int batch0,
        const int col0,
        const int ncols_this) {
#ifdef AMPERE_MMA_AVAILABLE
    const int row     = blockIdx.x;
    const int tile_id = blockIdx.y;
    const int batch   = batch0 + (int) blockIdx.z;
    const int tid     = threadIdx.x;
    const int j_base  = col0 + tile_id * tile;

    const int i12 = batch % ne12;
    const int i13 = batch / ne12;
    const int i02 = i12 / r2;
    const int i03 = i13 / r3;

    x   += (int64_t) i02 * s02 + (int64_t) i03 * s03;
    y   += (int64_t) i12 * s12 + (int64_t) i13 * s13;
    dst += (int64_t) i12 * sd2 + (int64_t) i13 * sd3;

    const nv_bfloat162 * x2 = (const nv_bfloat162 *) (x + (int64_t) row * stride_row);
    const nv_bfloat162 * y2 = (const nv_bfloat162 *) y;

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
                const nv_bfloat162 tmpy = y2[(int64_t) (j_base + j) * stride_col_y2 + col2];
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
    GGML_UNUSED_VARS(x, y, dst, ncols2, stride_row, stride_col_y2, stride_col_dst,
        s02, s03, s12, s13, sd2, sd3, ne12, r2, r3, batch0, col0, ncols_this);
#endif // AMPERE_MMA_AVAILABLE
}

template <int tile>
static void launch_reex_gdn_bf16_mm(
        const nv_bfloat16 * x, const nv_bfloat16 * y, float * dst,
        const int64_t nrows, const int64_t ncols2,
        const int64_t stride_row, const int64_t stride_col_y2, const int64_t stride_col_dst,
        const int s02, const int s03, const int s12, const int s13,
        const int sd2, const int sd3, const int ne12, const int r2, const int r3,
        const int batch0, const int nbatch_this,
        const int col0, const int ncols_this, const int ntiles, cudaStream_t stream) {
    if (ntiles <= 0 || ncols_this <= 0 || nbatch_this <= 0 || nrows <= 0) {
        return;
    }
    const dim3 block_nums((unsigned) nrows, (unsigned) ntiles, (unsigned) nbatch_this);
    const dim3 block_dims(WARP_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    ggml_cuda_kernel_launch(reex_gdn_bf16_mm_kernel<tile>, launch_params,
        x, y, dst, (int) ncols2, (int) stride_row, (int) stride_col_y2, (int) stride_col_dst,
        s02, s03, s12, s13, sd2, sd3, ne12, r2, r3, batch0, col0, ncols_this);
}

#endif // !HIP && !MUSA

bool ggml_cuda_should_use_reex_gdn_bf16_mm(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(src0, src1, dst, cc);
    return false;
#else
    if (src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_BF16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !bf16_mma_hardware_available(cc)) {
        return false;
    }
    if (!fast_fp16_available(cc) || ggml_prec_get_acc(dst) != GGML_PREC_UNDEFINED) {
        return false;
    }
    if (!ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    if (ne00 % 2 != 0 || ne01 < 1 || ne11 < 1 || ne01 > 65535) {
        return false;
    }
    if (src1->ne[0] != ne00 || dst->ne[0] != ne01 || dst->ne[1] != ne11) {
        return false;
    }
    if (dst->ne[2] != src1->ne[2] || dst->ne[3] != src1->ne[3]) {
        return false;
    }
    if (src0->ne[2] < 1 || src0->ne[3] < 1) {
        return false;
    }
    if (src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) {
        return false;
    }

    const size_t ts0 = ggml_type_size(src0->type);
    const size_t ts1 = ggml_type_size(src1->type);
    const size_t tsd = ggml_type_size(dst->type);
    if (src0->nb[0] != ts0 || src1->nb[0] != ts1 || dst->nb[0] != tsd) {
        return false;
    }
    // Both packed loads must stay aligned at the view origin and in every batch.
    return ggml_cuda_is_aligned(src0, sizeof(nv_bfloat162)) &&
           ggml_cuda_is_aligned(src1, sizeof(nv_bfloat162));
#endif
}

void ggml_cuda_op_reex_gdn_bf16_mm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    GGML_ABORT("reex GDN BF16 GEMM is NVIDIA-only");
#else
    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t ncols     = src0->ne[0];
    const int64_t nrows     = src0->ne[1];
    const int64_t ncols_dst = src1->ne[1];
    const int64_t ne02      = src0->ne[2];
    const int64_t ne03      = src0->ne[3];
    const int64_t ne12      = src1->ne[2];
    const int64_t ne13      = src1->ne[3];
    GGML_ASSERT(ncols % 2 == 0);
    GGML_ASSERT(src1->ne[0] == ncols);
    GGML_ASSERT(dst->ne[0] == nrows);
    GGML_ASSERT(dst->ne[1] == ncols_dst);
    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    const size_t ts0 = ggml_type_size(src0->type);
    const size_t ts1 = ggml_type_size(src1->type);
    const size_t tsd = ggml_type_size(dst->type);
    const int64_t stride_row     = src0->nb[1] / ts0;
    const int64_t stride_col_y   = src1->nb[1] / ts1;
    const int64_t stride_col_dst = dst->nb[1]  / tsd;
    const int s02 = (int) (src0->nb[2] / ts0);
    const int s03 = (int) (src0->nb[3] / ts0);
    const int s12 = (int) (src1->nb[2] / ts1);
    const int s13 = (int) (src1->nb[3] / ts1);
    const int sd2 = (int) (dst->nb[2]  / tsd);
    const int sd3 = (int) (dst->nb[3]  / tsd);
    const int r2  = (int) (ne12 / ne02);
    const int r3  = (int) (ne13 / ne03);
    GGML_ASSERT(stride_row % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    GGML_ASSERT(r2 >= 1 && r3 >= 1);

    constexpr int tile = 8;
    constexpr int64_t max_grid = 65535;
    const int64_t n_full = ncols_dst / tile;
    const int rem        = (int) (ncols_dst % tile);
    const int64_t nbatch = ne12 * ne13;
    cudaStream_t stream = ctx.stream();
    const nv_bfloat16 * x = (const nv_bfloat16 *) src0->data;
    const nv_bfloat16 * y = (const nv_bfloat16 *) src1->data;
    float             * d = (float             *) dst->data;

    int64_t batch0 = 0;
    while (batch0 < nbatch) {
        const int nbatch_this = (int) ((nbatch - batch0) < max_grid ? (nbatch - batch0) : max_grid);
        int64_t tile0 = 0;
        while (tile0 < n_full) {
            const int ntiles = (int) ((n_full - tile0) < max_grid ? (n_full - tile0) : max_grid);
            launch_reex_gdn_bf16_mm<tile>(
                x, y, d, nrows, ncols / 2, stride_row, stride_col_y / 2, stride_col_dst,
                s02, s03, s12, s13, sd2, sd3, (int) ne12, r2, r3,
                (int) batch0, nbatch_this,
                (int) (tile0 * tile), tile, ntiles, stream);
            tile0 += ntiles;
        }
        launch_reex_gdn_bf16_mm<tile>(
            x, y, d, nrows, ncols / 2, stride_row, stride_col_y / 2, stride_col_dst,
            s02, s03, s12, s13, sd2, sd3, (int) ne12, r2, r3,
            (int) batch0, nbatch_this,
            (int) (n_full * tile), rem, rem > 0 ? 1 : 0, stream);
        batch0 += nbatch_this;
    }
#endif
}

#endif // GGML_REEX_GDN_STEP_BF16
// === REEX END ===
