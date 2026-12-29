// === REEX_Q16_0 BEGIN ===
#include "reex_q16_0.cuh"
#include "../mmid.cuh"

// One warp handles one weight row; WARPS_Q16_0 rows per thread block.
#define WARPS_Q16_0 4

// Quantize F32 activations to Q16_0.  One warp per (column, 32-value block),
// which makes lane == index inside the block.  `ids`, when given, permutes the
// source columns so that the destination buffer is already sorted by expert.
static __global__ void quantize_q16_0_kernel(
        const float * __restrict__ x, const int32_t * __restrict__ ids, block_q16_0 * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int nblocks, const int ncols, const int ne1, const int ne2) {

    const int gwarp = blockIdx.x*blockDim.y + threadIdx.y;
    const int col   = gwarp / nblocks;

    if (col >= ncols) {
        return;
    }

    const int kb   = gwarp - col*nblocks;
    const int lane = threadIdx.x;

    int64_t i01;
    int64_t i02 = 0;
    int64_t i03 = 0;
    if (ids) {
        i01 = ids[col];
    } else {
        i01 =  col % ne1;
        i02 = (col / ne1) % ne2;
        i03 =  col / (ne1*ne2);
    }

    const int64_t i00 = (int64_t) kb*QK16_0 + lane;
    const float   v   = i00 < ne00 ? x[i03*s03 + i02*s02 + i01*s01 + i00] : 0.0f;

    const float amax = warp_reduce_max<QK16_0>(fabsf(v));

    const float d  = amax / 32767.0f;
    const float id = d != 0.0f ? 1.0f/d : 0.0f;

    const int q = min(32767, max(-32767, (int) rintf(v*id)));

    block_q16_0 * yb = vy + (int64_t) col*nblocks + kb;

    yb->qs[lane] = (int16_t) q;
    if (lane == 0) {
        yb->d = __float2half(d*Q16_0_DSCALE);
    }
}

static void quantize_q16_0_cuda(
        const float * x, const int32_t * ids, block_q16_0 * vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int nblocks, const int64_t ncols, const int ne1, const int ne2, cudaStream_t stream) {

    const int64_t nwarps = ncols*nblocks;
    const dim3 block_dims(WARP_SIZE, WARPS_Q16_0, 1);
    const dim3 block_nums((nwarps + WARPS_Q16_0 - 1) / WARPS_Q16_0, 1, 1);

    quantize_q16_0_kernel<<<block_nums, block_dims, 0, stream>>>(
        x, ids, vy, ne00, s01, s02, s03, nblocks, ncols, ne1, ne2);
}

// dst[col_dst][row] = sum_k x[row][k] * y[col][k], with an integer Psum per
// 32-value block.  `ncols_tile` destination columns share one load of the
// weight block, which is what keeps the weight traffic down for large batches.
template <int ncols_tile, bool has_ids>
static __global__ void mul_mat_q16_0_kernel(
        const block_q16_0 * __restrict__ vx, const block_q16_0 * __restrict__ vy,
        const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tiles,
        float * __restrict__ dst,
        const int nblocks, const int nrows_x,
        const int stride_row_x, const int stride_channel_x, const int stride_col_dst,
        const int ncols_dst) {

    const int lane = threadIdx.x;
    const int row  = (has_ids ? blockIdx.y : blockIdx.x)*blockDim.y + threadIdx.y;

    int col_lo;
    int col_hi;
    const block_q16_0 * x = vx;

    if constexpr (has_ids) {
        const auto tile = tiles[blockIdx.x];
        if (tile.expert < 0 || tile.col_low >= tile.col_high) {
            return;
        }
        const int expert = tile.expert;
        col_lo = tile.col_low;
        col_hi = tile.col_high;
        x += (int64_t) expert*stride_channel_x;
    } else {
        col_lo = 0;
        col_hi = ncols_dst;
    }

    if (row >= nrows_x || col_lo >= col_hi) {
        return;
    }

    x += (int64_t) row*stride_row_x;

    for (int c0 = col_lo; c0 < col_hi; c0 += ncols_tile) {
        const int nc = min(ncols_tile, col_hi - c0);

        float acc[ncols_tile];
#pragma unroll
        for (int c = 0; c < ncols_tile; ++c) {
            acc[c] = 0.0f;
        }

        for (int kb = lane; kb < nblocks; kb += WARP_SIZE) {
            const block_q16_0 * xb = x + kb;

            int xq[QK16_0];
#pragma unroll
            for (int j = 0; j < QK16_0; ++j) {
                xq[j] = xb->qs[j];
            }
            const float dx = (float) xb->d / Q16_0_DSCALE;

            // Unrolled with a predicate rather than a runtime bound so that acc[]
            // and xq[] stay in registers instead of spilling to local memory.
#pragma unroll
            for (int c = 0; c < ncols_tile; ++c) {
                if (c < nc) {
                    const block_q16_0 * yb = vy + (int64_t)(c0 + c)*nblocks + kb;

                    // 32 products of int16 operands need more than 31 bits.
                    int64_t psum = 0;
#pragma unroll
                    for (int j = 0; j < QK16_0; ++j) {
                        psum += xq[j] * (int) yb->qs[j];
                    }

                    acc[c] += (float) psum * (dx * ((float) yb->d / Q16_0_DSCALE));
                }
            }
        }

#pragma unroll
        for (int c = 0; c < ncols_tile; ++c) {
            if (c < nc) {
                const float sum = warp_reduce_sum<WARP_SIZE>(acc[c]);

                if (lane == 0) {
                    const int col_dst = has_ids ? ids_dst[c0 + c] : (c0 + c);
                    dst[(int64_t) col_dst*stride_col_dst + row] = sum;
                }
            }
        }
    }
}

template <int ncols_tile>
static void launch_mul_mat_q16_0(
        const block_q16_0 * vx, const block_q16_0 * vy,
        const int32_t * ids_dst, const ggml_cuda_mm_id_tile_spec * tiles, float * dst,
        const int nblocks, const int nrows_x, const int stride_row_x, const int stride_channel_x,
        const int stride_col_dst, const int ncols_dst, const int nchannels, cudaStream_t stream) {

    const dim3 block_dims(WARP_SIZE, WARPS_Q16_0, 1);
    const int row_blocks = (nrows_x + WARPS_Q16_0 - 1) / WARPS_Q16_0;
    const dim3 block_nums = tiles ? dim3(nchannels, row_blocks, 1) : dim3(row_blocks, 1, 1);

    if (tiles) {
        mul_mat_q16_0_kernel<ncols_tile, true><<<block_nums, block_dims, 0, stream>>>(
            vx, vy, ids_dst, tiles, dst,
            nblocks, nrows_x, stride_row_x, stride_channel_x, stride_col_dst, ncols_dst);
    } else {
        mul_mat_q16_0_kernel<ncols_tile, false><<<block_nums, block_dims, 0, stream>>>(
            vx, vy, ids_dst, tiles, dst,
            nblocks, nrows_x, stride_row_x, stride_channel_x, stride_col_dst, ncols_dst);
    }
}

static void launch_mul_mat_q16_0_switch_tile(
        const block_q16_0 * vx, const block_q16_0 * vy,
        const int32_t * ids_dst, const ggml_cuda_mm_id_tile_spec * tiles, float * dst,
        const int nblocks, const int nrows_x, const int stride_row_x, const int stride_channel_x,
        const int stride_col_dst, const int ncols_dst, const int nchannels,
        const int64_t ncols_hint, cudaStream_t stream) {

#define LAUNCH_Q16_0(tile) launch_mul_mat_q16_0<tile>(vx, vy, ids_dst, tiles, dst, \
        nblocks, nrows_x, stride_row_x, stride_channel_x, stride_col_dst, ncols_dst, nchannels, stream)

    if (ncols_hint <= 1) {
        LAUNCH_Q16_0(1);
    } else if (ncols_hint <= 2) {
        LAUNCH_Q16_0(2);
    } else if (ncols_hint <= 4) {
        LAUNCH_Q16_0(4);
    } else if (ncols_hint <= 8) {
        LAUNCH_Q16_0(8);
    } else if (ncols_hint <= 16) {
        LAUNCH_Q16_0(16);
    } else if (ncols_hint <= 32) {
        LAUNCH_Q16_0(32);
    } else {
        LAUNCH_Q16_0(64);
    }

#undef LAUNCH_Q16_0
}

void ggml_cuda_mul_mat_q16_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {

    GGML_ASSERT(src0->type == GGML_TYPE_Q16_0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type == GGML_TYPE_I32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ne00 % QK16_0 == 0);
    GGML_ASSERT(ne10 == ne00);

    const int nblocks = ne00 / QK16_0;

    const size_t ts_src0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts_src0);
    GGML_ASSERT(nb01 % ts_src0 == 0);
    GGML_ASSERT(nb02 % ts_src0 == 0);

    const int stride_row_x     = nb01 / ts_src0;
    const int stride_channel_x = nb02 / ts_src0;

    GGML_ASSERT(nb10 == sizeof(float));
    const int64_t s11 = nb11 / sizeof(float);
    const int64_t s12 = nb12 / sizeof(float);
    const int64_t s13 = nb13 / sizeof(float);

    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb1 == (size_t) ne0*sizeof(float));
    GGML_ASSERT(nb2 == (size_t) ne1*nb1);

    const block_q16_0 * vx = (const block_q16_0 *) src0->data;
    float             * vd = (float *) dst->data;

    if (ids) {
        GGML_ASSERT(ne03 == 1 && ne13 == 1);
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));

        const int64_t n_expert_used = ids->ne[0];
        GGML_ASSERT(ne1 == n_expert_used);

        const int64_t n_slots = ne12*n_expert_used;

        ggml_cuda_pool_alloc<int32_t> ids_src1     (ctx.pool(), n_slots);
        ggml_cuda_pool_alloc<int32_t> ids_dst      (ctx.pool(), n_slots);
        constexpr int tile_width = 32;
        const int64_t n_tiles = ggml_cuda_mm_ids_n_tiles(ne02, n_slots, tile_width);
        ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool(), n_tiles);

        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(),
            tiles.get(), ne02, ne12, n_expert_used, ne11, tile_width, si1, sis1, /*write_inverse =*/ false,
            vd, ne0, nb1/sizeof(float), nb2/sizeof(float), dst->type, stream);
        CUDA_CHECK(cudaGetLastError());

        ggml_cuda_pool_alloc<block_q16_0> src1_q(ctx.pool(), n_slots*nblocks);

        quantize_q16_0_cuda((const float *) src1->data, ids_src1.get(), src1_q.get(),
            ne10, s11, s12, s13, nblocks, n_slots, ne11, 1, stream);
        CUDA_CHECK(cudaGetLastError());

        // Weights are read once per expert per column tile, so size the tile
        // after the average number of tokens routed to one expert.
        const int64_t ncols_hint = (n_slots + ne02 - 1) / ne02;

        launch_mul_mat_q16_0_switch_tile(vx, src1_q.get(), ids_dst.get(), tiles.get(), vd,
            nblocks, ne01, stride_row_x, stride_channel_x, ne0, 0, n_tiles, ncols_hint, stream);
    } else {
        GGML_ASSERT(ne02 == 1 && ne03 == 1);
        GGML_ASSERT(nb3 == (size_t) ne2*nb2);

        const int64_t ncols_dst = ne1*ne2*ne3;

        ggml_cuda_pool_alloc<block_q16_0> src1_q(ctx.pool(), ncols_dst*nblocks);

        quantize_q16_0_cuda((const float *) src1->data, nullptr, src1_q.get(),
            ne10, s11, s12, s13, nblocks, ncols_dst, ne11, ne12, stream);
        CUDA_CHECK(cudaGetLastError());

        launch_mul_mat_q16_0_switch_tile(vx, src1_q.get(), nullptr, nullptr, vd,
            nblocks, ne01, stride_row_x, stride_channel_x, ne0, ncols_dst, 1, ncols_dst, stream);
    }

    CUDA_CHECK(cudaGetLastError());
}
// === REEX_Q16_0 END ===
