#include "common.cuh"

// === REEX BEGIN: 浮点行均值接入 CUDA 统一除法接口 ===
#ifdef GGML_USE_REEX
#include "reex/reex_lut.cuh"
#endif
// === REEX END ===

// Row reduction kernel template - compute sum (norm=false) or mean (norm=true)
template <bool norm>
static __global__ void reduce_rows_f32(const float * x_ptr, float * dst_ptr, const int ncols) {
    const float * GGML_CUDA_RESTRICT x   = x_ptr;
    float       * GGML_CUDA_RESTRICT dst = dst_ptr;
    const int row = blockIdx.x;
    const int col = threadIdx.x;

    float     sum        = 0.0f;
    const int num_unroll = 8;
    float     temp[num_unroll];
    float     sum_temp[num_unroll] = { 0.0f };

    ggml_cuda_pdl_sync();
    for (int i = col; i < ncols;) {
        for (int j = 0; j < num_unroll; ++j) {
            if (i < ncols) {
                temp[j] = x[row * ncols + i];
            } else {
                temp[j] = 0;
            }
            i += blockDim.x;
        }
        for (int j = 0; j < num_unroll; ++j) {
            sum_temp[j] += temp[j];
        }
    }
    for (int j = 0; j < num_unroll; ++j) {
        sum += sum_temp[j];
    }

    // sum up partial sums
    __shared__ float shared_vals[32];
    sum = block_reduce<block_reduce_method::SUM>(sum, shared_vals);

    if (col != 0) {
        return;
    }

    if constexpr (norm) {
// === REEX BEGIN: 行均值的求平均步骤走所选除法实现 ===
#ifdef GGML_USE_REEX
        dst[row] = ggml_cuda_div_reex(sum, (float) ncols);
#else
        dst[row] = sum / ncols;
#endif
// === REEX END ===
    } else {
        dst[row] = sum;
    }
}
