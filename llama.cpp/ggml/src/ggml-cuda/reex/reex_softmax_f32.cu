#include "reex_softmax_f32.cuh"

#ifdef REEX_AUDIO_ADAPTERS

#include <math_constants.h>
#ifdef GGML_REEX_LUT
#include "reex_lut.cuh"
#endif

// Adapted from PyTorch PersistentSoftmax.cuh under the adjacent BSD-3-Clause license.
// Source: torch 2.10.0+cu130; SHA256 423b92cb1bce545a263eae1b84df2ced6ed4da5d0258a833e5b3a84382ef5ad8.
// Keep the per-lane accumulation and XOR reduction order of its unmasked F32 forward path.
extern "C" __device__ float __nv_expf(float input);

namespace {

template<int log2_elements, bool product_math>
__global__ void reex_softmax_f32_warp(float * destination, const float * source,
                                    int64_t rows, int columns) {
#ifndef GGML_REEX_LUT
    static_assert(!product_math, "audio LUT softmax requires GGML_REEX_LUT");
#endif
    constexpr int power_of_two = 1 << log2_elements;
    constexpr int warp_width = power_of_two < 32 ? power_of_two : 32;
    constexpr int iterations = power_of_two / warp_width;
    constexpr int warp_batch = power_of_two <= 128 ? 2 : 1;
    const int64_t first_row = (static_cast<int64_t>(blockDim.y) * blockIdx.x + threadIdx.y) * warp_batch;
    const int64_t remaining = rows - first_row;
    const int local_rows = remaining < warp_batch ? static_cast<int>(remaining) : warp_batch;
    const int lane = threadIdx.x;

    float elements[warp_batch][iterations];
#pragma unroll
    for (int batch = 0; batch < warp_batch; ++batch) {
        const int limit = batch < local_rows ? columns : 0;
#pragma unroll
        for (int iteration = 0; iteration < iterations; ++iteration) {
            const int column = lane + iteration * warp_width;
            elements[batch][iteration] = column < limit ?
                source[(first_row + batch) * columns + column] : -CUDART_INF_F;
        }
    }

    float maximum[warp_batch];
#pragma unroll
    for (int batch = 0; batch < warp_batch; ++batch) {
        maximum[batch] = elements[batch][0];
#pragma unroll
        for (int iteration = 0; iteration < iterations; ++iteration) {
            maximum[batch] = maximum[batch] > elements[batch][iteration] ?
                maximum[batch] : elements[batch][iteration];
        }
    }
#pragma unroll
    for (int offset = warp_width / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int batch = 0; batch < warp_batch; ++batch) {
            const float other = __shfl_xor_sync(0xffffffff, maximum[batch], offset, warp_width);
            maximum[batch] = maximum[batch] < other ? other : maximum[batch];
        }
    }

    float sum[warp_batch] = { 0.0f };
#pragma unroll
    for (int batch = 0; batch < warp_batch; ++batch) {
#pragma unroll
        for (int iteration = 0; iteration < iterations; ++iteration) {
#ifdef GGML_REEX_LUT
            if constexpr (product_math) {
                elements[batch][iteration] = ggml_cuda_exp_lut_mixed_fp16_reex(
                    __fsub_rn(elements[batch][iteration], maximum[batch]));
            } else
#endif
            {
                elements[batch][iteration] = __nv_expf(__fsub_rn(elements[batch][iteration], maximum[batch]));
            }
            sum[batch] = __fadd_rn(sum[batch], elements[batch][iteration]);
        }
    }
#pragma unroll
    for (int offset = warp_width / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int batch = 0; batch < warp_batch; ++batch) {
            sum[batch] = __fadd_rn(sum[batch], __shfl_xor_sync(0xffffffff, sum[batch], offset, warp_width));
        }
    }

#pragma unroll
    for (int batch = 0; batch < warp_batch; ++batch) {
        if (batch >= local_rows) {
            break;
        }
#pragma unroll
        for (int iteration = 0; iteration < iterations; ++iteration) {
            const int column = lane + iteration * warp_width;
            if (column >= columns) {
                break;
            }
#ifdef GGML_REEX_LUT
            if constexpr (product_math) {
                destination[(first_row + batch) * columns + column] = sum[batch] == 0.0f ?
                    CUDART_NAN_F : ggml_cuda_div_reex(elements[batch][iteration], sum[batch]);
            } else
#endif
            {
                destination[(first_row + batch) * columns + column] = sum[batch] == 0.0f ?
                    CUDART_NAN_F : __fdiv_rn(elements[batch][iteration], sum[batch]);
            }
        }
    }
}

template<int log2_elements, bool product_math>
void launch(ggml_backend_cuda_context & context, ggml_tensor * destination) {
    constexpr int power_of_two = 1 << log2_elements;
    constexpr int warp_width = power_of_two < 32 ? power_of_two : 32;
    constexpr int warp_batch = power_of_two <= 128 ? 2 : 1;
    constexpr int warps_per_block = 128 / warp_width;
    constexpr int rows_per_block = warps_per_block * warp_batch;
    const int64_t rows = ggml_nrows(destination);
    const int blocks = static_cast<int>((rows + rows_per_block - 1) / rows_per_block);
    reex_softmax_f32_warp<log2_elements, product_math><<<blocks, dim3(warp_width, warps_per_block), 0, context.stream()>>>(
        static_cast<float *>(destination->data), static_cast<const float *>(destination->src[0]->data),
        rows, static_cast<int>(destination->ne[0]));
    CUDA_CHECK(cudaGetLastError());
}

template<bool product_math>
void dispatch(ggml_backend_cuda_context & context, ggml_tensor * destination) {
    int log2_elements = 0;
    while ((1 << log2_elements) < destination->ne[0]) {
        ++log2_elements;
    }
    switch (log2_elements) {
        case 0:  launch<0, product_math>(context, destination);  break;
        case 1:  launch<1, product_math>(context, destination);  break;
        case 2:  launch<2, product_math>(context, destination);  break;
        case 3:  launch<3, product_math>(context, destination);  break;
        case 4:  launch<4, product_math>(context, destination);  break;
        case 5:  launch<5, product_math>(context, destination);  break;
        case 6:  launch<6, product_math>(context, destination);  break;
        case 7:  launch<7, product_math>(context, destination);  break;
        case 8:  launch<8, product_math>(context, destination);  break;
        case 9:  launch<9, product_math>(context, destination);  break;
        case 10: launch<10, product_math>(context, destination); break;
        case 11: launch<11, product_math>(context, destination); break;
        default: GGML_ABORT("unsupported precise F32 softmax width");
    }
}

} // namespace

void ggml_cuda_op_reex_softmax_f32(ggml_backend_cuda_context & context, ggml_tensor * destination) {
    GGML_ASSERT(ggml_reex_is_softmax_f32(destination));
    if (ggml_reex_is_softmax_f32_lut(destination)) {
#ifdef GGML_REEX_LUT
        dispatch<true>(context, destination);
#else
        GGML_ABORT("audio LUT softmax requires GGML_REEX_LUT");
#endif
    } else {
        dispatch<false>(context, destination);
    }
}

#endif
