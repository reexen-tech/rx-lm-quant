#include "reex_layer_norm_f32.cuh"

#ifdef REEX_AUDIO_ADAPTERS

#ifdef GGML_REEX_LUT
#include "reex_lut.cuh"
#endif

// Adapted from PyTorch layer_norm_kernel.cu at 449b1768410104d3ed79d3bcfe4ba1d65c7f22c0.
// Source SHA256 6bc37b0cbeb94b534668c6c34b91067acf085ec7e4276a2776dec9351466e066.
// Copyright and BSD-3-Clause conditions are retained in adjacent reex_softmax_f32.LICENSE.
namespace {

struct welford_data {
    float mean;
    float sigma2;
    float count;
};

template<bool product_math>
__device__ welford_data online_sum(float value, const welford_data & current) {
    const float delta = value - current.mean;
    const float new_count = current.count + 1.0f;
#ifdef GGML_REEX_LUT
    const float coefficient = product_math ? ggml_cuda_div_reex(1.0f, new_count) : 1.0f / new_count;
#else
    const float coefficient = 1.0f / new_count;
#endif
    const float new_mean = current.mean + delta * coefficient;
    return {new_mean, current.sigma2 + delta * (value - new_mean), new_count};
}

template<bool product_math>
__device__ welford_data combine(welford_data data_b, welford_data data_a) {
    const float delta = data_b.mean - data_a.mean;
    const float count = data_a.count + data_b.count;
    float mean = 0.0f;
    float sigma2 = 0.0f;
    if (count > 0.0f) {
#ifdef GGML_REEX_LUT
        const float coefficient = product_math ? ggml_cuda_div_reex(1.0f, count) : 1.0f / count;
#else
        const float coefficient = 1.0f / count;
#endif
        const float n_a = data_a.count * coefficient;
        const float n_b = data_b.count * coefficient;
        mean = n_a * data_a.mean + n_b * data_b.mean;
        sigma2 = data_a.sigma2 + data_b.sigma2 + delta * delta * data_a.count * n_b;
    }
    return {mean, sigma2, count};
}

template<bool product_math>
__device__ welford_data compute_stats(const float * input, int columns, float * buffer) {
    constexpr int vector_size = 4;
    const int thread = threadIdx.x + threadIdx.y * blockDim.x;
    const int threads = blockDim.x * blockDim.y;
    const int vectors = columns / vector_size;
    welford_data data {0.0f, 0.0f, 0.0f};
    for (int vector = thread; vector < vectors; vector += threads) {
#pragma unroll
        for (int element = 0; element < vector_size; ++element) {
            data = online_sum<product_math>(input[vector * vector_size + element], data);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        const welford_data other {
            __shfl_down_sync(0xffffffff, data.mean, offset),
            __shfl_down_sync(0xffffffff, data.sigma2, offset),
            __shfl_down_sync(0xffffffff, data.count, offset),
        };
        data = combine<product_math>(data, other);
    }
    float * mean_sigma = buffer;
    float * counts = buffer + blockDim.y;
    for (int offset = blockDim.y / 2; offset > 0; offset /= 2) {
        if (threadIdx.x == 0 && threadIdx.y >= offset && threadIdx.y < 2 * offset) {
            const int destination = threadIdx.y - offset;
            mean_sigma[2 * destination] = data.mean;
            mean_sigma[2 * destination + 1] = data.sigma2;
            counts[destination] = data.count;
        }
        __syncthreads();
        if (threadIdx.x == 0 && threadIdx.y < offset) {
            const welford_data other {mean_sigma[2 * threadIdx.y], mean_sigma[2 * threadIdx.y + 1], counts[threadIdx.y]};
            data = combine<product_math>(data, other);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        mean_sigma[0] = data.mean;
#ifdef GGML_REEX_LUT
        mean_sigma[1] = product_math ? ggml_cuda_div_reex(data.sigma2, static_cast<float>(columns)) :
            data.sigma2 / static_cast<float>(columns);
#else
        mean_sigma[1] = data.sigma2 / static_cast<float>(columns);
#endif
    }
    __syncthreads();
    return {mean_sigma[0], mean_sigma[1], 0.0f};
}

template<bool product_math>
__global__ void layer_norm_f32(int columns, float epsilon, const float * input,
        const float * gamma, const float * beta, float * output) {
#ifndef GGML_REEX_LUT
    static_assert(!product_math, "audio LUT LayerNorm requires GGML_REEX_LUT");
#endif
    extern __shared__ float shared[];
    const int64_t row_offset = static_cast<int64_t>(blockIdx.x) * columns;
    const float * row = input + row_offset;
    const welford_data data = compute_stats<product_math>(row, columns, shared);
#ifdef GGML_REEX_LUT
    const float inverse_std = product_math ? ggml_cuda_rsqrt_lut_mixed_fp16_reex(data.sigma2 + epsilon) :
        rsqrtf(data.sigma2 + epsilon);
#else
    const float inverse_std = rsqrtf(data.sigma2 + epsilon);
#endif
    const int thread = threadIdx.x + threadIdx.y * blockDim.x;
    const int threads = blockDim.x * blockDim.y;
    for (int vector = thread; vector < columns / 4; vector += threads) {
#pragma unroll
        for (int element = 0; element < 4; ++element) {
            const int column = vector * 4 + element;
            output[row_offset + column] = gamma[column] * (inverse_std * (row[column] - data.mean)) + beta[column];
        }
    }
}

template<bool product_math>
void launch(ggml_backend_cuda_context & context, ggml_tensor * destination) {
    const ggml_tensor * norm = destination->src[0]->src[0];
    float epsilon;
    memcpy(&epsilon, norm->op_params, sizeof(float));
    const int rows = static_cast<int>(ggml_nrows(destination));
    const int columns = static_cast<int>(destination->ne[0]);
    layer_norm_f32<product_math><<<rows, dim3(32, 4), 6 * sizeof(float), context.stream()>>>(columns, epsilon,
        static_cast<const float *>(destination->src[2]->data),
        static_cast<const float *>(destination->src[3]->data),
        static_cast<const float *>(destination->src[1]->data), static_cast<float *>(destination->data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void ggml_cuda_op_reex_layer_norm_f32(ggml_backend_cuda_context & context, ggml_tensor * destination) {
    GGML_ASSERT(ggml_reex_is_layer_norm_f32(destination));
    if (ggml_reex_is_layer_norm_f32_lut(destination)) {
#ifdef GGML_REEX_LUT
        launch<true>(context, destination);
#else
        GGML_ABORT("audio LUT LayerNorm requires GGML_REEX_LUT");
#endif
    } else {
        launch<false>(context, destination);
    }
}

#endif
