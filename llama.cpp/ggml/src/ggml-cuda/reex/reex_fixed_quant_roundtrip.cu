#include "reex_fixed_quant_roundtrip.cuh"

#ifdef GGML_REEX_LINEAR_ATTN_FIXED_SIM

#ifndef GGML_REEX_BF16_SCALE
#error "REEX fixed quant roundtrip requires GGML_REEX_BF16_SCALE"
#endif

static __device__ __forceinline__ float reex_fixed_bf16_scale_roundtrip(float value) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        bits = (bits >> 16) | 64u;
    } else {
        bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
    }
    return __uint_as_float(bits << 16);
}

template <int QMAX>
static __global__ void reex_fixed_quant_roundtrip_f32(
        const float * __restrict__ src,
        float       * __restrict__ dst,
        int64_t                    ne0,
        int64_t                    groups_per_row) {
    const int64_t flat_group = (int64_t) blockIdx.x;
    const int64_t row = flat_group / groups_per_row;
    const int64_t group = flat_group - row * groups_per_row;
    const int64_t i0 = group * 64 + threadIdx.x;
    const int64_t index = row * ne0 + i0;

    __shared__ float reduce[64];
    __shared__ float shared_scale;
    reduce[threadIdx.x] = i0 < ne0 ? fabsf(src[index]) : 0.0f;
    __syncthreads();

    for (int stride = 32; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            reduce[threadIdx.x] = fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        shared_scale = reduce[0] == 0.0f
            ? 0.0f
            : reex_fixed_bf16_scale_roundtrip(reduce[0] / (float) QMAX);
    }
    __syncthreads();

    if (i0 < ne0) {
        int quant = shared_scale == 0.0f ? 0 : __float2int_rn(src[index] / shared_scale);
        quant = quant < -QMAX ? -QMAX : (quant > QMAX ? QMAX : quant);
        dst[index] = (float) quant * shared_scale;
    }
}

void ggml_cuda_op_reex_fixed_quant_roundtrip(
        ggml_backend_cuda_context & ctx,
        ggml_tensor               * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0 != nullptr);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst));

    const int quant_bits = ggml_get_op_params_i32(dst, 0);
    GGML_ASSERT(quant_bits == 8 || quant_bits == 16);

    const int64_t rows = ggml_nrows(src0);
    const int64_t groups_per_row = (src0->ne[0] + 63) / 64;
    const int64_t blocks = rows * groups_per_row;
    GGML_ASSERT(blocks <= UINT32_MAX);

    const float * src_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    if (quant_bits == 8) {
        reex_fixed_quant_roundtrip_f32<127><<<(unsigned int) blocks, 64, 0, ctx.stream()>>>(
            src_d, dst_d, src0->ne[0], groups_per_row);
    } else {
        reex_fixed_quant_roundtrip_f32<32767><<<(unsigned int) blocks, 64, 0, ctx.stream()>>>(
            src_d, dst_d, src0->ne[0], groups_per_row);
    }
}

#endif
