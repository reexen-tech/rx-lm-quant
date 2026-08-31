#include "reex_sage_cpy.cuh"

#include "../common.cuh"
#include "../cpy-utils.cuh"

namespace {

static __device__ __forceinline__ void reex_sage_cpy_blck_q8_0(const char * cxi, char * cdsti) {
    const block_q8_0 * src = (const block_q8_0 *) cxi;
    block_q8_0 * dst = (block_q8_0 *) cdsti;
    *dst = *src;
}

__global__ void reex_sage_cpy_q8_0_q8_0_kernel(
        const char * cx, char * cdst, const int64_t ne,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const int64_t nb00, const int64_t nb01, const int64_t nb02, const int64_t nb03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12,
        const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13) {
    const int64_t i = ((int64_t) blockDim.x * blockIdx.x + threadIdx.x) * QK8_0;
    if (i >= ne) {
        return;
    }

    const int64_t i03 = i / (ne00 * ne01 * ne02);
    const int64_t i02 = (i - i03 * ne00 * ne01 * ne02) / (ne00 * ne01);
    const int64_t i01 = (i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00) / ne00;
    const int64_t i00 = i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00 - i01 * ne00;
    const int64_t x_offset = (i00 / QK8_0) * nb00 + i01 * nb01 + i02 * nb02 + i03 * nb03;

    const int64_t i13 = i / (ne10 * ne11 * ne12);
    const int64_t i12 = (i - i13 * ne10 * ne11 * ne12) / (ne10 * ne11);
    const int64_t i11 = (i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11) / ne10;
    const int64_t i10 = i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11 - i11 * ne10;
    const int64_t dst_offset = (i10 / QK8_0) * nb10 + i11 * nb11 + i12 * nb12 + i13 * nb13;

    reex_sage_cpy_blck_q8_0(cx + x_offset, cdst + dst_offset);
}

__global__ void reex_sage_cpy_f16_q8_0_kernel(
        const char * cx, char * cdst, const int64_t ne,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const int64_t nb00, const int64_t nb01, const int64_t nb02, const int64_t nb03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12,
        const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13) {
    const int lane = threadIdx.x & 31;
    const int64_t i = (int64_t) blockIdx.x * QK8_0;
    if (i >= ne) {
        return;
    }

    const int64_t i03 = i / (ne00 * ne01 * ne02);
    const int64_t i02 = (i - i03 * ne00 * ne01 * ne02) / (ne00 * ne01);
    const int64_t i01 = (i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00) / ne00;
    const int64_t i00 = i - i03 * ne00 * ne01 * ne02 - i02 * ne01 * ne00 - i01 * ne00;
    const int64_t x_offset = i00 * nb00 + i01 * nb01 + i02 * nb02 + i03 * nb03;

    const int64_t i13 = i / (ne10 * ne11 * ne12);
    const int64_t i12 = (i - i13 * ne10 * ne11 * ne12) / (ne10 * ne11);
    const int64_t i11 = (i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11) / ne10;
    const int64_t i10 = i - i13 * ne10 * ne11 * ne12 - i12 * ne10 * ne11 - i11 * ne10;
    const int64_t dst_offset = (i10 / QK8_0) * nb10 + i11 * nb11 + i12 * nb12 + i13 * nb13;

    const half * src = (const half *) (cx + x_offset);
    float value = lane < QK8_0 ? __half2float(src[lane]) : 0.0f;
    float amax = fabsf(value);
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
    }
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    if (lane < QK8_0) {
        ((block_q8_0 *) (cdst + dst_offset))->qs[lane] = (int8_t) roundf(value * id);
    }
    if (lane == 0) {
        ((block_q8_0 *) (cdst + dst_offset))->d = d;
    }
}

} // namespace

bool reex_sage_supports_cpy(
        ggml_type src0_type,
        ggml_type src1_type,
        int64_t ne00,
        int64_t ne10) {
    if (ne00 % QK8_0 != 0 || ne10 % QK8_0 != 0) {
        return false;
    }
    return (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_Q8_0) ||
           (src0_type == GGML_TYPE_F16 && src1_type == GGML_TYPE_Q8_0);
}

bool reex_sage_try_cpy_cuda(
        const ggml_tensor * src0,
        ggml_tensor * src1,
        const char * src0_dd,
        char * src1_dd,
        int64_t ne,
        int64_t ne00, int64_t ne01, int64_t ne02,
        int64_t nb00, int64_t nb01, int64_t nb02, int64_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12,
        int64_t nb10, int64_t nb11, int64_t nb12, int64_t nb13,
        cudaStream_t stream) {
    if (src0 == nullptr || src1 == nullptr ||
        !reex_sage_supports_cpy(src0->type, src1->type, ne00, ne10)) {
        return false;
    }
    GGML_ASSERT(ne % QK8_0 == 0);
    const int64_t num_blocks = ne / QK8_0;
    GGML_ASSERT(num_blocks < UINT_MAX);
    if (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_Q8_0) {
        reex_sage_cpy_f16_q8_0_kernel<<<num_blocks, 32, 0, stream>>>(
            src0_dd, src1_dd, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03,
            ne10, ne11, ne12, nb10, nb11, nb12, nb13);
        return true;
    }
    reex_sage_cpy_q8_0_q8_0_kernel<<<num_blocks, 1, 0, stream>>>(
        src0_dd, src1_dd, ne, ne00, ne01, ne02, nb00, nb01, nb02, nb03,
        ne10, ne11, ne12, nb10, nb11, nb12, nb13);
    return true;
}
