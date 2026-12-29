// === REEX_Q16_0 BEGIN ===
// CUDA support for GGML_TYPE_Q16_0 (16-bit symmetric, block=32, fp16 delta).
//
// The MUL_MAT / MUL_MAT_ID path here is the A16W16 fixed-point datapath: the
// F32 activation is quantized to Q16_0 with the exact same rule as the weight
// (quantize_row_q16_0_ref) and the dot product accumulates an integer Psum
// before it is scaled by dx*dy.  There is no FP16 rounding anywhere in the
// GEMM, so the only error against the F16 reference is the Q16_0 grid itself.
#pragma once

#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-reduce.cuh"

void ggml_cuda_mul_mat_q16_0(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);
// === REEX_Q16_0 END ===
