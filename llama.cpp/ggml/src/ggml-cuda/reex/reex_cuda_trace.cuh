#pragma once

#include "../common.cuh"
#include "reex_q64_strict_trace.h"

extern "C" void ggml_reex_cuda_reset_q8_stats(void);
extern "C" int  ggml_reex_cuda_get_q8_mul_mat_hits(void);
extern "C" int  ggml_reex_cuda_get_q8_mul_mat_id_hits(void);

#if defined(GGML_USE_REEX_Q64) && defined(GGML_REEX_BF16_SCALE)
void ggml_reex_cuda_trace_q64_activation(
        const ggml_tensor * src0,
        const float * src1_d,
        const void * src1_q8_1,
        int64_t ne10,
        cudaStream_t stream);
#endif

void ggml_reex_cuda_note_q8_mul_mat_hit(const ggml_tensor * src0);
void ggml_reex_cuda_note_q8_mul_mat_id_hit(const ggml_tensor * src0);

static inline void ggml_reex_cuda_note_q8_mul_mat_dispatch(const ggml_tensor * src0) {
    ggml_reex_cuda_note_q8_mul_mat_hit(src0);
}

static inline void ggml_reex_cuda_note_q8_mul_mat_id_dispatch(const ggml_tensor * src0) {
    ggml_reex_cuda_note_q8_mul_mat_id_hit(src0);
}
