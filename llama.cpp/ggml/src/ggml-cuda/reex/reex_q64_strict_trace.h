#pragma once

#include "ggml.h"

#ifdef GGML_USE_REEX_Q64
extern "C" void ggml_reex_cuda_reset_q64_w8a8_stats(void);
extern "C" int  ggml_reex_cuda_get_q64_w8a8_hits(void);
extern "C" int  ggml_reex_cuda_get_q64_w8a8_unique_hits(void);
extern "C" int  ggml_reex_cuda_get_q64_w8a8_fallbacks(void);

void ggml_reex_cuda_note_q64_w8a8_hit(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_reex_cuda_note_q64_w8a8_fallback(const ggml_tensor * src0, const char * reason);
#endif
