#pragma once

#ifdef REEX_AUDIO_ADAPTERS

#include "../common.cuh"
#include "reex/ggml-reex-softmax-f32.h"

void ggml_cuda_op_reex_softmax_f32(ggml_backend_cuda_context & context, ggml_tensor * destination);

#endif
