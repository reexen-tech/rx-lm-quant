#pragma once

#ifdef REEX_AUDIO_ADAPTERS

#include "ggml-cuda/common-context.cuh"
#include "reex/ggml-reex-layer-norm-f32.h"

void ggml_cuda_op_reex_layer_norm_f32(ggml_backend_cuda_context & context, ggml_tensor * destination);

#endif
