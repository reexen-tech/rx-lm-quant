#pragma once

#include "ggml.h"

#include <limits.h>
#include <string.h>

#ifdef REEX_AUDIO_ADAPTERS

static inline bool ggml_reex_is_softmax_f32(const struct ggml_tensor * tensor) {
    if (tensor == NULL || tensor->op != GGML_OP_SOFT_MAX || tensor->type != GGML_TYPE_F32 ||
            tensor->src[0] == NULL || tensor->src[0]->type != GGML_TYPE_F32 ||
            tensor->src[1] != NULL || tensor->src[2] != NULL ||
            tensor->op_params[3] != 0x534D4632 ||
            !ggml_is_contiguous(tensor) || !ggml_is_contiguous(tensor->src[0]) ||
            !ggml_are_same_shape(tensor, tensor->src[0]) ||
            tensor->ne[0] <= 0 || tensor->ne[0] > 2048 ||
            ggml_nrows(tensor) <= 0 || ggml_nrows(tensor) > INT_MAX) {
        return false;
    }
    float scale;
    float max_bias;
    memcpy(&scale, tensor->op_params, sizeof(float));
    memcpy(&max_bias, tensor->op_params + 1, sizeof(float));
    return scale == 1.0f && max_bias == 0.0f;
}

static inline struct ggml_tensor * ggml_reex_soft_max_f32(
        struct ggml_context * context, struct ggml_tensor * input) {
    GGML_ASSERT(input->type == GGML_TYPE_F32 && ggml_is_contiguous(input));
    GGML_ASSERT(input->ne[0] > 0 && input->ne[0] <= 2048);
    struct ggml_tensor * result = ggml_soft_max_ext(context, input, NULL, 1.0f, 0.0f);
    result->op_params[3] = 0x534D4632;
    GGML_ASSERT(ggml_reex_is_softmax_f32(result));
    return result;
}

#endif
