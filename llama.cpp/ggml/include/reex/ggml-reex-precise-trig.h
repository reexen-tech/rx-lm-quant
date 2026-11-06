#pragma once

#include "ggml.h"

#ifdef REEX_AUDIO_ADAPTERS

static inline bool ggml_reex_is_precise_trig(const struct ggml_tensor * tensor) {
    if (tensor == NULL || (tensor->op != GGML_OP_SIN && tensor->op != GGML_OP_COS) ||
            tensor->type != GGML_TYPE_F32 ||
            tensor->src[0] == NULL || tensor->src[0]->type != GGML_TYPE_F32 ||
            tensor->op_params[1] != 0x50545247) {
        return false;
    }
    return true;
}

static inline struct ggml_tensor * ggml_reex_sin_precise(
        struct ggml_context * context, struct ggml_tensor * input) {
    GGML_ASSERT(input->type == GGML_TYPE_F32);
    struct ggml_tensor * result = ggml_sin(context, input);
    result->op_params[1] = 0x50545247;
    return result;
}

static inline struct ggml_tensor * ggml_reex_cos_precise(
        struct ggml_context * context, struct ggml_tensor * input) {
    GGML_ASSERT(input->type == GGML_TYPE_F32);
    struct ggml_tensor * result = ggml_cos(context, input);
    result->op_params[1] = 0x50545247;
    return result;
}

#endif
