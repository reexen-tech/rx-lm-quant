#pragma once

#include "ggml.h"

#include <float.h>
#include <limits.h>
#include <string.h>

#ifdef REEX_AUDIO_ADAPTERS

static inline bool ggml_reex_has_layer_norm_f32_marker(const struct ggml_tensor * tensor) {
    return tensor != NULL && tensor->op == GGML_OP_ADD && tensor->op_params[3] == 0x4C4E4632;
}

static inline void ggml_reex_validate_layer_norm_f32_policy(const struct ggml_tensor * tensor) {
    if (ggml_reex_has_layer_norm_f32_marker(tensor) &&
            tensor->op_params[4] != 0 && tensor->op_params[4] != 0x4c555431) {
        GGML_ABORT("unknown audio F32 LayerNorm policy: %d", (int) tensor->op_params[4]);
    }
}

static inline bool ggml_reex_is_layer_norm_f32(const struct ggml_tensor * tensor) {
    if (tensor == NULL || tensor->op != GGML_OP_ADD || tensor->type != GGML_TYPE_F32 ||
            tensor->op_params[3] != 0x4C4E4632 || tensor->src[0] == NULL || tensor->src[1] == NULL) {
        return false;
    }
    if (tensor->op_params[4] != 0 && tensor->op_params[4] != 0x4c555431) {
        return false;
    }
    const struct ggml_tensor * multiply = tensor->src[0];
    if (multiply->op != GGML_OP_MUL || multiply->type != GGML_TYPE_F32 ||
            multiply->src[0] == NULL || multiply->src[1] == NULL) {
        return false;
    }
    const struct ggml_tensor * norm = multiply->src[0];
    if (norm->op != GGML_OP_NORM || norm->type != GGML_TYPE_F32 || norm->src[0] == NULL) {
        return false;
    }
    const struct ggml_tensor * input = norm->src[0];
    const struct ggml_tensor * gamma = multiply->src[1];
    const struct ggml_tensor * beta = tensor->src[1];
    if (tensor->src[2] != input || tensor->src[3] != gamma ||
            input->type != GGML_TYPE_F32 || gamma->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(input) || !ggml_is_contiguous(norm) || !ggml_is_contiguous(multiply) ||
            !ggml_is_contiguous(tensor) || !ggml_is_contiguous(gamma) || !ggml_is_contiguous(beta) ||
            !ggml_are_same_shape(input, norm) || !ggml_are_same_shape(norm, multiply) ||
            !ggml_are_same_shape(multiply, tensor) || input->ne[0] <= 0 || input->ne[0] > 65536 ||
            input->ne[0] % 4 != 0 || ggml_nrows(input) <= 0 || ggml_nrows(input) > INT_MAX ||
            gamma->ne[0] != input->ne[0] || beta->ne[0] != input->ne[0]) {
        return false;
    }
    for (int dimension = 1; dimension < GGML_MAX_DIMS; ++dimension) {
        if (gamma->ne[dimension] != 1 || beta->ne[dimension] != 1) {
            return false;
        }
    }
    float epsilon;
    memcpy(&epsilon, norm->op_params, sizeof(float));
    return epsilon > 0.0f && epsilon <= FLT_MAX;
}

static inline bool ggml_reex_is_layer_norm_f32_lut(const struct ggml_tensor * tensor) {
    return ggml_reex_is_layer_norm_f32(tensor) && tensor->op_params[4] == 0x4c555431;
}

// Inference-only: the extra edges keep original input/gamma buffers live until ADD recomputes the affine norm.
static inline struct ggml_tensor * ggml_reex_mark_layer_norm_f32(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor != NULL && tensor->op == GGML_OP_ADD && tensor->src[0] != NULL);
    struct ggml_tensor * multiply = tensor->src[0];
    GGML_ASSERT(multiply->op == GGML_OP_MUL && multiply->src[0] != NULL);
    struct ggml_tensor * norm = multiply->src[0];
    GGML_ASSERT(norm->op == GGML_OP_NORM && norm->src[0] != NULL);
    tensor->src[2] = norm->src[0];
    tensor->src[3] = multiply->src[1];
    tensor->op_params[3] = 0x4C4E4632;
    tensor->op_params[4] = 0;
    GGML_ASSERT(ggml_reex_is_layer_norm_f32(tensor));
    return tensor;
}

static inline struct ggml_tensor * ggml_reex_mark_layer_norm_f32_lut(struct ggml_tensor * tensor) {
    ggml_reex_mark_layer_norm_f32(tensor);
    tensor->op_params[4] = 0x4c555431;
    GGML_ASSERT(ggml_reex_is_layer_norm_f32_lut(tensor));
    return tensor;
}

static inline struct ggml_tensor * ggml_reex_layer_norm_f32(struct ggml_context * context,
        struct ggml_tensor * input, struct ggml_tensor * gamma, struct ggml_tensor * beta, float epsilon) {
    struct ggml_tensor * norm = ggml_norm(context, input, epsilon);
    struct ggml_tensor * multiply = ggml_mul(context, norm, gamma);
    return ggml_reex_mark_layer_norm_f32(ggml_add(context, multiply, beta));
}

static inline struct ggml_tensor * ggml_reex_layer_norm_f32_lut(struct ggml_context * context,
        struct ggml_tensor * input, struct ggml_tensor * gamma, struct ggml_tensor * beta, float epsilon) {
    struct ggml_tensor * norm = ggml_norm(context, input, epsilon);
    struct ggml_tensor * multiply = ggml_mul(context, norm, gamma);
    return ggml_reex_mark_layer_norm_f32_lut(ggml_add(context, multiply, beta));
}

#endif
