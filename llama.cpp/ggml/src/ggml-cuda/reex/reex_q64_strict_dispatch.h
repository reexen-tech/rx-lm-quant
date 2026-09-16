#pragma once

#include "ggml.h"

static inline bool reex_q64_is_strict_vision_weight(const ggml_tensor * tensor) {
    return tensor != nullptr &&
        (tensor->type == GGML_TYPE_Q8_0_64 || tensor->type == GGML_TYPE_Q4_0_64) &&
        (tensor->flags & GGML_TENSOR_FLAG_REEX_VISION_Q64) != 0;
}
