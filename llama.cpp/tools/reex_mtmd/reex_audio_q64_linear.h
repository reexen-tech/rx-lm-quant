#pragma once

#ifdef REEX_AUDIO_ADAPTERS

#include "ggml.h"

#include <stdexcept>
#include <string>

static inline ggml_tensor * reex_audio_q64_mul_mat(
        ggml_context * context, ggml_tensor * weight, ggml_tensor * input) {
    const bool q64 = weight->type == GGML_TYPE_Q8_0_64 || weight->type == GGML_TYPE_Q4_0_64;
    if (q64) {
        const std::string tensor_name = ggml_get_name(weight);
#ifndef GGML_USE_REEX_Q64
        throw std::runtime_error("audio Q64 Linear requires GGML_USE_REEX_Q64: " + tensor_name);
#else
        if ((weight->flags & GGML_TENSOR_FLAG_REEX_VISION_Q64) == 0) {
            throw std::runtime_error("audio Q64 Linear is missing its validated plan strict flag: " + tensor_name);
        }
        if (input->type != GGML_TYPE_F32) {
            throw std::runtime_error("audio Q64 Linear requires an F32 activation container: " + tensor_name);
        }
        if (!ggml_is_matrix(weight) || !ggml_is_matrix(input) || weight->ne[0] % 64 != 0 ||
                weight->ne[0] != input->ne[0]) {
            throw std::runtime_error("audio Q64 Linear has an incompatible block-64 matrix shape: " + tensor_name);
        }
#endif
    }
    ggml_tensor * result = ggml_mul_mat(context, weight, input);
    if (q64 && result->type != GGML_TYPE_F32) {
        throw std::runtime_error("audio Q64 Linear requires an F32 output container: " + std::string(ggml_get_name(weight)));
    }
    return result;
}

#endif
