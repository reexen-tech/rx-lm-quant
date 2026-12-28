#pragma once

#ifndef GGML_USE_REEX_Q64
#include "llama-model-loader.h"
#include <stdexcept>
#endif

namespace reex_glmasr_spin {

constexpr const char * r3_key = "reex.glmasr.spin.r3";
constexpr const char * r4_key = "reex.glmasr.spin.r4";

#ifndef GGML_USE_REEX_Q64
// Keep vocabulary, sizing and offline tools independent of inference support.
inline void check_weights(const llama_model_loader & ml) {
    if (ml.no_alloc || gguf_find_key(ml.metadata, "reex.glmasr.role") < 0) {
        return;
    }
    if (gguf_find_key(ml.metadata, r3_key) >= 0 || gguf_find_key(ml.metadata, r4_key) >= 0) {
        throw std::runtime_error("GLM-ASR R3/R4 rotations require GGML_USE_REEX_Q64=ON");
    }
    for (const auto & weight : ml.weights_map) {
        const auto type = weight.second.tensor->type;
        if (type == GGML_TYPE_Q4_0_64 || type == GGML_TYPE_Q8_0_64) {
            throw std::runtime_error("GLM-ASR Q64 weights require GGML_USE_REEX_Q64=ON");
        }
    }
}
#endif

} // namespace reex_glmasr_spin
