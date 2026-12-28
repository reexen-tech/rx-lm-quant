#pragma once

#include "gguf.h"
#include "llama-reex-glmasr-guard.h"

#include <stdexcept>
#include <string>

struct llama_model;

namespace reex_glmasr_spin {

// Both transforms use normalized, natural-order Sylvester matrices.
// R3 acts on post-RoPE Q/K, R4 acts on the FFN down projection input.
struct rotations {
    bool r3;
    bool r4;
};

inline rotations read(const gguf_context * ctx) {
    const bool r3 = gguf_find_key(ctx, r3_key) >= 0;
    const bool r4 = gguf_find_key(ctx, r4_key) >= 0;
    if (r3 || r4) {
        const auto require = [ctx](const char * key, const std::string & expected) {
            const int64_t i = gguf_find_key(ctx, key);
            if (i < 0 || gguf_get_kv_type(ctx, i) != GGUF_TYPE_STRING || gguf_get_val_str(ctx, i) != expected) {
                throw std::runtime_error(std::string("GLM-ASR rotation requires ") + key + "=" + expected);
            }
        };
        require("general.architecture", "llama");
        require("reex.glmasr.architecture", "GlmAsrForConditionalGeneration");
        require("reex.glmasr.role", "text");
        if (r3) {
            require(r3_key, "hadamard-128-v1");
        }
        if (r4) {
            require(r4_key, "hadamard-64-v1");
        }
        if (gguf_find_key(ctx, "prism.hadamard.version") >= 0) {
            throw std::runtime_error("GLM-ASR rotations cannot be stacked with prism.hadamard");
        }
    }
    return {r3, r4};
}

void configure(const gguf_context * ctx, llama_model & model);

} // namespace reex_glmasr_spin
