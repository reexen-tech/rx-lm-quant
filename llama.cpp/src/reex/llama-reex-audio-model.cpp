#include "llama-reex-audio-model.h"

#ifdef REEX_AUDIO_ADAPTERS

#include "../llama-model.h"
#include "llama-reex-glmasr-quant.h"
#include "gguf.h"

#include <array>
#include <map>
#include <stdexcept>
#include <string>

void llama_reex_glmasr_validate_text_metadata(const gguf_context * metadata) {
    const int64_t role = gguf_find_key(metadata, "reex.glmasr.role");
    if (role < 0 || gguf_get_kv_type(metadata, role) != GGUF_TYPE_STRING ||
            std::string(gguf_get_val_str(metadata, role)) != "text") {
        return;
    }
    const int64_t scale = gguf_find_key(metadata, GLMASR_SCALE_DTYPE);
    // Legacy Q64 text has no declaration; an ARRAY declaration is still present.
    if (scale < 0) {
        return;
    }
    const gguf_type type = gguf_get_kv_type(metadata, scale);
    const int64_t storage = gguf_find_key(metadata, "reex.glmasr.storage_dtype");
    const std::string format = storage >= 0 && gguf_get_kv_type(metadata, storage) == GGUF_TYPE_STRING
        ? gguf_get_val_str(metadata, storage) : "";
    if ((format != "q8_0_64" && format != "q4_0_64") || type != GGUF_TYPE_STRING ||
            std::string(gguf_get_val_str(metadata, scale)) != "bf16") {
        throw std::runtime_error(std::string("incompatible text Q64 scale dtype: ") + GLMASR_SCALE_DTYPE +
            " (GGUF type " + gguf_type_name(type) +
            (type == GGUF_TYPE_STRING ? ", value '" + std::string(gguf_get_val_str(metadata, scale)) + "'" : "") +
            "): expected STRING 'bf16' for Q8_0_64/Q4_0_64 text; current storage '" + format + "'");
    }
}

void llama_reex_glmasr_validate_text_storage(const llama_model * model, const char * storage) {
    const auto invalid = [](const std::string & message) {
        throw std::runtime_error("modern audio text storage contract: " + message);
    };
    if (!model || !storage) {
        invalid("model and current storage are required");
    }
    const std::string format = storage;
    const ggml_type target = format == "bf16" ? GGML_TYPE_BF16 :
        format == "q8_0_64" ? GGML_TYPE_Q8_0_64 :
        format == "q4_0_64" ? GGML_TYPE_Q4_0_64 : GGML_TYPE_COUNT;
    if (target == GGML_TYPE_COUNT) {
        invalid("unsupported current storage");
    }
    // Vocabulary-only callers have no loaded tensors; execution callers verify the full inventory below.
    if (model->tensors_by_name.empty()) {
        return;
    }
    using shape = std::array<int64_t, GGML_MAX_DIMS>;
    std::map<std::string, shape> expected {
        {"token_embd.weight", {2048, 59264, 1, 1}},
        {"output.weight", {2048, 59264, 1, 1}},
        {"output_norm.weight", {2048, 1, 1, 1}},
    };
    const std::map<std::string, shape> layer {
        {"attn_norm.weight", {2048, 1, 1, 1}}, {"ffn_norm.weight", {2048, 1, 1, 1}},
        {"attn_q.weight", {2048, 2048, 1, 1}}, {"attn_k.weight", {2048, 512, 1, 1}},
        {"attn_v.weight", {2048, 512, 1, 1}}, {"attn_output.weight", {2048, 2048, 1, 1}},
        {"ffn_gate.weight", {2048, 6144, 1, 1}}, {"ffn_up.weight", {2048, 6144, 1, 1}},
        {"ffn_down.weight", {6144, 2048, 1, 1}},
    };
    for (int index = 0; index < 28; ++index) {
        for (const auto & item : layer) {
            expected.emplace("blk." + std::to_string(index) + "." + item.first, item.second);
        }
    }
    if (model->tensors_by_name.size() != expected.size()) {
        invalid("actual decoder tensor coverage differs");
    }
    for (const auto & item : model->tensors_by_name) {
        const auto found = expected.find(item.first);
        if (found == expected.end() || !item.second) {
            invalid("unknown or duplicate decoder tensor: " + item.first);
        }
        const auto * tensor = item.second;
        for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
            if (tensor->ne[axis] != found->second[axis]) {
                invalid("actual decoder shape differs: " + item.first);
            }
        }
        const ggml_type required = found->second[1] == 1 ? GGML_TYPE_BF16 : target;
        if (tensor->type != required) {
            invalid("actual decoder type disagrees with current storage: " + item.first);
        }
        expected.erase(found);
    }
}

#endif
