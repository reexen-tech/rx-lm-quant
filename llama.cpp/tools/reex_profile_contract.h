#pragma once

#include "ggml.h"
#include "../src/reex/reex_sage_attention.h"
#include "../vendor/nlohmann/json.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace reex_eval {

using json = nlohmann::ordered_json;

inline bool same(const json & left, const json & right) {
    return nlohmann::json::parse(left.dump()).dump() == nlohmann::json::parse(right.dump()).dump();
}

inline json hf_reference_execution_profile() {
    return {{"profile_id", "hf-native-bf16-eager-no-reex-v1"}, {"framework", "transformers"},
        {"parameter_dtype", "torch.bfloat16"}, {"kv_type", "bf16"}, {"attention", "eager"},
        {"lut", false}, {"bf16_pipeline", false}, {"sage", false}, {"tf32", false},
        {"applies_reex_product_math", false}};
}

inline json build_profile() {
    json result = json::object();
#ifdef REEX_EVAL_BUILD_GGML_REEX_LUT
    result["lut"] = true;
#else
    result["lut"] = false;
#endif
#ifdef REEX_EVAL_BUILD_GGML_REEX_LUT_SFU
    result["lut_sfu"] = true;
#else
    result["lut_sfu"] = false;
#endif
#ifdef REEX_EVAL_BUILD_GGML_REEX_LUT_SFU_TANH
    result["lut_sfu_tanh"] = true;
#else
    result["lut_sfu_tanh"] = false;
#endif
#ifdef REEX_EVAL_BUILD_GGML_REEX_LUT_DIV_HIGH_PRECISION
    result["lut_div_high_precision"] = true;
#else
    result["lut_div_high_precision"] = false;
#endif
#ifdef REEX_EVAL_BUILD_GGML_REEX_BF16_PIPELINE
    result["bf16_pipeline"] = true;
#else
    result["bf16_pipeline"] = false;
#endif
#ifdef REEX_EVAL_BUILD_GGML_REEX_GDN_STEP_BF16
    result["gdn_step_bf16"] = true;
#else
    result["gdn_step_bf16"] = false;
#endif
#ifdef REEX_EVAL_BUILD_GGML_REEX_BF16_FMA
    result["bf16_fma"] = true;
#else
    result["bf16_fma"] = false;
#endif
#ifdef REEX_EVAL_BUILD_REEX_SAGE_A8W8
    result["sage_compiled"] = true;
#else
    result["sage_compiled"] = false;
#endif
#ifdef REEX_EVAL_BUILD_GGML_USE_REEX_Q64
    result["q64"] = true;
#else
    result["q64"] = false;
#endif
#ifdef REEX_EVAL_BUILD_GGML_REEX_BF16_SCALE
    result["bf16_scale"] = true;
#else
    result["bf16_scale"] = false;
#endif
    return result;
}

inline void check_product_build(const json & profile) {
    const auto built = build_profile();
    for (const auto * name : {"lut", "lut_sfu", "lut_sfu_tanh", "lut_div_high_precision",
            "bf16_pipeline", "gdn_step_bf16", "bf16_fma"}) {
        if (!profile.contains(name) || !same(profile.at(name), built.at(name))) {
            throw std::runtime_error("product profile differs from actual build: " + std::string(name));
        }
    }
    for (const auto * name : {"sage_compiled", "q64", "bf16_scale"}) {
        if (built.at(name) != true) {
            throw std::runtime_error("product profile requires actual build capability: " + std::string(name));
        }
    }
}

inline int sage_tag(const ggml_tensor * tensor) {
    if (!tensor || tensor->op != GGML_OP_MUL_MAT) { return REEX_SAGE_MM_PLAIN; }
    int32_t tag = 0;
    std::memcpy(&tag, reinterpret_cast<const int32_t *>(tensor->op_params) + 1, sizeof(tag));
    return tag == REEX_SAGE_MM_QK || tag == REEX_SAGE_MM_PV ? tag : REEX_SAGE_MM_PLAIN;
}

inline json tensor(const ggml_tensor * value) {
    if (!value) { return nullptr; }
    return {{"name", value->name}, {"dtype", ggml_type_name(value->type)},
        {"ne", {value->ne[0], value->ne[1], value->ne[2], value->ne[3]}},
        {"nb", {value->nb[0], value->nb[1], value->nb[2], value->nb[3]}}};
}

struct sage_observations {
    bool enabled = false;
    json layers = json::object();
    json expected_cache_types = json::object();
    json observed_cache_types = json::object();
    uint64_t context_epoch = 0;

    void observe(const ggml_tensor * value, const std::string & phase = "") {
        const int tag = sage_tag(value);
        if (!enabled || tag == REEX_SAGE_MM_PLAIN) { return; }
        const auto * params = reinterpret_cast<const int32_t *>(value->op_params);
        const int layer = params[7] - 1;
        if (layer < 0 || !value->src[0] || !value->src[1]) {
            throw std::runtime_error("Sage graph observation has missing layer or operand");
        }
        if (value->type != GGML_TYPE_F32 || value->src[1]->type != GGML_TYPE_F32) {
            throw std::runtime_error("Sage graph observation requires actual F32 query/probability and destination");
        }
        const char * kind = tag == REEX_SAGE_MM_QK ? "qk" : "pv";
        const char * cache = tag == REEX_SAGE_MM_QK ? "k" : "v";
        const std::string cache_type = ggml_type_name(value->src[0]->type);
        if (expected_cache_types.contains(cache) && expected_cache_types.at(cache) != cache_type) {
            throw std::runtime_error("actual Sage cache operand differs: " + std::string(cache));
        }
        observed_cache_types[cache] = cache_type;
        const uint64_t epoch = uint64_t(uint32_t(params[4])) | (uint64_t(uint32_t(params[5])) << 32);
        if (epoch == 0 || (context_epoch != 0 && epoch != context_epoch)) {
            throw std::runtime_error("Sage graph epoch is missing or changed within a fresh context");
        }
        context_epoch = epoch;
        float scale = 1.0f;
        std::memcpy(&scale, params + 2, sizeof(scale));
        json observation {{"kind", kind}, {"tag", tag}, {"layer", layer}, {"epoch", epoch}, {"phase", phase},
            {"layout", params[6]}, {"swa", params[8]}, {"q_scale_input", scale},
            {"src0", tensor(value->src[0])}, {"src1", tensor(value->src[1])}, {"dst", tensor(value)}};
        const std::string key = std::to_string(layer) + ":" + kind;
        if (!layers.contains(key)) {
            layers[key] = {{"layer", layer}, {"kind", kind}, {"observations", 0}, {"first", observation}};
        }
        auto & entry = layers[key];
        entry["observations"] = entry.at("observations").get<uint64_t>() + 1;
        entry["last"] = observation;
    }

    json record(int expected_layers) const {
        if (!enabled) { return nullptr; }
        if (context_epoch == 0 || layers.size() != static_cast<size_t>(expected_layers) * 2) {
            throw std::runtime_error("Sage graph observations omit expected model layers");
        }
        for (int layer = 0; layer < expected_layers; ++layer) {
            for (const auto * kind : {"qk", "pv"}) {
                if (!layers.contains(std::to_string(layer) + ":" + kind)) {
                    throw std::runtime_error("Sage graph observations omit layer/kind");
                }
            }
        }
        return {{"enabled", true}, {"expected_model_layers", expected_layers}, {"layer_kind_observations", layers},
            {"context_epoch", context_epoch},
            {"expected_kv_types", expected_cache_types}, {"observed_kv_view_types", observed_cache_types},
            {"scope", "scheduler evaluation graph ask-callback metadata; not a per-layer CUDA launch counter"},
            {"execution_crosscheck", "requires successful decode, actual reex_sage_full_qk/pv CUDA launch trace and tagged no-fallback contract"}};
    }
};

} // namespace reex_eval
