#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "../src/reex/reex_sage_attention.h"
#include "../vendor/nlohmann/json.hpp"

#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace reex_eval {

using json = nlohmann::ordered_json;

inline bool lut_graph_profile(const json & profile) {
    const auto id = profile.value("profile_id", "");
    return id == "text4096x32-product-hardware-sage-fullattn-lutgraph-v3" ||
           id == "audio-serving-product-hardware-sage-fullattn-lutgraph-v3";
}

inline bool bf16_graph_profile(const json & profile) {
    const auto id = profile.value("profile_id", "");
    return id == "text4096x32-product-hardware-sage-fullattn-bf16graph-v2" ||
           id == "audio-serving-product-hardware-sage-fullattn-bf16graph-v2" || lut_graph_profile(profile);
}

inline json lut_graph_policy_fields() {
    return {{"audio_nonlinear_policy", "glmasr-lut-sfu-v1"}, {"gelu_erf_policy", "native-erf-v1"},
        {"lut_native_sin_cos", false}, {"lut_native_exp", false}, {"lut_native_log", false},
        {"lut_native_reciprocal", false}, {"lut_native_rsqrt", false}, {"lut_native_sqrt", false}};
}

inline bool same(const json & left, const json & right) {
    return nlohmann::json::parse(left.dump()).dump() == nlohmann::json::parse(right.dump()).dump();
}

inline bool bf16_pipeline_build_enabled() {
#ifdef REEX_EVAL_BUILD_GGML_REEX_BF16_PIPELINE
    return true;
#else
    return false;
#endif
}

inline void check_graph_policy(const json & profile) {
    if (bf16_graph_profile(profile)) {
        if (!profile.contains("text_graph_bf16_policy") ||
                profile.at("text_graph_bf16_policy") != "glmasr-graph-boundary-v1") {
            throw std::runtime_error("product profile differs at text_graph_bf16_policy");
        }
    } else if (profile.contains("text_graph_bf16_policy")) {
        throw std::runtime_error("legacy profile cannot select a text BF16 graph policy");
    }
    const auto fields = lut_graph_policy_fields();
    for (const auto & item : fields.items()) {
        if (lut_graph_profile(profile)) {
            if (!profile.contains(item.key()) || !same(profile.at(item.key()), item.value())) {
                throw std::runtime_error("product profile differs at " + item.key());
            }
        } else if (profile.contains(item.key())) {
            throw std::runtime_error("legacy profile cannot select a LUT graph policy: " + item.key());
        }
    }
}

inline json hf_reference_execution_profile() {
    return {{"profile_id", "hf-native-bf16-eager-no-reex-v1"}, {"framework", "transformers"},
        {"parameter_dtype", "torch.bfloat16"}, {"kv_type", "bf16"}, {"attention", "eager"},
        {"lut", false}, {"bf16_pipeline", false}, {"sage", false}, {"tf32", false},
        {"applies_reex_product_math", false}};
}

inline json build_profile(const json * profile = nullptr) {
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
    if (profile && bf16_graph_profile(*profile)) {
#ifdef REEX_EVAL_BUILD_GGML_REEX_BF16_PIPELINE
        result["glmasr_bf16_pipeline"] = true;
#else
        result["glmasr_bf16_pipeline"] = false;
#endif
    }
    if (profile && lut_graph_profile(*profile)) {
        result.update(lut_graph_policy_fields());
#ifndef REEX_EVAL_BUILD_GGML_REEX_LUT
        result["audio_nonlinear_policy"] = "native-precise-v1";
#endif
#ifdef REEX_EVAL_BUILD_GGML_REEX_LUT_NATIVE_SIN_COS
        result["lut_native_sin_cos"] = true;
#endif
#ifdef REEX_EVAL_BUILD_GGML_REEX_LUT_NATIVE_EXP
        result["lut_native_exp"] = true;
#endif
#ifdef REEX_EVAL_BUILD_GGML_REEX_LUT_NATIVE_LOG
        result["lut_native_log"] = true;
#endif
#ifdef REEX_EVAL_BUILD_GGML_REEX_LUT_NATIVE_RECIPROCAL
        result["lut_native_reciprocal"] = true;
#endif
#ifdef REEX_EVAL_BUILD_GGML_REEX_LUT_NATIVE_RSQRT
        result["lut_native_rsqrt"] = true;
#endif
#ifdef REEX_EVAL_BUILD_GGML_REEX_LUT_NATIVE_SQRT
        result["lut_native_sqrt"] = true;
#endif
    }
    return result;
}

inline void check_product_build(const json & profile) {
    check_graph_policy(profile);
    const auto built = build_profile(&profile);
    if (built.at("bf16_pipeline") == true && !bf16_graph_profile(profile)) {
        throw std::runtime_error("direct GGML_REEX_BF16_PIPELINE requires the bf16graph-v2 product profile; legacy v1 is historical");
    }
    if (built.at("lut") == true && bf16_graph_profile(profile) && !lut_graph_profile(profile)) {
        throw std::runtime_error("direct GGML_REEX_LUT requires the lutgraph-v3 product profile; bf16graph-v2 is historical");
    }
    if (bf16_graph_profile(profile) && built.at("glmasr_bf16_pipeline") != true) {
        throw std::runtime_error("product profile requires actual build capability: glmasr_bf16_pipeline");
    }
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
    if (lut_graph_profile(profile)) {
        const auto fields = lut_graph_policy_fields();
        for (const auto & item : fields.items()) {
            if (!same(profile.at(item.key()), built.at(item.key()))) {
                throw std::runtime_error("product profile differs from actual build: " + item.key());
            }
        }
    }
}

struct bf16_graph_observations {
    bool enabled = false;
    json boundaries = json::object();
    uint64_t empty_pruned_graph_observations = 0;

    static bool marked(const ggml_tensor * value) {
        return value && std::string(value->name).find("reex_glmasr_bf16_") == 0;
    }

    static std::pair<std::string, int> location(const ggml_tensor * value) {
        std::string kind = std::string(value->name).substr(std::strlen("reex_glmasr_bf16_"));
        int layer = -1;
        if (kind != "input_consumed") {
            const auto separator = kind.rfind('-');
            if (separator == std::string::npos) {
                throw std::runtime_error("BF16 graph marker has no layer");
            }
            size_t used = 0;
            layer = std::stoi(kind.substr(separator + 1), &used);
            if (used != kind.size() - separator - 1) {
                throw std::runtime_error("BF16 graph marker has an invalid layer");
            }
            kind.resize(separator);
        }
        if (kind != "input_consumed" && kind != "q_rope" && kind != "k_rope" &&
                kind != "attn_residual" && kind != "ffn_residual" && kind != "cvec") {
            throw std::runtime_error("unknown BF16 graph boundary kind");
        }
        return {kind, layer};
    }

    bool observe(ggml_tensor * value, bool ask) {
        if (!enabled || !marked(value)) { return false; }
        if (value->op != GGML_OP_CPY || value->type != GGML_TYPE_BF16 || !value->src[0] ||
                value->src[0]->type != GGML_TYPE_F32 || !ggml_are_same_shape(value, value->src[0]) ||
                !ggml_is_contiguous(value) || !ggml_is_contiguous(value->src[0])) {
            throw std::runtime_error("BF16 graph marker is not a contiguous F32-to-BF16 store");
        }
        // Intermediate MTMD batches can prune every final-layer output row.
        if (ggml_nelements(value) == 0) {
            if (ask) { ++empty_pruned_graph_observations; }
            return false;
        }
        const auto where = location(value);
        const std::string key = where.first + ":" + std::to_string(where.second);
        if (ask) {
            if (!boundaries.contains(key)) {
                boundaries[key] = {{"kind", where.first}, {"layer", where.second},
                    {"input_dtype", "f32"}, {"store_dtype", "bf16"},
                    {"ne", {value->ne[0], value->ne[1], value->ne[2], value->ne[3]}},
                    {"graph_observations", 0}, {"executed_sample_checks", 0},
                    {"sampled_elements", 0}, {"rne_mismatches", 0}};
            }
            auto & record = boundaries.at(key);
            record["ne"] = {value->ne[0], value->ne[1], value->ne[2], value->ne[3]};
            record["graph_observations"] = record.at("graph_observations").get<uint64_t>() + 1;
            return true;
        }
        if (!boundaries.contains(key)) {
            throw std::runtime_error("BF16 boundary executed without its graph observation");
        }
        const size_t count = static_cast<size_t>(std::min<int64_t>(32, ggml_nelements(value)));
        std::vector<float> source(count);
        std::vector<uint16_t> stored(count);
        ggml_backend_tensor_get(value->src[0], source.data(), 0, count * sizeof(float));
        ggml_backend_tensor_get(value, stored.data(), 0, count * sizeof(uint16_t));
        auto & record = boundaries.at(key);
        record["executed_sample_checks"] = record.at("executed_sample_checks").get<uint64_t>() + 1;
        record["sampled_elements"] = record.at("sampled_elements").get<uint64_t>() + count;
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(source[i])) {
                throw std::runtime_error("nonfinite input at a BF16 graph boundary");
            }
            uint32_t bits;
            std::memcpy(&bits, &source[i], sizeof(bits));
            const uint32_t tail = bits & 0xffffu;
            const uint16_t expected = static_cast<uint16_t>((bits >> 16) +
                (tail > 0x8000u || (tail == 0x8000u && ((bits >> 16) & 1u))));
            if (stored[i] != expected) {
                record["rne_mismatches"] = record.at("rne_mismatches").get<uint64_t>() + 1;
                throw std::runtime_error("BF16 graph boundary differs from independent RNE bit oracle");
            }
        }
        return true;
    }

    json complete(int layers) const {
        if (!enabled) { return nullptr; }
        if (layers <= 0) { throw std::runtime_error("BF16 graph requires a positive layer count"); }
        const auto require_boundary = [&](const std::string & kind, int layer) {
            const std::string key = kind + ":" + std::to_string(layer);
            if (!boundaries.contains(key) || boundaries.at(key).at("graph_observations") == 0 ||
                    boundaries.at(key).at("executed_sample_checks") == 0 ||
                    boundaries.at(key).at("sampled_elements") == 0 || boundaries.at(key).at("rne_mismatches") != 0) {
                throw std::runtime_error("missing actual BF16 graph boundary evidence: " + key);
            }
        };
        require_boundary("input_consumed", -1);
        for (int layer = 0; layer < layers; ++layer) {
            for (const char * kind : {"q_rope", "k_rope", "attn_residual", "ffn_residual"}) {
                require_boundary(kind, layer);
            }
        }
        json records = json::array();
        for (const auto & item : boundaries.items()) {
            const auto & row = item.value();
            const auto kind = row.at("kind").get<std::string>();
            const int layer = row.at("layer").get<int>();
            if ((kind == "input_consumed" && layer != -1) ||
                    (kind != "input_consumed" && (layer < 0 || layer >= layers))) {
                throw std::runtime_error("BF16 graph boundary layer differs from the actual model");
            }
            require_boundary(kind, layer);
            records.push_back(row);
        }
        return {{"schema", "reex.glmasr-bf16-graph-observations.v1"},
            {"policy", "glmasr-graph-boundary-v1"}, {"expected_model_layers", layers},
            {"boundaries", records}, {"empty_pruned_graph_observations", empty_pruned_graph_observations},
            {"graph_observations_are_not_per_layer_gpu_hit_counts", true}};
    }
};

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
