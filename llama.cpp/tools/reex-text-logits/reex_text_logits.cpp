#include "common.h"
#include "llama.h"
#include "ggml.h"
#include "../reex_profile_contract.h"
#include "hash/hash.h"
#include "../../vendor/nlohmann/json.hpp"
extern "C" {
#include "hash/sha256/sha256.h"
}

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::ordered_json;

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error("text logits: " + message);
    }
}

int64_t integer(const json & value, int64_t minimum, int64_t maximum, const std::string & name) {
    require(value.is_number_integer() &&
        (!value.is_number_unsigned() || value.get<uint64_t>() <= static_cast<uint64_t>(maximum)),
        name + " must be an integer in range");
    const auto result = value.get<int64_t>();
    require(result >= minimum && result <= maximum, name + " is out of range");
    return result;
}

std::string digest(const json & value, const std::string & name) {
    require(value.is_string(), name + " must be a SHA256 string");
    const auto result = value.get<std::string>();
    require(result.size() == 64 && result.find_first_not_of("0123456789abcdef") == std::string::npos,
        name + " is not lowercase SHA256");
    return result;
}

std::string file_sha(const fs::path & path) {
    std::ifstream stream(path, std::ios::binary);
    require(static_cast<bool>(stream), "cannot read " + path.string());
    sha256_t state;
    sha256_init(&state);
    std::array<unsigned char, 1024 * 1024> buffer {};
    while (stream) {
        stream.read(reinterpret_cast<char *>(buffer.data()), buffer.size());
        sha256_update(&state, buffer.data(), static_cast<size_t>(stream.gcount()));
    }
    require(stream.eof(), "file read failed " + path.string());
    unsigned char bytes[SHA256_DIGEST_SIZE];
    sha256_final(&state, bytes);
    const char hex[] = "0123456789abcdef";
    std::string result;
    for (const auto byte : bytes) {
        result += hex[byte >> 4];
        result += hex[byte & 15];
    }
    return result;
}

std::vector<uint8_t> read_bytes(const fs::path & path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    require(static_cast<bool>(stream), "cannot open " + path.string());
    const auto length = static_cast<std::streamoff>(stream.tellg());
    require(length > 0 && length <= 64 * 1024 * 1024, "input manifest must be between 1 and 64 MiB");
    std::vector<uint8_t> bytes(static_cast<size_t>(length));
    stream.seekg(0);
    stream.read(reinterpret_cast<char *>(bytes.data()), length);
    require(stream.gcount() == length, "short input manifest read");
    return bytes;
}

json parse_json(const std::vector<uint8_t> & bytes) {
    std::vector<std::set<std::string>> keys;
    return json::parse(bytes.begin(), bytes.end(), [&](int, json::parse_event_t event, json & parsed) {
        if (event == json::parse_event_t::object_start) {
            keys.emplace_back();
        } else if (event == json::parse_event_t::key) {
            require(!keys.empty() && keys.back().insert(parsed.get<std::string>()).second,
                "duplicate input JSON key");
        } else if (event == json::parse_event_t::object_end) {
            keys.pop_back();
        }
        return true;
    });
}

void write_json(const fs::path & path, const json & value) {
    require(!fs::exists(path), "refusing to overwrite " + path.string());
    std::ofstream stream(path);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream << value.dump(2) << '\n';
}

json file_reference(const fs::path & path) {
    return {{"path", path.string()}, {"bytes", fs::file_size(path)}, {"sha256", file_sha(path)}};
}

std::string ids_sha(const json & ids) {
    std::vector<uint8_t> bytes;
    bytes.reserve(ids.size() * 4);
    for (const auto & value : ids) {
        const uint32_t token = static_cast<uint32_t>(value.get<int32_t>());
        for (unsigned shift = 0; shift < 32; shift += 8) {
            bytes.push_back(static_cast<uint8_t>(token >> shift));
        }
    }
    return hash_sha256_hex(bytes.data(), bytes.size());
}

std::string score_sha(const json & chunk) {
    const json ordered {{"input_ids", chunk.at("input_ids")}, {"score_positions", chunk.at("score_positions")},
        {"target_ids", chunk.at("target_ids")}};
    const std::string canonical = ordered.dump();
    return hash_sha256_hex(canonical.data(), canonical.size());
}

struct protocol {
    int context;
    int count;
    int score_begin;
    int score_end;
    int vocab;
    bool formal;
};

bool product_profile(const json & profile) {
    const auto id = profile.value("profile_id", "");
    return id == "text4096x32-product-hardware-sage-fullattn-v1" ||
           id == "text4096x32-product-hardware-sage-fullattn-bf16graph-v2" ||
           id == "text4096x32-product-hardware-sage-fullattn-lutgraph-v3";
}

void validate_product_profile(const json & profile) {
    reex_eval::check_graph_policy(profile);
    const json fixed {{"kv_type", "f16"}, {"lut", true}, {"bf16_pipeline", true}, {"sage", true},
        {"expected_kv_types", {{"k", "q8_0"}, {"v", "f16"}}}, {"sage_kv_policy", "default_auto"},
        {"sage_group", 64}, {"sage_f16_kv", false}, {"sage_fused_prefill", false},
        {"lut_sfu", true}, {"lut_sfu_tanh", true}, {"lut_div_high_precision", true},
        {"gdn_step_bf16", true}, {"bf16_fma", false}, {"tf32", false}, {"cuda_graphs", false},
        {"a16w4", false}, {"psum_bits", nullptr}};
    for (const auto & item : fixed.items()) {
        require(profile.contains(item.key()) && reex_eval::same(profile.at(item.key()), item.value()),
                "product profile differs at " + item.key());
    }
}

protocol validate_input(const json & input) {
    require(input.at("schema") == "reex.text-logits.input.v1", "unsupported input schema");
    require(input.at("mode") == "formal_text32" || input.at("mode") == "protocol_test", "unsupported input mode");
    const bool formal = input.at("mode") == "formal_text32";
    const auto & profile = input.at("comparison_profile");
    require(profile.is_object() && profile.at("profile_id").is_string() &&
        !profile.at("profile_id").get<std::string>().empty(), "profile_id is required");
    const auto profile_id = profile.at("profile_id").get<std::string>();
    require(profile_id != "audio-serving-product-hardware-sage-fullattn-v1" &&
        profile_id != "audio-serving-product-hardware-sage-fullattn-bf16graph-v2" &&
        profile_id != "audio-serving-product-hardware-sage-fullattn-lutgraph-v3",
        "audio product profile is not valid for text logits");
    reex_eval::check_graph_policy(profile);
    require(profile.at("execution") == "bulk", "only the explicit bulk profile is supported");
    const int context = integer(profile.at("context_length"), 2, 65536, "context_length");
    const int count = integer(profile.at("chunk_count"), 1, 4096, "chunk_count");
    const int begin = integer(profile.at("score_start"), 0, context - 2, "score_start");
    const int end = integer(profile.at("score_end"), begin + 1, context - 1, "exclusive score_end");
    if (formal) {
        require(context == 4096 && count == 32 && begin == 2048 && end == 4095,
            "formal_text32 requires exactly4096 tokens x32 chunks and scores2048..4094; INCOMPLETE otherwise");
    }
    require(profile.at("kv_type") == "bf16" || profile.at("kv_type") == "f16" || profile.at("kv_type") == "f32",
        "unsupported KV type");
    require(profile.at("flash_attention").is_boolean() && !profile.at("flash_attention").get<bool>(),
        "this bulk profile requires FlashAttention OFF");
    integer(profile.at("n_batch"), context, 65536, "n_batch");
    integer(profile.at("n_ubatch"), 1, profile.at("n_batch").get<int64_t>(), "n_ubatch");
    integer(profile.at("threads"), 1, 1024, "threads");
    for (const char * flag : {"lut", "bf16_pipeline", "sage"}) {
        require(profile.at(flag).is_boolean(), std::string(flag) + " must be a frozen boolean");
    }
    if (product_profile(profile)) {
        validate_product_profile(profile);
        require(input.contains("reference_execution_profile") && reex_eval::same(
                input.at("reference_execution_profile"), reex_eval::hf_reference_execution_profile()),
                "actual HF reference execution profile differs");
    } else {
        require(!profile.at("sage").get<bool>(), "this explicit profile requires Sage OFF");
    }
    const auto & vocabulary = input.at("vocabulary");
    const int vocab = integer(vocabulary.at("size"), 2, 1 << 24, "vocabulary size");
    digest(vocabulary.at("sha256"), "vocabulary SHA256");
    require(vocabulary.at("algorithm") == "sha256-json-utf8-token-id-order-v1", "unsupported vocabulary digest algorithm");
    const auto & bos = input.at("bos");
    require(bos.at("add_bos").is_boolean(), "BOS add_bos must be boolean");
    require(bos.at("policy") == "preserve" || bos.at("policy") == "replace_first", "unknown BOS policy");
    const int bos_id = integer(bos.at("token_id"), -1, vocab - 1, "BOS token ID");
    if (bos.at("policy") == "replace_first") {
        require(bos_id >= 0 && bos.at("add_bos").get<bool>(), "BOS replacement requires actual add_bos and a valid BOS ID");
    }
    const auto & chunks = input.at("chunks");
    require(chunks.is_array() && chunks.size() == static_cast<size_t>(count), "actual chunk count differs; INCOMPLETE input");
    for (int index = 0; index < count; ++index) {
        const auto & chunk = chunks.at(index);
        require(integer(chunk.at("index"), 0, count - 1, "chunk index") == index, "chunk order or duplicate index differs");
        const auto & raw = chunk.at("raw_input_ids");
        const auto & ids = chunk.at("input_ids");
        const auto & positions = chunk.at("score_positions");
        const auto & targets = chunk.at("target_ids");
        require(raw.is_array() && ids.is_array() && raw.size() == static_cast<size_t>(context) && raw.size() == ids.size(),
            "every raw/actual chunk must contain the complete context length");
        require(positions.is_array() && targets.is_array() && positions.size() == static_cast<size_t>(end - begin) && targets.size() == positions.size(),
            "score position or target count differs");
        for (int position = 0; position < context; ++position) {
            const int raw_id = integer(raw.at(position), 0, vocab - 1, "raw token ID");
            const int token = integer(ids.at(position), 0, vocab - 1, "actual token ID");
            const int expected = position == 0 && bos.at("policy") == "replace_first" ? bos_id : raw_id;
            require(token == expected, "actual IDs do not match raw IDs and the frozen BOS policy");
        }
        for (int row = 0; row < end - begin; ++row) {
            const int position = integer(positions.at(row), begin, end - 1, "score position");
            require(position == begin + row, "score mask/order differs from the contiguous protocol");
            require(integer(targets.at(row), 0, vocab - 1, "target token ID") == ids.at(position + 1).get<int>(),
                "target token is not the next frozen actual token");
        }
        require(digest(chunk.at("input_ids_sha256"), "chunk input IDs SHA256") == ids_sha(ids),
            "chunk input IDs byte digest differs");
        require(digest(chunk.at("score_identity_sha256"), "chunk score identity SHA256") == score_sha(chunk),
            "chunk input/score/target identity digest differs");
        if (chunk.contains("token_offset_begin") || chunk.contains("token_offset_end")) {
            require(integer(chunk.at("token_offset_begin"), 0, std::numeric_limits<int32_t>::max(), "chunk offset begin") ==
                    static_cast<int64_t>(index) * context &&
                integer(chunk.at("token_offset_end"), 0, std::numeric_limits<int32_t>::max(), "chunk offset end") ==
                    static_cast<int64_t>(index + 1) * context, "chunk source offsets are not contiguous complete windows");
        }
    }
    return {context, count, begin, end, vocab, formal};
}

json test_input(bool formal) {
    const int context = formal ? 4096 : 8;
    const int count = formal ? 32 : 2;
    json input {{"schema", "reex.text-logits.input.v1"}, {"mode", formal ? "formal_text32" : "protocol_test"},
        {"vocabulary", {{"size", 8}, {"sha256", std::string(64, '0')}, {"algorithm", "sha256-json-utf8-token-id-order-v1"}}},
        {"bos", {{"token_id", 1}, {"policy", "preserve"}, {"add_bos", false}}},
        {"comparison_profile", {{"profile_id", "synthetic-bulk"}, {"execution", "bulk"}, {"context_length", context},
            {"chunk_count", count}, {"score_start", context / 2}, {"score_end", context - 1}, {"kv_type", "bf16"},
            {"flash_attention", false}, {"n_batch", context}, {"n_ubatch", 4}, {"threads", 1},
            {"lut", false}, {"bf16_pipeline", false}, {"sage", false}}},
        {"chunks", json::array()}};
    for (int index = 0; index < count; ++index) {
        json ids = json::array();
        json positions = json::array();
        json targets = json::array();
        for (int position = 0; position < context; ++position) {
            ids.push_back(position % 8);
        }
        for (int position = context / 2; position < context - 1; ++position) {
            positions.push_back(position);
            targets.push_back(ids.at(position + 1));
        }
        input["chunks"].push_back({{"index", index}, {"raw_input_ids", ids}, {"input_ids", ids},
            {"score_positions", positions}, {"target_ids", targets}});
        auto & chunk = input["chunks"].back();
        chunk["input_ids_sha256"] = ids_sha(ids);
        chunk["score_identity_sha256"] = score_sha(chunk);
    }
    return input;
}

void self_test() {
    int count = 0;
    const auto good = test_input(false);
    validate_input(good);
    ++count;
    validate_input(test_input(true));
    ++count;
    auto rejected = [&](json value, const std::string & expected = "") {
        bool failed = false;
        try { validate_input(value); } catch (const std::exception & error) {
            require(expected.empty() || error.what() == "text logits: " + expected,
                "self-test rejection reason differs: " + std::string(error.what()));
            failed = true;
        }
        require(failed, "self-test expected a specific contract rejection");
        ++count;
    };
    auto value = test_input(true); value["chunks"].erase(31); rejected(value);
    value = test_input(true); value["chunks"].push_back(value["chunks"].back()); rejected(value);
    value = good; value["chunks"][0]["input_ids"].erase(7); rejected(value);
    value = good; value["chunks"][0]["raw_input_ids"].erase(7); rejected(value);
    value = good; value["chunks"][1]["index"] = 0; rejected(value);
    value = good; value["chunks"][0]["input_ids"][2] = 8; rejected(value);
    value = good; value["chunks"][0]["input_ids"][2] = -1; rejected(value);
    value = good; value["chunks"][0]["input_ids"][2] = true; rejected(value);
    value = good; value["chunks"][0]["score_positions"][1] = 4; rejected(value);
    value = good; value["chunks"][0]["target_ids"][0] = 0; rejected(value);
    value = good; value["chunks"][0]["score_positions"].erase(2); rejected(value);
    value = good; value["comparison_profile"]["execution"] = "serving"; rejected(value);
    value = good; value["comparison_profile"]["n_batch"] = 4; rejected(value);
    value = good; value["comparison_profile"]["flash_attention"] = true; rejected(value);
    value = good; value["bos"]["policy"] = "guess"; rejected(value);
    value = good; value["bos"]["policy"] = "replace_first"; rejected(value);
    value = good; value["vocabulary"]["sha256"] = "pending"; rejected(value);
    value = good; value["comparison_profile"]["score_end"] = 8; rejected(value);
    value = good; value["chunks"][0]["input_ids_sha256"] = std::string(64, '1'); rejected(value);
    value = good; value["chunks"][0]["score_identity_sha256"] = std::string(64, '1'); rejected(value);
    value = good; value["comparison_profile"]["lut"] = "false"; rejected(value);
    auto product = good;
    product["comparison_profile"].update({{"profile_id", "text4096x32-product-hardware-sage-fullattn-v1"},
        {"kv_type", "f16"}, {"lut", true}, {"bf16_pipeline", true}, {"sage", true},
        {"expected_kv_types", {{"k", "q8_0"}, {"v", "f16"}}}, {"sage_kv_policy", "default_auto"},
        {"sage_group", 64}, {"sage_f16_kv", false}, {"sage_fused_prefill", false},
        {"lut_sfu", true}, {"lut_sfu_tanh", true}, {"lut_div_high_precision", true},
        {"gdn_step_bf16", true}, {"bf16_fma", false}, {"tf32", false}, {"cuda_graphs", false},
        {"a16w4", false}, {"psum_bits", nullptr}});
    product["reference_execution_profile"] = reex_eval::hf_reference_execution_profile();
    validate_input(product); ++count;
    for (const auto * key : {"lut", "lut_sfu", "lut_sfu_tanh", "lut_div_high_precision", "bf16_pipeline", "gdn_step_bf16", "sage"}) {
        value = product; value["comparison_profile"][key] = false; rejected(value);
    }
    for (const auto * key : {"bf16_fma", "sage_f16_kv", "sage_fused_prefill", "tf32", "cuda_graphs", "a16w4"}) {
        value = product; value["comparison_profile"][key] = true; rejected(value);
    }
    value = product; value["comparison_profile"]["kv_type"] = "bf16"; rejected(value);
    value = product; value["comparison_profile"]["expected_kv_types"]["k"] = "bf16"; rejected(value);
    value = product; value["comparison_profile"]["sage_group"] = 32; rejected(value);
    value = product; value["comparison_profile"]["sage_group"] = 64.0; rejected(value);
    value = product; value["comparison_profile"]["sage_kv_policy"] = "keep_f16"; rejected(value);
    value = product; value["reference_execution_profile"]["sage"] = true; rejected(value);
    value = product; value.erase("reference_execution_profile"); rejected(value);
    value = product; value["comparison_profile"]["profile_id"] = "unknown-product"; rejected(value);
    auto graph = product;
    graph["comparison_profile"]["profile_id"] = "text4096x32-product-hardware-sage-fullattn-bf16graph-v2";
    graph["comparison_profile"]["text_graph_bf16_policy"] = "glmasr-graph-boundary-v1";
    validate_input(graph); ++count;
    value = graph; value["comparison_profile"].erase("text_graph_bf16_policy"); rejected(value);
    value = graph; value["comparison_profile"]["text_graph_bf16_policy"] = true; rejected(value);
    value = graph; value["comparison_profile"]["text_graph_bf16_policy"] = "unknown"; rejected(value);
    auto lut_graph = graph;
    lut_graph["comparison_profile"]["profile_id"] = "text4096x32-product-hardware-sage-fullattn-lutgraph-v3";
    const auto lut_fields = reex_eval::lut_graph_policy_fields();
    lut_graph["comparison_profile"].update(lut_fields);
    validate_input(lut_graph); ++count;
    for (const auto & item : lut_fields.items()) {
        value = lut_graph; value["comparison_profile"].erase(item.key()); rejected(value);
        value = lut_graph; value["comparison_profile"][item.key()] = 0; rejected(value);
    }
    for (const char * id : {"audio-serving-product-hardware-sage-fullattn-v1",
                           "audio-serving-product-hardware-sage-fullattn-bf16graph-v2",
                           "audio-serving-product-hardware-sage-fullattn-lutgraph-v3"}) {
        for (bool sage : {false, true}) {
            value = good;
            value["comparison_profile"]["profile_id"] = id;
            value["comparison_profile"]["sage"] = sage;
            if (reex_eval::bf16_graph_profile(value["comparison_profile"])) {
                value["comparison_profile"]["text_graph_bf16_policy"] = "glmasr-graph-boundary-v1";
            }
            rejected(value, "audio product profile is not valid for text logits");
        }
    }
    value = good; value["comparison_profile"]["profile_id"] = "audio-serving-product-hardware-custom-text";
    validate_input(value); ++count;
    value = good; value["comparison_profile"]["profile_id"] = true; rejected(value, "profile_id is required");
    value = product; value["comparison_profile"]["text_graph_bf16_policy"] = "glmasr-graph-boundary-v1"; rejected(value);
    const std::string duplicate = "{\"a\":1,\"a\":2}";
    bool duplicate_failed = false;
    try { parse_json(std::vector<uint8_t>(duplicate.begin(), duplicate.end())); } catch (const std::exception &) { duplicate_failed = true; }
    require(duplicate_failed, "duplicate JSON keys must fail");
    ++count;
    std::cout << json({{"mode", "no_model_contract_selftest"}, {"checks", count}, {"status", "passed"}}).dump() << '\n';
}

struct options {
    fs::path model;
    fs::path input;
    fs::path output;
    std::string model_sha;
    std::string input_sha;
    std::string profile_id;
    int gpu_layers = 99;
    bool validate_only = false;
    bool inspect_vocabulary = false;
    bool selftest = false;
};

options parse_options(int argc, char ** argv) {
    options opt;
    for (int index = 1; index < argc; ++index) {
        const std::string arg = argv[index];
        if (arg == "--self-test") { opt.selftest = true; }
        else if (arg == "--validate-input") { opt.validate_only = true; }
        else if (arg == "--inspect-vocabulary") { opt.inspect_vocabulary = true; }
        else if (arg == "--help") {
            std::cout << "llama-text-logits --model GGUF --model-sha256 SHA --input-manifest JSON --input-sha256 SHA --profile-id ID --output-dir NEW [--gpu-layers N]\n"
                "--validate-input reads and validates only the frozen manifest; --self-test loads no backend/model.\n"
                "--inspect-vocabulary --model GGUF --model-sha256 SHA --output-dir NEW loads vocabulary only.\n";
            std::exit(0);
        } else {
            require(index + 1 < argc, "option needs a value: " + arg);
            const std::string value = argv[++index];
            if (arg == "--model") { opt.model = value; }
            else if (arg == "--model-sha256") { opt.model_sha = digest(json(value), "model SHA256"); }
            else if (arg == "--input-manifest") { opt.input = value; }
            else if (arg == "--input-sha256") { opt.input_sha = digest(json(value), "input SHA256"); }
            else if (arg == "--output-dir") { opt.output = value; }
            else if (arg == "--profile-id") { opt.profile_id = value; }
            else if (arg == "--gpu-layers") {
                size_t used = 0;
                opt.gpu_layers = std::stoi(value, &used);
                require(used == value.size() && opt.gpu_layers >= 0, "invalid gpu-layers");
            } else { require(false, "unknown option " + arg); }
        }
    }
    if (opt.selftest) {
        require(argc == 2, "--self-test cannot be combined with execution options");
        return opt;
    }
    require(!opt.validate_only || !opt.inspect_vocabulary, "validation and vocabulary inspection are separate modes");
    if (!opt.inspect_vocabulary) {
        require(!opt.input.empty() && !opt.input_sha.empty(), "input manifest and its expected SHA256 are required");
    }
    if (!opt.validate_only) {
        require(!opt.model.empty() && !opt.model_sha.empty() && !opt.output.empty(), "model, expected SHA256 and new output directory are required");
    }
    if (!opt.validate_only && !opt.inspect_vocabulary) {
        require(!opt.profile_id.empty(), "explicit profile-id is required");
    }
    return opt;
}

json vocabulary_record(const llama_vocab * vocab, json & tokens) {
    tokens = json::array();
    for (int index = 0; index < llama_vocab_n_tokens(vocab); ++index) {
        const char * token = llama_vocab_get_text(vocab, index);
        require(token != nullptr, "vocabulary contains a missing token string");
        tokens.push_back(token);
    }
    const std::string canonical = tokens.dump(-1, ' ', false, json::error_handler_t::strict);
    return {{"size", llama_vocab_n_tokens(vocab)}, {"sha256", hash_sha256_hex(canonical.data(), canonical.size())},
        {"algorithm", "sha256-json-utf8-token-id-order-v1"}};
}

ggml_type kv_type(const std::string & name) {
    if (name == "bf16") { return GGML_TYPE_BF16; }
    if (name == "f16") { return GGML_TYPE_F16; }
    if (name == "f32") { return GGML_TYPE_F32; }
    throw std::runtime_error("unsupported KV type");
}

json runtime_environment() {
    json result = json::object();
    for (const char * name : {"CUDA_VISIBLE_DEVICES", "NVIDIA_TF32_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG", "GGML_CUDA_DISABLE_GRAPHS",
            "GGML_BACKEND_PATH", "LLAMA_REEX_SAGE_A8W8", "LLAMA_REEX_SAGE_GROUP", "LLAMA_REEX_SAGE_F16_KV",
            "LLAMA_REEX_SAGE_FUSED_PREFILL", "LLAMA_REEX_SAGE_TC", "LLAMA_REEX_SAGE_TRACE",
            "LLAMA_REEX_SAGE_VISION", "LLAMA_REEX_A16W4G64", "REEX_Q64_PSUM_BITS"}) {
        const char * value = std::getenv(name);
        result[name] = value ? json(value) : json(nullptr);
    }
    return result;
}

json build_profile() {
    return {{"lut",
#ifdef REEX_TEXT_LOGITS_BUILD_LUT
        true
#else
        false
#endif
    }, {"bf16_pipeline",
#ifdef REEX_TEXT_LOGITS_BUILD_BF16_PIPELINE
        true
#else
        false
#endif
    }};
}

void check_build_profile(const json & profile) {
    const auto built = build_profile();
    for (const char * field : {"lut", "bf16_pipeline"}) {
        require(profile.at(field).is_boolean() && profile.at(field) == built.at(field), std::string(field) + " profile differs from this build");
    }
    const bool product = product_profile(profile);
    require(profile.at("sage").is_boolean() && profile.at("sage").get<bool>() == product,
            "Sage selection differs from the explicit profile");
    const char * sage = std::getenv("LLAMA_REEX_SAGE_A8W8");
    require(sage && std::string(sage) == (product ? "1" : "0"),
            "Sage runtime requires an explicit value matching the profile");
    const char * a16 = std::getenv("LLAMA_REEX_A16W4G64");
    require(a16 && std::string(a16) == "0", "MMVQ profile requires explicit LLAMA_REEX_A16W4G64=0");
    const char * psum = std::getenv("REEX_Q64_PSUM_BITS");
    require(!psum || !*psum, "this untruncated profile requires REEX_Q64_PSUM_BITS unset");
    if (product) {
        reex_eval::check_product_build(profile);
        const auto environment = runtime_environment();
        require(environment.at("NVIDIA_TF32_OVERRIDE") == "0" && environment.at("GGML_CUDA_DISABLE_GRAPHS") == "1",
                "product profile requires TF32/CUDA graphs OFF");
        require(environment.at("LLAMA_REEX_SAGE_GROUP") == "64" && environment.at("LLAMA_REEX_SAGE_VISION") == "0",
                "product profile requires Sage group64 and vision Sage OFF");
        for (const auto * key : {"LLAMA_REEX_SAGE_F16_KV", "LLAMA_REEX_SAGE_FUSED_PREFILL"}) {
            require(environment.at(key).is_null() || environment.at(key) == "0",
                    "product Sage default KV/full-attention policy differs: " + std::string(key));
        }
        require(environment.at("LLAMA_REEX_SAGE_TC").is_null() || environment.at("LLAMA_REEX_SAGE_TC") == "1",
                "product Sage requires default tensor-core capability");
    }
}

struct sage_capture {
    reex_eval::sage_observations observations;
    reex_eval::bf16_graph_observations bf16;
    std::string phase;
    std::string error;
};

bool observe_sage_graph(ggml_tensor * tensor, bool ask, void * opaque) {
    auto & state = *static_cast<sage_capture *>(opaque);
    try {
        if (ask) {
            state.observations.observe(tensor, state.phase);
        }
        return state.bf16.observe(tensor, ask);
    } catch (const std::exception & error) {
        state.error = error.what();
    }
    return false;
}

json save_logits(const fs::path & path, llama_context * context, const protocol & layout) {
    require(!fs::exists(path), "refusing to overwrite logits");
    std::ofstream output(path, std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    for (int position = layout.score_begin; position < layout.score_end; ++position) {
        const float * row = llama_get_logits_ith(context, position);
        require(row, "missing original F32 logits at scored position");
        require(std::all_of(row, row + layout.vocab, [](float value) { return std::isfinite(value); }),
            "NaN/Inf in scored raw logits; no row may be skipped");
        output.write(reinterpret_cast<const char *>(row), static_cast<std::streamsize>(layout.vocab) * sizeof(float));
    }
    output.close();
    auto result = file_reference(path);
    result["path"] = path.filename().string();
    result["dtype"] = "float32-le";
    result["shape"] = {layout.score_end - layout.score_begin, layout.vocab};
    result["layout"] = "row-major";
    return result;
}

void execute(const options & opt, const json & input, const protocol & layout) {
    const uint16_t endian = 1;
    require(*reinterpret_cast<const uint8_t *>(&endian) == 1 && sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
        "raw F32 output requires IEEE754 little-endian float32 host");
    require(!fs::exists(opt.output) && fs::create_directory(opt.output), "output directory must be new");
    if (!opt.inspect_vocabulary) { check_build_profile(input.at("comparison_profile")); }
    require(file_sha(opt.model) == opt.model_sha, "model file SHA256 differs");
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = opt.inspect_vocabulary ? 0 : opt.gpu_layers;
    mparams.vocab_only = opt.inspect_vocabulary;
    mparams.load_mtp = false;
    llama_backend_init();
    using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
    model_ptr model(llama_model_load_from_file(opt.model.c_str(), mparams), llama_model_free);
    require(static_cast<bool>(model), "model loading failed");
    const auto * vocab = llama_model_get_vocab(model.get());
    json tokens;
    const auto actual_vocab = vocabulary_record(vocab, tokens);
    const json actual_bos {{"token_id", llama_vocab_bos(vocab)}, {"add_bos", llama_vocab_get_add_bos(vocab)}};
    if (opt.inspect_vocabulary) {
        write_json(opt.output / "vocabulary.json", {{"schema", "reex.text-logits.vocabulary.v1"}, {"vocabulary", actual_vocab},
            {"bos", actual_bos}, {"model", file_reference(opt.model)}, {"tokens", tokens}, {"n_ctx_train", llama_model_n_ctx_train(model.get())}});
        return;
    }
    require(input.at("vocabulary") == actual_vocab, "actual token-ID vocabulary order/digest differs");
    require(input.at("bos").at("token_id") == actual_bos.at("token_id") && input.at("bos").at("add_bos") == actual_bos.at("add_bos"),
        "actual model BOS metadata differs");
    require(layout.context <= llama_model_n_ctx_train(model.get()), "context exceeds model training capacity");
    const auto & profile = input.at("comparison_profile");
    require(profile.at("profile_id") == opt.profile_id, "requested profile-id differs from frozen input");
    auto cparams = llama_context_default_params();
    sage_capture sage;
    sage.observations.enabled = product_profile(profile);
    sage.bf16.enabled = reex_eval::bf16_graph_profile(profile);
    if (sage.observations.enabled) {
        sage.observations.expected_cache_types = profile.at("expected_kv_types");
        cparams.cb_eval = observe_sage_graph;
        cparams.cb_eval_user_data = &sage;
    }
    cparams.n_ctx = layout.context;
    cparams.n_batch = profile.at("n_batch").get<int>();
    cparams.n_ubatch = profile.at("n_ubatch").get<int>();
    cparams.n_seq_max = 1;
    cparams.n_threads = profile.at("threads").get<int>();
    cparams.n_threads_batch = cparams.n_threads;
    cparams.type_k = kv_type(profile.at("kv_type").get<std::string>());
    cparams.type_v = cparams.type_k;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.no_perf = false;
    using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;
    context_ptr context(llama_init_from_model(model.get(), cparams), llama_free);
    require(static_cast<bool>(context), "context initialization failed");
    require(llama_n_ctx(context.get()) == static_cast<uint32_t>(layout.context) && llama_n_batch(context.get()) == cparams.n_batch &&
        llama_n_ubatch(context.get()) == cparams.n_ubatch, "actual context/batch capacities differ from the frozen profile");
    json output {{"schema", "reex.text-logits-f32-output.v1"}, {"status", "INCOMPLETE"},
        {"dataset", {{"path", opt.input.string()}, {"sha256", opt.input_sha}}}, {"vocabulary", actual_vocab},
        {"bos", input.at("bos")}, {"comparison_profile", profile}, {"model", file_reference(opt.model)},
        {"producer", {{"engine", "llama.cpp"}, {"tool", "llama-text-logits"}, {"mode", "teacher_forced_bulk_raw_logits"},
            {"no_sampler", true}, {"runtime_environment", runtime_environment()}, {"build_profile", build_profile()},
            {"n_gpu_layers_requested", opt.gpu_layers}, {"actual_context_length", llama_n_ctx(context.get())},
            {"actual_n_batch", llama_n_batch(context.get())}, {"actual_n_ubatch", llama_n_ubatch(context.get())},
            {"kv_type_k_requested", ggml_type_name(cparams.type_k)}, {"kv_type_v_requested", ggml_type_name(cparams.type_v)},
            {"kv_actual_evidence", "native initialization log reports allocated K/V types"},
            {"all_context_logits_requested", true}, {"kv_reset_each_chunk", true}, {"position_start_each_chunk", 0}}},
        {"chunks", json::array()}};
    if (product_profile(profile)) {
        output["reference_execution_profile"] = input.at("reference_execution_profile");
        output["producer"]["native_build_profile"] = reex_eval::build_profile(&profile);
        output["producer"]["expected_kv_types"] = profile.at("expected_kv_types");
        output["producer"]["sage_kv_policy"] = profile.at("sage_kv_policy");
    }
    if (sage.bf16.enabled) {
        output["producer"]["text_graph_bf16_policy"] = profile.at("text_graph_bf16_policy");
    }
    for (int index = 0; index < layout.count; ++index) {
        const auto & chunk = input.at("chunks").at(index);
        llama_memory_clear(llama_get_memory(context.get()), true);
        if (sage.observations.enabled) {
            sage.observations = reex_eval::sage_observations();
            sage.observations.enabled = true;
            sage.observations.expected_cache_types = profile.at("expected_kv_types");
            sage.phase = "chunk-" + std::to_string(index);
            sage.error.clear();
        }
        if (sage.bf16.enabled) {
            sage.bf16 = reex_eval::bf16_graph_observations();
            sage.bf16.enabled = true;
        }
        common_batch batch(context.get());
        for (int position = 0; position < layout.context; ++position) {
            batch.add(chunk.at("input_ids").at(position).get<llama_token>(), position, 0, true);
        }
        const auto started = std::chrono::steady_clock::now();
        require(llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "bulk decoder failed at chunk " + std::to_string(index));
        if (sage.observations.enabled) { llama_synchronize(context.get()); }
        require(sage.error.empty(), "Sage graph observation failed: " + sage.error);
        const double milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        char name[64];
        std::snprintf(name, sizeof(name), "chunk-%02d.f32", index);
        json record = chunk;
        record["logits"] = save_logits(opt.output / name, context.get(), layout);
        record["bulk_decode_ms"] = milliseconds;
        if (sage.observations.enabled) {
            record["sage_graph_observations"] = sage.observations.record(llama_model_n_layer(model.get()));
        }
        if (sage.bf16.enabled) {
            record["text_bf16_graph_observations"] = sage.bf16.complete(llama_model_n_layer(model.get()));
        }
        output["chunks"].push_back(record);
        write_json(opt.output / (std::string(name) + ".json"), record);
        std::cerr << "TEXT_LOGITS chunk=" << index << " rows=" << layout.score_end - layout.score_begin
            << " vocab=" << layout.vocab << " bulk_ms=" << milliseconds << '\n';
    }
    require(output["chunks"].size() == static_cast<size_t>(layout.count), "all chunks must complete");
    require(file_sha(opt.model) == opt.model_sha && file_sha(opt.input) == opt.input_sha, "frozen model/input changed during execution");
    output["status"] = layout.formal ? "COMPLETE_MEASUREMENT_NOT_QUALITY_ACCEPTANCE" : "COMPLETE_PROTOCOL_TEST_NOT_FORMAL_MEASUREMENT";
    output["input_window_positions"] = static_cast<uint64_t>(layout.count) * layout.context;
    output["scored_positions"] = static_cast<uint64_t>(layout.count) * (layout.score_end - layout.score_begin);
    write_json(opt.output / "manifest.json", output);
    llama_perf_context_print(context.get());
}

} // namespace

int main(int argc, char ** argv) {
    try {
        const auto opt = parse_options(argc, argv);
        if (opt.selftest) {
            self_test();
            return 0;
        }
        json input;
        protocol layout {};
        if (!opt.inspect_vocabulary) {
            const auto bytes = read_bytes(opt.input);
            require(hash_sha256_hex(bytes.data(), bytes.size()) == opt.input_sha, "input manifest SHA256 differs");
            input = parse_json(bytes);
            layout = validate_input(input);
            if (opt.validate_only) {
                std::cout << json({{"status", "valid_without_loading_model"}, {"mode", input.at("mode")},
                    {"context_length", layout.context}, {"chunk_count", layout.count},
                    {"scored_positions", static_cast<uint64_t>(layout.count) * (layout.score_end - layout.score_begin)}}).dump() << '\n';
                return 0;
            }
        }
        execute(opt, input, layout);
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
