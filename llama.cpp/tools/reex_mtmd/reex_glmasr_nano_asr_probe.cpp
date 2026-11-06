#include "reex_glmasr_nano_cli.h"
#include "reex_glmasr_nano_prompt.h"
// === REEX BEGIN: explicit formal-input permit, checked before any backend or model ===
#include "reex_acceptance_permit.h"
// === REEX END ===

#include "../mtmd/mtmd.h"
#include "../mtmd/mtmd-helper.h"
#include "../../common/chat.h"
#include "../../common/unicode.h"
#include "../../vendor/nlohmann/json.hpp"
#include "ggml-backend.h"
#include "hash/hash.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;

namespace {

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;
using mtmd_ptr = std::unique_ptr<mtmd_context, decltype(&mtmd_free)>;
using bitmap_ptr = std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)>;
using chunks_ptr = std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)>;
using sampler_ptr = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;
using time_point = std::chrono::steady_clock::time_point;

constexpr size_t training_context = 8192;
constexpr size_t generation_limit = 500;
constexpr size_t retained_sample_limit = 21 * 480000;

std::string trim_whitespace(const std::string & value);
bool is_empty_pruned_output(const ggml_tensor * tensor);

void require(bool condition, const std::string & reason) {
    if (!condition) {
        throw std::runtime_error(reason);
    }
}

double elapsed_ms(time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

std::vector<uint8_t> read_bytes(const fs::path & path, size_t limit) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    require(static_cast<bool>(input), "cannot open " + path.string());
    const auto size = static_cast<std::streamoff>(input.tellg());
    require(size >= 0 && static_cast<uint64_t>(size) <= limit, "file exceeds byte limit: " + path.string());
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    input.seekg(0);
    if (!bytes.empty()) {
        input.read(reinterpret_cast<char *>(bytes.data()), size);
    }
    require(static_cast<bool>(input), "short file read: " + path.string());
    return bytes;
}

json read_json(const fs::path & path) {
    const auto bytes = read_bytes(path, 64 * 1024 * 1024);
    return json::parse(bytes.begin(), bytes.end());
}

void write_json(const fs::path & path, const json & value) {
    require(!fs::exists(path), "refusing to overwrite " + path.string());
    std::ofstream output(path);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << value.dump(2) << '\n';
}

json write_f32(const fs::path & path, const std::vector<float> & values, const json & shape) {
    require(!fs::exists(path), "refusing to overwrite " + path.string());
    std::ofstream output(path, std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    return {{"path", path.filename().string()}, {"shape", shape}, {"dtype", "float32"},
            {"layout", "row-major"}, {"bytes", values.size() * sizeof(float)},
            {"sha256", hash_sha256_hex(values.data(), values.size() * sizeof(float))}};
}

bool is_eog(llama_token token) {
    return token == 59246 || token == 59253 || token == 59255;
}

size_t token_budget(size_t positions, size_t context, size_t configured_limit) {
    require(context > 0 && context <= training_context, "common context must be in [1,8192]");
    require(configured_limit > 0 && configured_limit <= generation_limit, "max_new_tokens must be in [1,500]");
    require(positions < context, "prompt leaves no generation capacity in common context");
    return std::min(configured_limit, context - positions);
}

void check_digest(const std::string & value, const std::string & field) {
    require(value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos,
            "invalid SHA256 field: " + field);
}

void check_selection(const json & specification) {
    const std::string mode = specification.at("mode").get<std::string>();
    require(mode == "dev" || mode == "probe", "this M4 development tool forbids holdout/test mode");
    require(specification.contains("samples") && specification.at("samples").is_array() &&
            !specification.at("samples").empty(), "manifest requires a nonempty samples array");
    std::set<std::string> ids;
    for (const auto & sample : specification.at("samples")) {
        const std::string id = sample.at("id").get<std::string>();
        require(!id.empty() && id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.") ==
                std::string::npos && id != "." && id != "..", "sample IDs must be filesystem-safe ASCII");
        require(ids.insert(id).second, "duplicate sample ID: " + id);
        const std::string split = sample.at("split").get<std::string>();
        const bool dev = split == "dev" || split == "development" || split == "dev-clean";
        const bool probe = split == "probe" || split == "development-probe";
        require((mode == "dev" && dev) || (mode == "probe" && probe),
                "sample split is not permitted in the explicit development/probe selection: " + id);
        require(!sample.value("holdout", false), "holdout flag is forbidden: " + id);
        if (sample.contains("data_identity")) {
            const auto & identity = sample.at("data_identity");
            require(identity.is_object(), "data_identity must be an object: " + id);
            if (identity.contains("split")) {
                require(identity.at("split") == sample.at("split"), "serialized split identity mismatch: " + id);
            }
            require(!identity.value("holdout", false), "holdout identity is forbidden: " + id);
            if (identity.contains("sample")) {
                const auto & frozen = identity.at("sample");
                require(frozen.is_object() && frozen.at("id") == sample.at("id") &&
                        frozen.at("split") == sample.at("split"), "frozen sample identity/split mismatch: " + id);
                require(!frozen.value("holdout", false), "frozen holdout identity is forbidden: " + id);
                if (frozen.contains("source") && frozen.at("source").contains("official_split")) {
                    const std::string official = frozen.at("source").at("official_split").get<std::string>();
                    require((mode == "dev" && (official == "dev" || official == "dev-clean")) ||
                            (mode == "probe" && (official == "probe" || official == "development-probe")),
                            "frozen source official split is forbidden for this selection: " + id);
                }
            }
        }
        require(sample.at("sampling_rate").get<int>() == 16000 && sample.at("channels").get<int>() == 1,
                "canonical input must be mono 16 kHz: " + id);
        require(sample.at("samples").get<size_t>() > 0, "empty canonical input: " + id);
        require(sample.contains("pcm_f32") && sample.at("pcm_f32").is_string(), "canonical PCM path required: " + id);
        check_digest(sample.at("pcm_sha256").get<std::string>(), "pcm_sha256");
        if (sample.contains("audio_file")) {
            require(sample.at("audio_file").is_string(), "audio_file must be a path string: " + id);
            check_digest(sample.at("audio_sha256").get<std::string>(), "audio_sha256");
        }
    }
}

void self_test() {
    size_t count = 0;
    auto check = [&](bool value) { require(value, "ASR contract self-test failed"); ++count; };
    auto rejected = [&](const auto & action) {
        bool result = false;
        try { action(); } catch (const std::exception &) { result = true; }
        check(result);
    };
    check(token_budget(100, 8192, 500) == 500);
    check(token_budget(7890, 8192, 500) == 302);
    check(token_budget(8191, 8192, 500) == 1);
    check(token_budget(100, 256, 20) == 20);
    rejected([&] { token_budget(8192, 8192, 500); });
    rejected([&] { token_budget(8193, 8192, 500); });
    rejected([&] { token_budget(1, 16384, 500); });
    rejected([&] { token_budget(1, 8192, 501); });
    rejected([&] { token_budget(1, 8192, 0); });
    for (llama_token token : {59246, 59253, 59255}) { check(is_eog(token)); }
    for (llama_token token : {59254, 59260, 59261, 59262}) { check(!is_eog(token)); }
    json sample {{"id", "sample"}, {"split", "development"}, {"sampling_rate", 16000}, {"channels", 1},
                 {"samples", 1}, {"pcm_f32", "sample.f32"}, {"pcm_sha256", std::string(64, '0')}};
    json manifest {{"mode", "dev"}, {"samples", json::array({sample})}};
    check_selection(manifest); ++count;
    for (const auto & split : {"holdout", "test", "test-clean", "probe"}) {
        json bad = manifest; bad["samples"][0]["split"] = split;
        rejected([&] { check_selection(bad); });
    }
    json bad = manifest; bad["mode"] = "holdout";
    rejected([&] { check_selection(bad); });
    bad = manifest; bad["samples"].push_back(sample);
    rejected([&] { check_selection(bad); });
    bad = manifest; bad["samples"][0]["holdout"] = true;
    rejected([&] { check_selection(bad); });
    bad = manifest; bad["samples"][0]["data_identity"] = {{"split", "holdout"}};
    rejected([&] { check_selection(bad); });
    bad = manifest; bad["samples"][0].erase("pcm_sha256");
    rejected([&] { check_selection(bad); });
    bad = manifest; bad["samples"][0]["data_identity"]["sample"] = {{"id", "sample"}, {"split", "holdout"}};
    rejected([&] { check_selection(bad); });
    bad = manifest; bad["samples"][0]["data_identity"]["sample"] =
        {{"id", "sample"}, {"split", "development"}, {"source", {{"official_split", "test"}}}};
    rejected([&] { check_selection(bad); });
    check(trim_whitespace(" \ttext\r\n") == "text");
    check(trim_whitespace("\xc2\xa0text\xe3\x80\x80") == "text");
    check(trim_whitespace("\xc2\xa0\xe3\x80\x80").empty());
    check(trim_whitespace("a b") == "a b");
    ggml_tensor pruned {};
    std::strcpy(pruned.name, "l_out-27");
    pruned.type = GGML_TYPE_F32;
    pruned.ne[0] = 2048; pruned.ne[1] = 0; pruned.ne[2] = 1; pruned.ne[3] = 1;
    check(is_empty_pruned_output(&pruned));
    std::strcpy(pruned.name, "result_norm");
    check(is_empty_pruned_output(&pruned));
    std::strcpy(pruned.name, "l_out-0");
    check(!is_empty_pruned_output(&pruned));
    std::strcpy(pruned.name, "l_out-27"); pruned.ne[1] = 1;
    check(!is_empty_pruned_output(&pruned));
    pruned.ne[1] = 0; pruned.ne[2] = 2;
    check(!is_empty_pruned_output(&pruned));
    std::cout << "ASR contract self-tests=" << count << " failures=0\n";
}

fs::path resolve(const fs::path & root, const std::string & value) {
    const fs::path path(value);
    return path.is_absolute() ? path : root / path;
}

std::string trim_whitespace(const std::string & value) {
    size_t begin = value.size(), end = 0;
    for (size_t offset = 0; offset < value.size();) {
        const auto parsed = common_parse_utf8_codepoint(value, offset);
        require(parsed.status == utf8_parse_result::SUCCESS, "invalid UTF8 after output decoding");
        const uint32_t cp = parsed.codepoint;
        const bool whitespace = (cp >= 0x09 && cp <= 0x0d) || (cp >= 0x1c && cp <= 0x20) ||
            cp == 0x85 || cp == 0xa0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200a) ||
            cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000;
        if (!whitespace) {
            begin = std::min(begin, offset);
            end = offset + parsed.bytes_consumed;
        }
        offset += parsed.bytes_consumed;
    }
    return begin < end ? value.substr(begin, end - begin) : "";
}

json runtime_environment() {
    json result = json::object();
    for (const auto * name : {"NVIDIA_TF32_OVERRIDE", "CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG",
            "LLAMA_REEX_SAGE_A8W8", "LLAMA_REEX_SAGE_VISION", "LLAMA_REEX_SAGE_FUSED_PREFILL",
            "LLAMA_REEX_SAGE_TC", "LLAMA_REEX_A16W4G64", "REEX_Q64_PSUM_BITS"}) {
        const char * value = std::getenv(name);
        result[name] = value ? json(value) : json(nullptr);
    }
    return result;
}

std::string detokenize(const llama_vocab * vocab, const std::vector<llama_token> & tokens, bool special) {
    if (tokens.empty()) { return ""; }
    std::vector<char> buffer(tokens.size() * 16 + 256);
    int32_t size = llama_detokenize(vocab, tokens.data(), static_cast<int32_t>(tokens.size()),
                                 buffer.data(), static_cast<int32_t>(buffer.size()), !special, special);
    if (size < 0) {
        buffer.resize(static_cast<size_t>(-size));
        size = llama_detokenize(vocab, tokens.data(), static_cast<int32_t>(tokens.size()),
                               buffer.data(), static_cast<int32_t>(buffer.size()), !special, special);
    }
    require(size >= 0, "cannot detokenize generated tokens");
    const std::string value(buffer.data(), static_cast<size_t>(size));
    // Token budgets can end between byte-fallback pieces; preserve IDs and emit valid UTF8 replacement text.
    return json::parse(json(value).dump(-1, ' ', false, json::error_handler_t::replace)).get<std::string>();
}

json memory_snapshot() {
    struct rusage usage {};
    require(getrusage(RUSAGE_SELF, &usage) == 0, "getrusage failed");
    json result {{"process_lifetime_peak_ram_bytes", static_cast<uint64_t>(usage.ru_maxrss) * 1024},
                 {"gpu_memory_snapshots", json::array()}};
    for (size_t index = 0; index < ggml_backend_dev_count(); ++index) {
        auto device = ggml_backend_dev_get(index);
        if (ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
        size_t available = 0, total = 0;
        ggml_backend_dev_memory(device, &available, &total);
        result["gpu_memory_snapshots"].push_back({{"device", ggml_backend_dev_name(device)},
            {"total_bytes", total}, {"free_bytes", available}, {"device_used_bytes", total - available},
            {"scope", "device-wide instantaneous snapshot; not a process peak"}});
    }
    return result;
}

struct options {
    size_t n_ctx = 8192;
    size_t max_new_tokens = 500;
    uint32_t n_batch = 512;
    uint32_t n_ubatch = 512;
    int threads = 4;
    ggml_type kv_type = GGML_TYPE_F16;
    fs::path teacher_reference;
    bool teacher_only = false;
    bool file_input = true;
    std::string group = "structure";
    fs::path acceptance_permit;
    bool check_acceptance_permit = false;
    bool check_acceptance_backends = false;
};

struct capture_state {
    fs::path directory;
    std::string phase;
    size_t next_input_position = 0;
    size_t active_batch_start = 0;
    size_t active_batch_rows = 0;
    json records = json::array();
    json observed = json::array();
    std::string error;
};

bool is_embedding_source(const ggml_tensor * tensor) {
    return std::strcmp(tensor->name, "norm-0") == 0 && tensor->op == GGML_OP_RMS_NORM && tensor->src[0] &&
        (std::strcmp(tensor->src[0]->name, "embd") == 0 || std::strstr(tensor->src[0]->name, "#embd#") != nullptr);
}

json tensor_descriptor(const ggml_tensor * tensor) {
    if (!tensor) { return nullptr; }
    return {{"name", tensor->name}, {"op", ggml_op_name(tensor->op)}, {"dtype", ggml_type_name(tensor->type)},
        {"ne", {tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]}},
        {"nb", {tensor->nb[0], tensor->nb[1], tensor->nb[2], tensor->nb[3]}},
        {"nbytes", ggml_nbytes(tensor)}};
}

bool is_empty_pruned_output(const ggml_tensor * tensor) {
    return (std::strcmp(tensor->name, "l_out-27") == 0 || std::strcmp(tensor->name, "result_norm") == 0) &&
        (tensor->type == GGML_TYPE_F32 || tensor->type == GGML_TYPE_F16 || tensor->type == GGML_TYPE_BF16) &&
        tensor->ne[0] > 0 && tensor->ne[1] == 0 && tensor->ne[2] == 1 && tensor->ne[3] == 1;
}

std::vector<float> tensor_f32(const ggml_tensor * tensor) {
    require(tensor->ne[2] == 1 && tensor->ne[3] == 1 && tensor->ne[0] > 0 && tensor->ne[1] > 0,
            "unsupported checkpoint dimensions");
    require(tensor->type == GGML_TYPE_F32 || tensor->type == GGML_TYPE_F16 || tensor->type == GGML_TYPE_BF16,
            "unsupported checkpoint dtype");
    std::vector<uint8_t> bytes(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
    std::vector<float> values;
    values.reserve(static_cast<size_t>(tensor->ne[0] * tensor->ne[1]));
    for (int64_t row = 0; row < tensor->ne[1]; ++row) {
        for (int64_t column = 0; column < tensor->ne[0]; ++column) {
            const auto * source = bytes.data() + row * tensor->nb[1] + column * tensor->nb[0];
            float value;
            if (tensor->type == GGML_TYPE_F32) { std::memcpy(&value, source, sizeof(float)); }
            else if (tensor->type == GGML_TYPE_F16) {
                ggml_fp16_t half; std::memcpy(&half, source, sizeof(half)); value = ggml_fp16_to_fp32(half);
            } else {
                ggml_bf16_t half; std::memcpy(&half, source, sizeof(half)); value = ggml_bf16_to_fp32(half);
            }
            require(std::isfinite(value), "nonfinite decoder checkpoint");
            values.push_back(value);
        }
    }
    return values;
}

bool capture_checkpoint(ggml_tensor * tensor, bool ask, void * opaque) {
    auto & state = *static_cast<capture_state *>(opaque);
    const bool embedding = is_embedding_source(tensor);
    const bool selected = embedding || std::strcmp(tensor->name, "l_out-0") == 0 ||
        std::strcmp(tensor->name, "l_out-27") == 0 || std::strcmp(tensor->name, "result_norm") == 0;
    if (ask) {
        if (state.observed.size() < 128 && (embedding || selected || std::strstr(tensor->name, "embd"))) {
            state.observed.push_back({{"name", tensor->name}, {"op", ggml_op_name(tensor->op)}});
        }
        return selected;
    }
    try {
        const ggml_tensor * value = embedding ? tensor->src[0] : tensor;
        if (embedding) {
            state.active_batch_start = state.next_input_position;
            state.active_batch_rows = static_cast<size_t>(value->ne[1]);
            state.next_input_position += state.active_batch_rows;
        }
        require(state.active_batch_rows > 0, "checkpoint appeared before the actual embedding input");
        // Earlier MTMD chunks request no logits: llama prunes every final-layer output row in those batches.
        if (!embedding && is_empty_pruned_output(value)) {
            require(ggml_nbytes(value) == 0, "empty pruned output unexpectedly has storage bytes");
            state.records.push_back({{"checkpoint", value->name}, {"status", "not_applicable"},
                {"reason", "empty_output_row_pruning"}, {"cosine", nullptr}, {"bytes", 0},
                {"shape", {0, value->ne[0]}}, {"source_dtype", ggml_type_name(value->type)},
                {"phase", state.phase}, {"batch_start_position", state.active_batch_start},
                {"batch_input_rows", state.active_batch_rows}, {"tensor", tensor_descriptor(value)},
                {"row_positions", "no requested output rows in this batch"}});
            return true;
        }
        const auto values = tensor_f32(value);
        const std::string name = embedding ? "input_embedding" : tensor->name;
        const std::string filename = "checkpoint-" + std::to_string(state.records.size()) + "-" + name + ".f32";
        json record = write_f32(state.directory / filename, values, json::array({value->ne[1], value->ne[0]}));
        record["checkpoint"] = name;
        record["status"] = "captured";
        record["tensor"] = tensor_descriptor(value);
        record["source_dtype"] = ggml_type_name(value->type);
        record["phase"] = state.phase;
        record["batch_start_position"] = state.active_batch_start;
        record["batch_input_rows"] = state.active_batch_rows;
        if (static_cast<size_t>(value->ne[1]) == state.active_batch_rows) {
            record["row_positions"] = "all contiguous input positions from batch_start_position";
        } else {
            require(value->ne[1] == 1, "unexpected output-row selection in decoder checkpoint");
            record["row_positions"] = "last input position only (llama output-row pruning)";
            record["selected_position"] = state.active_batch_start + state.active_batch_rows - 1;
        }
        state.records.push_back(record);
    } catch (const std::exception & error) {
        state.error = error.what();
        const json diagnostic {{"error", state.error}, {"phase", state.phase},
            {"callback_tensor", tensor_descriptor(tensor)}, {"src0", tensor_descriptor(tensor->src[0])},
            {"embedding_source", embedding}, {"next_input_position", state.next_input_position},
            {"active_batch_start", state.active_batch_start}, {"active_batch_rows", state.active_batch_rows},
            {"completed_checkpoints", state.records}, {"observed", state.observed}};
        try {
            write_json(state.directory / ("checkpoint-failure-" + std::to_string(state.records.size()) + ".json"), diagnostic);
        } catch (const std::exception & failure) {
            state.error += "; diagnostic write failed: " + std::string(failure.what());
        }
        state.error += "; tensor=" + tensor_descriptor(embedding ? tensor->src[0] : tensor).dump();
        return false;
    }
    return true;
}

context_ptr make_context(llama_model * model, const options & opt, capture_state * capture = nullptr) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx = static_cast<uint32_t>(opt.n_ctx);
    params.n_batch = opt.n_batch;
    params.n_ubatch = opt.n_ubatch;
    params.n_threads = opt.threads;
    params.n_threads_batch = opt.threads;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.type_k = opt.kv_type;
    params.type_v = opt.kv_type;
    params.no_perf = false;
    if (capture) { params.cb_eval = capture_checkpoint; params.cb_eval_user_data = capture; }
    context_ptr context(llama_init_from_model(model, params), llama_free);
    require(context != nullptr, "cannot initialize requested decoder/KV context; no dtype fallback is attempted");
    require(llama_n_ctx(context.get()) >= opt.n_ctx, "actual context is smaller than the common effective context");
    return context;
}

std::vector<float> logits(llama_context * context, const llama_vocab * vocab) {
    const float * data = llama_get_logits_ith(context, -1);
    require(data != nullptr, "decoder did not produce next-token logits");
    std::vector<float> values(data, data + llama_vocab_n_tokens(vocab));
    require(std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }),
            "nonfinite decoder logits");
    return values;
}

void decode_token(llama_context * context, llama_token token, llama_pos position) {
    int32_t n_seq = 1;
    llama_seq_id seq_id = 0;
    llama_seq_id * seq_ids = &seq_id;
    int8_t output = 1;
    llama_batch batch {};
    batch.n_tokens = 1;
    batch.token = &token;
    batch.pos = &position;
    batch.n_seq_id = &n_seq;
    batch.seq_id = &seq_ids;
    batch.logits = &output;
    const int status = llama_decode(context, batch);
    require(status == 0, "one-token decode failed with code " + std::to_string(status));
}

void prefill(mtmd_context * audio, llama_context * context, const mtmd_input_chunks * chunks, size_t positions) {
    llama_pos n_past = 0;
    const int status = mtmd_helper_eval_chunks(audio, context, chunks, 0, 0,
        static_cast<int32_t>(llama_n_batch(context)), true, &n_past);
    require(status == 0 && static_cast<size_t>(n_past) == positions,
            "actual MTMD prefill failed or positions do not match the complete prompt");
    llama_synchronize(context);
}

json generate(mtmd_context * audio, llama_model * model, const mtmd_input_chunks * chunks,
              size_t positions, const options & opt, double audio_seconds, time_point sample_start) {
    const auto total_start = std::chrono::steady_clock::now();
    auto context = make_context(model, opt);
    const size_t budget = token_budget(positions, opt.n_ctx, opt.max_new_tokens);
    const auto prefill_start = std::chrono::steady_clock::now();
    prefill(audio, context.get(), chunks, positions);
    const double prefill_ms = elapsed_ms(prefill_start);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    sampler_ptr sampler(llama_sampler_init_greedy(), llama_sampler_free);
    std::vector<llama_token> generated;
    std::string stop_reason;
    json stop_token = nullptr;
    double first_token_ms = 0.0;
    double first_token_end_to_end_ms = 0.0;
    for (size_t step = 0; step < budget; ++step) {
        logits(context.get(), vocab);
        const llama_token token = llama_sampler_sample(sampler.get(), context.get(), -1);
        require(token >= 0 && token < llama_vocab_n_tokens(vocab), "sampler produced invalid token");
        require(llama_vocab_is_eog(vocab, token) == is_eog(token), "actual EOG contract differs from source");
        llama_sampler_accept(sampler.get(), token);
        if (step == 0) {
            first_token_ms = elapsed_ms(total_start);
            first_token_end_to_end_ms = elapsed_ms(sample_start);
        }
        generated.push_back(token);
        if (is_eog(token)) {
            stop_reason = "eog"; stop_token = token; break;
        }
        if (step + 1 == budget) {
            stop_reason = budget < opt.max_new_tokens ? "context_limit" : "max_new_tokens";
            break;
        }
        decode_token(context.get(), token, static_cast<llama_pos>(positions + step));
    }
    llama_synchronize(context.get());
    const double total_ms = elapsed_ms(total_start);
    const double end_to_end_ms = elapsed_ms(sample_start);
    const auto performance = llama_perf_context(context.get());
    const std::string transcript_unstripped = detokenize(vocab, generated, false);
    return {{"status", "generated"}, {"generation_ids", generated}, {"stop_token_id", stop_token},
        {"stop_reason", stop_reason}, {"output_truncated", stop_reason != "eog"},
        {"raw_with_special_tokens", detokenize(vocab, generated, true)},
        {"transcript_unstripped", transcript_unstripped}, {"transcript", trim_whitespace(transcript_unstripped)},
        {"decode_policy", "llama_detokenize remove_special=true/unparse_special=false; malformed UTF8 replaced; Python str.strip whitespace"},
        {"prompt_positions", positions}, {"common_context", opt.n_ctx}, {"actual_context", llama_n_ctx(context.get())},
        {"actual_n_batch", llama_n_batch(context.get())}, {"actual_n_ubatch", llama_n_ubatch(context.get())},
        {"configured_max_new_tokens", opt.max_new_tokens}, {"effective_max_new_tokens", budget},
        {"kv_type_requested", ggml_type_name(opt.kv_type)}, {"flash_attention", false},
        {"sampler", "llama_sampler_init_greedy"}, {"prefill_ms", prefill_ms},
        {"ttft_ms_including_context_init", first_token_ms}, {"transcribe_ms_including_context_init", total_ms},
        {"ttft_ms_including_input_io_and_tokenize", first_token_end_to_end_ms},
        {"transcribe_ms_including_input_io_and_tokenize", end_to_end_ms},
        {"audio_seconds", audio_seconds}, {"rtf", audio_seconds > 0 ? json(total_ms / 1000.0 / audio_seconds) : json(nullptr)},
        {"rtf_including_input_io_and_tokenize", audio_seconds > 0 ? json(end_to_end_ms / 1000.0 / audio_seconds) : json(nullptr)},
        {"llama_perf", {{"prefill_ms", performance.t_p_eval_ms}, {"decode_ms", performance.t_eval_ms},
            {"prompt_tokens", performance.n_p_eval}, {"decoded_tokens", performance.n_eval}}},
        {"resources_after_decode", memory_snapshot()}};
}

json teacher_forced(mtmd_context * audio, llama_model * model, const mtmd_input_chunks * chunks,
                    size_t positions, const std::vector<llama_token> & ids,
                    const json & reference, const options & opt, const fs::path & directory, bool checkpoints) {
    require(ids == reference.at("input_ids").get<std::vector<llama_token>>(),
            "actual full native prompt token IDs differ from HF teacher-forced reference");
    const auto prefix = reference.at("teacher_prefix").get<std::vector<llama_token>>();
    const auto * vocab = llama_model_get_vocab(model);
    for (llama_token token : prefix) {
        require(token >= 0 && token < llama_vocab_n_tokens(vocab) && !is_eog(token),
                "invalid or terminal token in the common teacher-forced prefix");
    }
    require(prefix.size() <= token_budget(positions, opt.n_ctx, opt.max_new_tokens),
            "teacher-forced prefix exceeds effective generation capacity");
    capture_state capture;
    capture.directory = directory;
    capture.phase = "prefill";
    auto context = make_context(model, opt, checkpoints ? &capture : nullptr);
    prefill(audio, context.get(), chunks, positions);
    require(capture.error.empty(), capture.error);
    std::vector<float> all_logits = logits(context.get(), vocab);
    json rows = json::array({{{"step", 0}, {"prefix_length", 0}, {"prediction_position", positions - 1}}});
    for (size_t index = 0; index < prefix.size(); ++index) {
        capture.phase = "teacher-prefix-" + std::to_string(index + 1);
        decode_token(context.get(), prefix[index], static_cast<llama_pos>(positions + index));
        require(capture.error.empty(), capture.error);
        auto values = logits(context.get(), vocab);
        all_logits.insert(all_logits.end(), values.begin(), values.end());
        rows.push_back({{"step", index + 1}, {"prefix_length", index + 1}, {"prediction_position", positions + index}});
    }
    llama_synchronize(context.get());
    json result {{"mode", "separate_context_common_HF_prefix_cached_decode"}, {"input_ids_match_hf", true},
        {"teacher_prefix", prefix}, {"rows", rows}, {"checkpoints_enabled", checkpoints},
        {"kv_type_requested", ggml_type_name(opt.kv_type)}, {"common_context", opt.n_ctx},
        {"actual_context", llama_n_ctx(context.get())}, {"checkpoints", capture.records},
        {"observed_checkpoint_names", capture.observed}, {"capture_error", capture.error}};
    result["logits"] = write_f32(directory / "teacher-logits.f32", all_logits,
        json::array({prefix.size() + 1, llama_vocab_n_tokens(vocab)}));
    if (checkpoints) {
        require(capture.next_input_position == positions + prefix.size(),
                "actual decoder embedding capture omitted or duplicated token positions");
        for (const auto & name : {"input_embedding", "l_out-0", "l_out-27", "result_norm"}) {
            require(std::any_of(capture.records.begin(), capture.records.end(), [&](const json & row) {
                return row.at("checkpoint") == name && row.at("status") == "captured";
            }), "requested decoder checkpoint was never observed: " + std::string(name));
        }
    }
    return result;
}

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") { self_test(); return 0; }
        require(argc >= 6, "usage: reex-glmasr-nano-asr-probe TEXT_GGUF AUDIO_GGUF MANIFEST NEW_OUTPUT cpu|gpu "
            "[--teacher-reference HF_DIR] [--teacher-only] [--input-mode file|pcm] [--kv-type f16|bf16] "
            "[--n-ctx 8192] [--max-new-tokens 500] [--n-batch 512] [--n-ubatch 512] [--threads 4] "
            "[--group structure|product] [--acceptance-permit PERMIT] [--check-acceptance-permit] "
            "[--check-acceptance-backends]");
        options opt;
        for (int index = 6; index < argc; ++index) {
            const std::string key(argv[index]);
            if (key == "--teacher-only") { opt.teacher_only = true; continue; }
            if (key == "--check-acceptance-permit") { opt.check_acceptance_permit = true; continue; }
            if (key == "--check-acceptance-backends") { opt.check_acceptance_backends = true; continue; }
            require(index + 1 < argc, "missing option value for " + key);
            const std::string value(argv[++index]);
            if (key == "--teacher-reference") { opt.teacher_reference = fs::absolute(value); }
            else if (key == "--acceptance-permit") { opt.acceptance_permit = fs::absolute(value); }
            else if (key == "--kv-type") {
                require(value == "f16" || value == "bf16", "KV type must be f16 or bf16");
                opt.kv_type = value == "bf16" ? GGML_TYPE_BF16 : GGML_TYPE_F16;
            } else if (key == "--n-ctx") { opt.n_ctx = std::stoul(value); }
            else if (key == "--max-new-tokens") { opt.max_new_tokens = std::stoul(value); }
            else if (key == "--n-batch") { opt.n_batch = static_cast<uint32_t>(std::stoul(value)); }
            else if (key == "--n-ubatch") { opt.n_ubatch = static_cast<uint32_t>(std::stoul(value)); }
            else if (key == "--threads") { opt.threads = std::stoi(value); }
            else if (key == "--group") {
                require(value == "structure" || value == "product", "group must be structure or product"); opt.group = value;
            } else if (key == "--input-mode") {
                require(value == "file" || value == "pcm", "input mode must be file or pcm"); opt.file_input = value == "file";
            } else { throw std::runtime_error("unknown option " + key); }
        }
        token_budget(0, opt.n_ctx, opt.max_new_tokens);
        require(opt.n_batch > 0 && opt.n_ubatch > 0 && opt.threads > 0, "batch and thread counts must be positive");
        require(!opt.teacher_only || !opt.teacher_reference.empty(), "teacher-only requires HF references");
        const bool gpu = std::string(argv[5]) == "gpu";
        require(gpu || std::string(argv[5]) == "cpu", "backend must be cpu or gpu");
        const fs::path manifest_path = fs::absolute(argv[3]);
        const auto manifest_bytes = read_bytes(manifest_path, 64 * 1024 * 1024);
        const json specification = json::parse(manifest_bytes.begin(), manifest_bytes.end());
        // === REEX BEGIN: explicit authorization preserves the default dev/probe selection guard ===
        json acceptance = nullptr;
        require(!opt.check_acceptance_permit || !opt.acceptance_permit.empty(),
            "check-acceptance-permit requires an explicit acceptance permit");
        require(!opt.check_acceptance_backends || opt.check_acceptance_permit,
            "check-acceptance-backends requires check-acceptance-permit");
        if (opt.acceptance_permit.empty()) { check_selection(specification); }
        else {
            require(!opt.teacher_only && opt.teacher_reference.empty(), "formal free generation forbids teacher options");
            require(opt.n_ctx == 8192 && opt.max_new_tokens == 500 && opt.kv_type == GGML_TYPE_BF16 && opt.file_input && gpu,
                "formal generation requires frozen context8192/max500/BF16-KV/file/GPU configuration");
            json environment = json::object();
            const json required_environment {{"NVIDIA_TF32_OVERRIDE", "0"}, {"LLAMA_REEX_SAGE_A8W8", "0"},
                {"LLAMA_REEX_SAGE_VISION", "0"}, {"LLAMA_REEX_A16W4G64", "0"}, {"CUBLAS_WORKSPACE_CONFIG", ":4096:8"}};
            for (const auto & item : required_environment.items()) {
                const char * value = std::getenv(item.key().c_str());
                environment[item.key()] = value ? json(value) : json(nullptr);
            }
            require(environment == required_environment, "formal runtime environment differs from frozen contract");
            const json config {{"context", opt.n_ctx}, {"max_new_tokens", opt.max_new_tokens},
                {"eog_ids", {59246, 59253, 59255}}, {"kv_type", "bf16"}, {"input_mode", "file"},
                {"backend", "gpu"}, {"group", opt.group}, {"n_batch", opt.n_batch},
                {"n_ubatch", opt.n_ubatch}, {"threads", opt.threads}, {"runtime_env", environment}};
            acceptance = reex_acceptance_validate_permit(opt.acceptance_permit, manifest_path, specification,
                fs::absolute(argv[1]), fs::absolute(argv[2]), config, opt.check_acceptance_permit);
            if (opt.check_acceptance_permit) {
                if (opt.check_acceptance_backends) {
                    require(acceptance.at("test_fixture").get<bool>(),
                        "backend-only control requires an explicit synthetic permit");
                    acceptance["backend_closure"] = reex_acceptance_initialize_backends(opt.acceptance_permit,
                        acceptance.at("permit_sha256").get<std::string>());
                }
                std::cout << acceptance.dump(2) << '\n';
                return 0;
            }
        }
        // === REEX END ===
        std::map<std::string, json> hf_inputs;
        if (!opt.teacher_reference.empty()) {
            const auto selected = read_json(opt.teacher_reference / "selected-inputs.json");
            for (const auto & sample : selected.at("samples")) {
                const std::string id = sample.at("id").get<std::string>();
                require(hf_inputs.emplace(id, sample).second, "duplicate sample ID in frozen HF inputs: " + id);
            }
            for (const auto & sample : specification.at("samples")) {
                const std::string id = sample.at("id").get<std::string>();
                require(hf_inputs.count(id) == 1, "sample is absent from frozen HF inputs: " + id);
                for (const auto * field : {"pcm_sha256", "samples", "sampling_rate", "channels"}) {
                    require(hf_inputs.at(id).at(field) == sample.at(field),
                            "frozen HF canonical input identity differs at " + std::string(field) + ": " + id);
                }
            }
        }
        const fs::path output = fs::absolute(argv[4]);
        // === REEX BEGIN: formal mode forbids dynamic backend search and rechecks before any model ===
        if (!acceptance.is_null()) {
            acceptance["backend_closure"] = reex_acceptance_initialize_backends(opt.acceptance_permit,
                acceptance.at("permit_sha256").get<std::string>());
        } else {
            require(fs::create_directory(output), "output directory must be new");
            ggml_backend_load_all();
            llama_backend_init();
        }
        // === REEX END ===
        if (!acceptance.is_null()) { require(fs::create_directory(output), "output directory must be new"); }
        const auto loading_start = std::chrono::steady_clock::now();
        const json resources_before_load = memory_snapshot();
        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = gpu ? -1 : 0;
        model_ptr model(llama_model_load_from_file(argv[1], model_params), llama_model_free);
        require(model != nullptr, "cannot load text GGUF");
        reex_glmasr_nano_validate_text_pair(argv[2], model.get());
        const auto * vocab = llama_model_get_vocab(model.get());
        for (llama_token token = 0; token < llama_vocab_n_tokens(vocab); ++token) {
            require(llama_vocab_is_eog(vocab, token) == is_eog(token), "loaded vocabulary EOG set differs from source");
        }
        mtmd_context_params audio_params = mtmd_context_params_default();
        audio_params.use_gpu = gpu;
        audio_params.warmup = false;
        audio_params.n_threads = opt.threads;
        audio_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        if (gpu) {
            audio_params.device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            require(audio_params.device != nullptr, "requested GPU is unavailable");
        }
        mtmd_ptr audio(mtmd_init_from_file(argv[2], model.get(), audio_params), mtmd_free);
        require(audio != nullptr && mtmd_support_audio(audio.get()), "cannot load audio GGUF");
        const double load_ms = elapsed_ms(loading_start);
        auto templates = common_chat_templates_init(model.get(), "");
        common_chat_msg message;
        message.role = "user";
        message.content = std::string(mtmd_get_marker(audio.get())) + reex_glmasr_nano_cli_default_prompt("", 1);
        reex_glmasr_nano_cli_prepare_message(message, mtmd_get_marker(audio.get()));
        const std::string rendered = common_chat_format_single(templates.get(), {}, message, true, true);
        json manifest {{"schema", "reex.glmasr.asr.batch.v1"}, {"status", "M4_development_only_not_acceptance"},
            {"group", opt.group}, {"text_model", fs::absolute(argv[1]).string()},
            {"audio_model", fs::absolute(argv[2]).string()}, {"source_manifest", manifest_path.string()},
            {"source_manifest_sha256", hash_sha256_hex(manifest_bytes.data(), manifest_bytes.size())},
            {"selection", specification}, {"backend", gpu ? "gpu" : "cpu"}, {"load_ms", load_ms},
            {"runtime_environment", runtime_environment()},
            {"resources_before_load", resources_before_load}, {"resources_after_load", memory_snapshot()},
            {"rendered_prompt", rendered}, {"runtime", {{"common_context", opt.n_ctx},
                {"n_batch", opt.n_batch}, {"n_ubatch", opt.n_ubatch}, {"threads", opt.threads},
                {"kv_type_requested", ggml_type_name(opt.kv_type)}, {"flash_attention", false},
                {"teacher_only", opt.teacher_only}, {"input_mode", opt.file_input ? "file" : "pcm"},
                {"hf_independent_file_decoder_parity", "UNVERIFIED"}}},
            {"generation", {{"do_sample", false}, {"num_beams", 1}, {"max_new_tokens", opt.max_new_tokens},
                {"min_new_tokens", 0}, {"repetition_penalty", 1.0}, {"length_penalty", 1.0},
                {"no_repeat_ngram_size", 0}, {"eos_token_id", {59246, 59253, 59255}}, {"pad_token_id", 59246},
                {"use_cache", true}, {"seed", 0}, {"sampler", "llama_sampler_init_greedy"}}},
            {"samples", json::array()}};
        if (!acceptance.is_null()) {
            manifest["status"] = "formal_holdout_execution_not_acceptance_verdict";
            manifest["acceptance_permit"] = acceptance;
        }
        size_t failures = 0;
        for (const auto & sample : specification.at("samples")) {
            const std::string id = sample.at("id").get<std::string>();
            const fs::path directory = output / id;
            require(fs::create_directory(directory), "duplicate sample output directory");
            json record {{"id", id}, {"source", sample}, {"status", "error"}};
            try {
                const auto sample_start = std::chrono::steady_clock::now();
                const fs::path pcm_path = resolve(manifest_path.parent_path(), sample.at("pcm_f32").get<std::string>());
                const auto pcm_bytes = read_bytes(pcm_path, 256 * 1024 * 1024);
                require(!pcm_bytes.empty() && pcm_bytes.size() % sizeof(float) == 0, "invalid canonical PCM byte count");
                const std::string pcm_hash = hash_sha256_hex(pcm_bytes.data(), pcm_bytes.size());
                require(pcm_hash == sample.at("pcm_sha256"), "canonical PCM SHA does not match frozen manifest");
                std::vector<float> pcm(pcm_bytes.size() / sizeof(float));
                std::memcpy(pcm.data(), pcm_bytes.data(), pcm_bytes.size());
                require(pcm.size() == sample.at("samples").get<size_t>(), "canonical PCM sample count mismatch");
                require(std::all_of(pcm.begin(), pcm.end(), [](float value) { return std::isfinite(value); }),
                        "canonical PCM contains nonfinite values");
                bitmap_ptr bitmap(nullptr, mtmd_bitmap_free);
                if (opt.file_input) {
                    require(sample.contains("audio_file"), "file input requires source audio and audio_sha256");
                    const fs::path audio_path = resolve(manifest_path.parent_path(), sample.at("audio_file").get<std::string>());
                    const auto audio_bytes = read_bytes(audio_path, 256 * 1024 * 1024);
                    const std::string audio_hash = hash_sha256_hex(audio_bytes.data(), audio_bytes.size());
                    require(audio_hash == sample.at("audio_sha256"), "source audio SHA does not match frozen manifest");
                    auto wrapper = mtmd_helper_bitmap_init_from_file(audio.get(), audio_path.c_str(), false,
                        mtmd_helper_init_opt_default());
                    require(wrapper.video_ctx == nullptr, "source audio unexpectedly produced a video context");
                    bitmap.reset(wrapper.bitmap);
                    require(bitmap && mtmd_bitmap_is_audio(bitmap.get()), "source audio decoding failed");
                    const size_t size = mtmd_bitmap_get_n_bytes(bitmap.get());
                    const void * actual = mtmd_bitmap_get_data(bitmap.get());
                    require(size == pcm_bytes.size() && std::memcmp(actual, pcm_bytes.data(), size) == 0,
                            "actual native file decoder does not match frozen canonical PCM bytes");
                    record["audio_sha256"] = audio_hash;
                    record["file_decoded_pcm_exact"] = true;
                } else { bitmap.reset(mtmd_bitmap_init_from_audio(pcm.size(), pcm.data())); }
                require(bitmap != nullptr, "cannot create audio bitmap");
                record["pcm_sha256"] = pcm_hash;
                record["pcm_samples"] = pcm.size();
                record["input_truncated"] = pcm.size() > retained_sample_limit;
                record["original_samples"] = pcm.size();
                record["retained_samples"] = std::min(pcm.size(), retained_sample_limit);
                record["truncated_samples"] = pcm.size() > retained_sample_limit ? pcm.size() - retained_sample_limit : 0;
                if (pcm.size() > retained_sample_limit) {
                    record["input_warning"] = "HF-compatible first 21 windows / 630 s retained; source audio is truncated";
                }
                mtmd_input_text text {rendered.data(), rendered.size(), false, true};
                const mtmd_bitmap * bitmaps[] = {bitmap.get()};
                chunks_ptr chunks(mtmd_input_chunks_init(), mtmd_input_chunks_free);
                const int status = mtmd_tokenize(audio.get(), chunks.get(), &text, bitmaps, 1);
                require(status == 0, "MTMD tokenize failed with code " + std::to_string(status));
                std::vector<llama_token> ids;
                json chunk_records = json::array();
                for (size_t index = 0; index < mtmd_input_chunks_size(chunks.get()); ++index) {
                    const auto * chunk = mtmd_input_chunks_get(chunks.get(), index);
                    const size_t count = mtmd_input_chunk_get_n_tokens(chunk);
                    const auto type = mtmd_input_chunk_get_type(chunk);
                    const size_t start = ids.size();
                    if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                        size_t n_text = 0;
                        const auto * tokens = mtmd_input_chunk_get_tokens_text(chunk, &n_text);
                        require(n_text == count, "text chunk count mismatch");
                        ids.insert(ids.end(), tokens, tokens + n_text);
                    } else {
                        require(type == MTMD_INPUT_CHUNK_TYPE_AUDIO, "unexpected non-audio chunk");
                        ids.insert(ids.end(), count, 59260);
                    }
                    chunk_records.push_back({{"index", index}, {"type", type == MTMD_INPUT_CHUNK_TYPE_TEXT ? "text" : "audio"},
                        {"start", start}, {"count", count}, {"n_pos", mtmd_input_chunk_get_n_pos(chunk)}});
                }
                const size_t positions = mtmd_helper_get_n_tokens(chunks.get());
                require(positions == ids.size() && mtmd_helper_get_n_pos(chunks.get()) == static_cast<llama_pos>(positions),
                        "complete audio prompt positions do not match expanded token sequence");
                record["input_ids"] = ids;
                record["chunks"] = chunk_records;
                record["prompt_positions"] = positions;
                record["common_context"] = opt.n_ctx;
                record["configured_max_new_tokens"] = opt.max_new_tokens;
                const size_t budget = token_budget(positions, opt.n_ctx, opt.max_new_tokens);
                record["effective_max_new_tokens"] = budget;
                json reference;
                if (!opt.teacher_reference.empty()) {
                    const fs::path reference_path = opt.teacher_reference / id / "reference.json";
                    require(fs::exists(reference_path), "requested HF sample reference is missing: " + reference_path.string());
                    reference = read_json(reference_path);
                    require(reference.at("id") == id, "HF reference sample identity mismatch");
                    require(reference.at("input_ids").get<std::vector<llama_token>>() == ids,
                            "complete actual native token sequence differs from HF");
                    record["reference_path"] = reference_path.string();
                    record["input_ids_match_hf"] = true;
                    record["hf_canonical_input_identity_match"] = true;
                }
                if (!opt.teacher_only) {
                    record["generation"] = generate(audio.get(), model.get(), chunks.get(), positions, opt,
                        static_cast<double>(std::min(pcm.size(), retained_sample_limit)) / 16000.0, sample_start);
                }
                if (!reference.is_null() && reference.contains("teacher_prefix")) {
                    record["teacher_forced"] = teacher_forced(audio.get(), model.get(), chunks.get(), positions,
                        ids, reference, opt, directory, sample.value("capture_checkpoints", false));
                } else { require(!opt.teacher_only, "HF reference lacks teacher_prefix"); }
                record["status"] = "completed";
            } catch (const std::exception & error) {
                record["error"] = error.what();
                ++failures;
            }
            write_json(directory / "result.json", record);
            manifest["samples"].push_back(record);
            std::cout << "sample=" << id << " status=" << record.at("status") << "\n" << std::flush;
        }
        manifest["sample_count"] = specification.at("samples").size();
        manifest["failures"] = failures;
        manifest["resources_final"] = memory_snapshot();
        write_json(output / "manifest.json", manifest);
        std::cout << "M4 development samples=" << manifest["samples"].size() << " failures=" << failures << '\n';
        return failures ? 1 : 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
