#include "arg.h"
#include "build-info.h"
#include "chat.h"
#include "common.h"
#include "ggml.h"
#include "llama.h"
#include "log.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cinttypes>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::ordered_json;

namespace {

constexpr char VISION_PPL_MAGIC[8] = {'V', 'L', 'P', 'P', 'L', '0', '0', '2'};
constexpr size_t BOOTSTRAP_SAMPLES = 2000;

struct chunk_descriptor {
    uint32_t type = 0;
    uint64_t n_tokens = 0;
    int32_t  n_pos = 0;
    std::string id;
};

struct vision_ppl_sample {
    std::string id;
    std::vector<common_chat_msg> history;
    std::string answer;
    std::vector<fs::path> media_paths;
    std::map<std::string, std::string> template_kwargs;
    json metadata = json::object();
};

struct media_descriptor {
    std::string path;
    std::string id;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct score_row_descriptor {
    uint64_t token_position = 0;
    int32_t decoder_position = 0;
    int32_t source_chunk_index = -1;
    int32_t answer_token_index = -1;
    llama_token target_token = LLAMA_TOKEN_NULL;
};

struct evaluated_sample {
    std::vector<llama_token> answer_tokens;
    std::vector<score_row_descriptor> score_rows;
    std::vector<float> logits;
    std::vector<chunk_descriptor> chunks;
    std::vector<media_descriptor> media;
    uint64_t layout_hash = 0;
    uint64_t prefix_tokens = 0;
    int32_t prefix_positions = 0;
    uint64_t image_tokens = 0;
    uint32_t media_chunks = 0;
};

struct reference_record {
    std::string id;
    uint64_t layout_hash = 0;
    uint64_t prefix_tokens = 0;
    int32_t prefix_positions = 0;
    std::vector<chunk_descriptor> chunks;
    std::vector<llama_token> answer_tokens;
    std::vector<score_row_descriptor> score_rows;
    std::vector<float> logits;
};

struct row_summary {
    double log_z = 0.0;
    double log_p_target = 0.0;
    double p_target = 0.0;
    int32_t top_token = -1;
};

struct ppl_totals {
    double sum_nll = 0.0;
    uint64_t count = 0;
    std::vector<double> item_nll;
};

struct kl_scope_totals {
    double sum_base_nll = 0.0;
    double sum_quant_nll = 0.0;
    double sum_kld = 0.0;
    double sum_delta_p = 0.0;
    double sum_delta_p2 = 0.0;
    double sum_base_gold_p = 0.0;
    double sum_quant_gold_p = 0.0;
    uint64_t same_top = 0;
    uint64_t count = 0;
    std::vector<double> token_kld;
    std::vector<double> item_kld;
    std::vector<double> item_same_top;
    std::vector<double> item_delta_p;
    std::vector<double> item_rms_delta_p;
    std::vector<double> item_base_nll;
    std::vector<double> item_quant_nll;
    std::vector<double> item_base_gold_p;
    std::vector<double> item_quant_gold_p;
};

struct kl_totals {
    kl_scope_totals answer;
    kl_scope_totals first;
    kl_scope_totals post;
};

struct kl_row_metrics {
    double kld = 0.0;
    double base_nll = 0.0;
    double quant_nll = 0.0;
    double base_gold_p = 0.0;
    double quant_gold_p = 0.0;
    double delta_p = 0.0;
    int32_t base_top_token = -1;
    int32_t quant_top_token = -1;
    bool same_top = false;
};

struct kl_aggregate {
    size_t count = 0;
    double mean_kld = 0.0;
    double same_top_p = 0.0;
    double mean_delta_p = 0.0;
    double rms_delta_p = 0.0;
    double base_nll = 0.0;
    double quant_nll = 0.0;
    double base_gold_p = 0.0;
    double quant_gold_p = 0.0;
};

struct ppl_row_metrics {
    double nll = 0.0;
    double gold_p = 0.0;
    int32_t top_token = -1;
};

struct ppl_aggregate {
    size_t count = 0;
    double nll = 0.0;
    double gold_p = 0.0;
};

static void show_additional_info(int /* argc */, char ** argv) {
    LOG(
        "Multimodal perplexity and KL evaluation\n\n"
        "Usage: %s -m MODEL --mmproj MMPROJ -f DATA.jsonl [options]\n\n"
        "The last assistant message in every JSONL record is teacher-forced and scored.\n"
        "Use --save-all-logits FILE with the reference mmproj, then use\n"
        "--kl-divergence --kl-divergence-base FILE with a candidate mmproj.\n",
        argv[0]);
}

template <typename T>
static void write_pod(std::ostream & out, const T & value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(value));
    if (!out) {
        throw std::runtime_error("failed writing vision perplexity reference file");
    }
}

template <typename T>
static T read_pod(std::istream & in) {
    T value{};
    in.read(reinterpret_cast<char *>(&value), sizeof(value));
    if (!in) {
        throw std::runtime_error("unexpected end of vision perplexity reference file");
    }
    return value;
}

static void write_string(std::ostream & out, const std::string & value) {
    if (value.size() > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("string is too large for vision perplexity reference file");
    }
    const uint32_t size = static_cast<uint32_t>(value.size());
    write_pod(out, size);
    out.write(value.data(), size);
    if (!out) {
        throw std::runtime_error("failed writing vision perplexity reference string");
    }
}

static std::string read_string(std::istream & in) {
    const uint32_t size = read_pod<uint32_t>(in);
    std::string value(size, '\0');
    in.read(value.data(), size);
    if (!in) {
        throw std::runtime_error("unexpected end of vision perplexity reference string");
    }
    return value;
}

static void hash_bytes(uint64_t & hash, const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    constexpr uint64_t prime = 0x100000001b3ULL;
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= prime;
    }
}

template <typename T>
static void hash_value(uint64_t & hash, const T & value) {
    hash_bytes(hash, &value, sizeof(value));
}

static void hash_string(uint64_t & hash, const std::string & value) {
    const uint64_t size = value.size();
    hash_value(hash, size);
    hash_bytes(hash, value.data(), value.size());
}

static std::string hash_hex(uint64_t value) {
    std::ostringstream stream;
    stream << std::hex << std::setfill('0') << std::setw(16) << value;
    return stream.str();
}

static const char * chunk_type_name(uint32_t type) {
    switch (static_cast<mtmd_input_chunk_type>(type)) {
        case MTMD_INPUT_CHUNK_TYPE_TEXT:  return "text";
        case MTMD_INPUT_CHUNK_TYPE_IMAGE: return "image";
        case MTMD_INPUT_CHUNK_TYPE_AUDIO: return "audio";
        case MTMD_INPUT_CHUNK_TYPE_COUNT: break;
    }
    return "unknown";
}

static fs::path resolve_media_path(const std::string & raw, const fs::path & base_dir) {
    if (raw.empty()) {
        throw std::invalid_argument("empty media path");
    }
    std::string value = raw;
    constexpr const char file_prefix[] = "file://";
    if (value.rfind(file_prefix, 0) == 0) {
        value.erase(0, sizeof(file_prefix) - 1);
    } else if (value.find("://") != std::string::npos || value.rfind("data:", 0) == 0) {
        throw std::invalid_argument("only local media paths are supported: " + raw);
    }
    fs::path path(value);
    if (path.is_relative()) {
        path = base_dir / path;
    }
    path = fs::weakly_canonical(path);
    if (!fs::is_regular_file(path)) {
        throw std::invalid_argument("media file does not exist: " + path.string());
    }
    return path;
}

static json file_metadata(const std::string & raw_path) {
    json output = {{"path", raw_path}};
    if (raw_path.empty()) {
        return output;
    }
    std::error_code error;
    const fs::path resolved = fs::weakly_canonical(raw_path, error);
    if (!error) {
        output["resolved_path"] = resolved.string();
        const uintmax_t size = fs::file_size(resolved, error);
        if (!error) {
            output["size_bytes"] = size;
        }
    }
    return output;
}

static std::string media_path_from_part(const json & part) {
    if (part.contains("path") && part.at("path").is_string()) {
        return part.at("path").get<std::string>();
    }
    if (part.contains("image") && part.at("image").is_string()) {
        return part.at("image").get<std::string>();
    }
    if (part.contains("url") && part.at("url").is_string()) {
        return part.at("url").get<std::string>();
    }
    if (part.contains("image_url")) {
        const auto & image_url = part.at("image_url");
        if (image_url.is_string()) {
            return image_url.get<std::string>();
        }
        if (image_url.is_object() && image_url.contains("url") && image_url.at("url").is_string()) {
            return image_url.at("url").get<std::string>();
        }
    }
    throw std::invalid_argument("image content part must contain a local path");
}

static json simplified_messages(const json & record) {
    if (!record.contains("prompt") || !record.at("prompt").is_string() ||
        !record.contains("answer") || !record.at("answer").is_string()) {
        throw std::invalid_argument("record must contain messages, or string prompt and answer fields");
    }

    json messages = json::array();
    if (record.contains("system") && record.at("system").is_string() && !record.at("system").get<std::string>().empty()) {
        messages.push_back({{"role", "system"}, {"content", record.at("system")}});
    }

    json content = json::array();
    if (record.contains("images")) {
        const auto & images = record.at("images");
        if (images.is_string()) {
            content.push_back({{"type", "image"}, {"path", images}});
        } else if (images.is_array()) {
            for (const auto & image : images) {
                if (!image.is_string()) {
                    throw std::invalid_argument("images entries must be strings");
                }
                content.push_back({{"type", "image"}, {"path", image}});
            }
        } else {
            throw std::invalid_argument("images must be a string or an array of strings");
        }
    }
    content.push_back({{"type", "text"}, {"text", record.at("prompt")}});
    messages.push_back({{"role", "user"}, {"content", content}});
    messages.push_back({{"role", "assistant"}, {"content", record.at("answer")}});
    return messages;
}

static vision_ppl_sample parse_sample(
        const json & record,
        size_t line_number,
        const fs::path & base_dir,
        const std::string & media_marker) {
    vision_ppl_sample sample;
    if (record.contains("id")) {
        if (!record.at("id").is_string() && !record.at("id").is_number_integer()) {
            throw std::invalid_argument("id must be a string or integer");
        }
        sample.id = record.at("id").is_string() ? record.at("id").get<std::string>() : record.at("id").dump();
    } else {
        sample.id = "line-" + std::to_string(line_number);
    }

    json messages = record.contains("messages") ? record.at("messages") : simplified_messages(record);
    if (!messages.is_array() || messages.empty()) {
        throw std::invalid_argument("messages must be a non-empty array");
    }

    for (auto & message : messages) {
        if (!message.is_object() || !message.contains("role") || !message.at("role").is_string()) {
            throw std::invalid_argument("each message must contain a string role");
        }
        if (!message.contains("content")) {
            throw std::invalid_argument("each message must contain content");
        }
        auto & content = message.at("content");
        if (content.is_string()) {
            continue;
        }
        if (!content.is_array()) {
            throw std::invalid_argument("message content must be a string or array");
        }
        for (auto & part : content) {
            if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) {
                throw std::invalid_argument("each content part must contain a string type");
            }
            const std::string type = part.at("type").get<std::string>();
            if (type == "text" || type == "input_text") {
                if (!part.contains("text") || !part.at("text").is_string()) {
                    throw std::invalid_argument("text content part must contain text");
                }
                part["type"] = "text";
                continue;
            }
            if (type == "image" || type == "input_image" || type == "image_url" || type == "media_marker") {
                const fs::path path = resolve_media_path(media_path_from_part(part), base_dir);
                sample.media_paths.push_back(path);
                part = {{"type", "media_marker"}, {"text", media_marker}};
                continue;
            }
            throw std::invalid_argument("unsupported content part type: " + type);
        }
    }

    sample.history = common_chat_msgs_parse_oaicompat(common_json::parse(messages.dump()));
    if (sample.history.empty() || sample.history.back().role != "assistant") {
        throw std::invalid_argument("the last message must be the assistant gold answer");
    }
    if (sample.history.back().contains_media()) {
        throw std::invalid_argument("the scored assistant answer cannot contain media");
    }
    sample.answer = sample.history.back().render_content();
    sample.history.pop_back();
    if (sample.answer.empty()) {
        throw std::invalid_argument("the assistant gold answer is empty");
    }
    if (sample.history.empty()) {
        throw std::invalid_argument("the assistant gold answer requires preceding dialogue context");
    }
    if (sample.media_paths.empty()) {
        throw std::invalid_argument("a vision perplexity sample must contain at least one image");
    }

    if (record.contains("chat_template_kwargs")) {
        const auto & kwargs = record.at("chat_template_kwargs");
        if (!kwargs.is_object()) {
            throw std::invalid_argument("chat_template_kwargs must be an object");
        }
        for (const auto & item : kwargs.items()) {
            sample.template_kwargs[item.key()] = item.value().dump();
        }
    }

    if (record.contains("metadata")) {
        if (!record.at("metadata").is_object()) {
            throw std::invalid_argument("metadata must be an object");
        }
        sample.metadata = record.at("metadata");
    }
    for (const char * key : {"dataset", "split", "category", "question_type", "task_type"}) {
        if (record.contains(key) && !sample.metadata.contains(key)) {
            sample.metadata[key] = record.at(key);
        }
    }
    return sample;
}

static std::vector<vision_ppl_sample> load_samples(
        const fs::path & manifest,
        int32_t max_items,
        const std::string & media_marker) {
    std::ifstream input(manifest);
    if (!input) {
        throw std::runtime_error("failed to open JSONL manifest: " + manifest.string());
    }
    std::vector<vision_ppl_sample> samples;
    std::string line;
    size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        try {
            samples.push_back(parse_sample(json::parse(line), line_number, manifest.parent_path(), media_marker));
        } catch (const std::exception & error) {
            throw std::runtime_error(
                manifest.string() + ":" + std::to_string(line_number) + ": " + error.what());
        }
        if (max_items >= 0 && static_cast<int32_t>(samples.size()) >= max_items) {
            break;
        }
    }
    if (samples.empty()) {
        throw std::runtime_error("JSONL manifest contains no samples: " + manifest.string());
    }
    return samples;
}

static common_chat_params format_prompt(
        const common_chat_templates * templates,
        const common_params & params,
        const vision_ppl_sample & sample) {
    common_chat_templates_inputs inputs;
    inputs.messages = sample.history;
    inputs.use_jinja = params.use_jinja;
    inputs.add_generation_prompt = true;
    inputs.reasoning_format = params.reasoning_format;
    inputs.enable_thinking = params.enable_reasoning > 0;
    inputs.chat_template_kwargs = params.default_template_kwargs;
    for (const auto & item : sample.template_kwargs) {
        inputs.chat_template_kwargs[item.first] = item.second;
    }
    const auto thinking = inputs.chat_template_kwargs.find("enable_thinking");
    if (thinking != inputs.chat_template_kwargs.end()) {
        if (thinking->second == "true") {
            inputs.enable_thinking = true;
        } else if (thinking->second == "false") {
            inputs.enable_thinking = false;
        }
    }
    return common_chat_templates_apply(templates, inputs);
}

static void eval_text_tokens_collect_logits(
        llama_context * lctx,
        const llama_token * tokens,
        size_t n_tokens,
        llama_pos & n_past,
        int32_t n_batch,
        int32_t n_vocab,
        uint64_t token_offset,
        int32_t source_chunk_index,
        evaluated_sample & result,
        const std::string & sample_id) {
    if (n_tokens == 0) {
        return;
    }

    llama_batch batch = llama_batch_init(
        static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(n_batch), n_tokens)), 0, 1);
    size_t offset = 0;
    while (offset < n_tokens) {
        common_batch_clear(batch);
        const size_t batch_size = std::min<size_t>(static_cast<size_t>(n_batch), n_tokens - offset);
        for (size_t j = 0; j < batch_size; ++j) {
            common_batch_add(
                batch,
                tokens[offset + j],
                n_past + static_cast<llama_pos>(offset + j),
                {0},
                true);
        }
        if (llama_decode(lctx, batch) != 0) {
            llama_batch_free(batch);
            throw std::runtime_error("sample " + sample_id + " failed while collecting text-position logits");
        }
        const float * batch_logits = llama_get_logits(lctx);
        if (!batch_logits) {
            llama_batch_free(batch);
            throw std::runtime_error("sample " + sample_id + " text decode returned no logits");
        }
        result.logits.insert(
            result.logits.end(),
            batch_logits,
            batch_logits + batch_size * static_cast<size_t>(n_vocab));
        for (size_t j = 0; j < batch_size; ++j) {
            result.score_rows.push_back({
                token_offset + offset + j,
                n_past + static_cast<llama_pos>(offset + j),
                source_chunk_index,
                -1,
                LLAMA_TOKEN_NULL,
            });
        }
        offset += batch_size;
    }
    llama_batch_free(batch);
    n_past += static_cast<llama_pos>(n_tokens);
}

static evaluated_sample evaluate_sample(
        llama_context * lctx,
        mtmd_context * mctx,
        const common_chat_templates * templates,
        const common_params & params,
        const vision_ppl_sample & sample) {
    const llama_model * model = llama_get_model(lctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    const auto chat = format_prompt(templates, params, sample);
    evaluated_sample result;
    result.answer_tokens = common_tokenize(vocab, sample.answer, false, true);
    if (result.answer_tokens.empty()) {
        throw std::runtime_error("sample " + sample.id + " answer tokenized to zero tokens");
    }

    mtmd::bitmaps bitmaps;
    std::vector<mtmd_helper::video_ptr> videos;
    for (const auto & path : sample.media_paths) {
        auto wrapper = mtmd_helper_bitmap_init_from_file(mctx, path.string().c_str(), false, mtmd_helper_init_opt_default());
        if (!wrapper.bitmap) {
            throw std::runtime_error("sample " + sample.id + " failed to load media: " + path.string());
        }
        if (mtmd_bitmap_is_audio(wrapper.bitmap)) {
            mtmd_bitmap_free(wrapper.bitmap);
            throw std::runtime_error("sample " + sample.id + " contains audio in a vision-only evaluation");
        }
        result.media.push_back({
            path.string(),
            mtmd_bitmap_get_id(wrapper.bitmap) ? mtmd_bitmap_get_id(wrapper.bitmap) : "",
            mtmd_bitmap_get_nx(wrapper.bitmap),
            mtmd_bitmap_get_ny(wrapper.bitmap),
        });
        bitmaps.entries.emplace_back(wrapper.bitmap);
        if (wrapper.video_ctx) {
            videos.emplace_back(wrapper.video_ctx);
        }
    }

    mtmd_input_text text;
    text.text = chat.prompt.data();
    text.text_len = chat.prompt.size();
    text.add_special = true;
    text.parse_special = true;

    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    auto bitmap_ptrs = bitmaps.c_ptr();
    const int32_t tokenize_result = mtmd_tokenize(
        mctx, chunks.ptr.get(), &text, bitmap_ptrs.data(), bitmap_ptrs.size());
    if (tokenize_result != 0) {
        throw std::runtime_error(
            "sample " + sample.id + " mtmd_tokenize failed with code " + std::to_string(tokenize_result));
    }

    result.prefix_tokens = mtmd_helper_get_n_tokens(chunks.ptr.get());
    result.prefix_positions = mtmd_helper_get_n_pos(chunks.ptr.get());
    if (result.prefix_tokens == 0 || result.prefix_positions <= 0) {
        throw std::runtime_error("sample " + sample.id + " has an empty formatted prompt");
    }

    uint64_t layout_hash = 0xcbf29ce484222325ULL;
    int32_t chunk_position = 0;
    int32_t last_media_chunk = -1;
    const size_t n_chunks = mtmd_input_chunks_size(chunks.ptr.get());
    result.chunks.reserve(n_chunks);
    for (size_t i = 0; i < n_chunks; ++i) {
        const auto * chunk = mtmd_input_chunks_get(chunks.ptr.get(), i);
        chunk_descriptor descriptor;
        descriptor.type = static_cast<uint32_t>(mtmd_input_chunk_get_type(chunk));
        descriptor.n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
        descriptor.n_pos = mtmd_input_chunk_get_n_pos(chunk);
        if (descriptor.type != MTMD_INPUT_CHUNK_TYPE_TEXT) {
            const char * id = mtmd_input_chunk_get_id(chunk);
            descriptor.id = id ? id : "";
        }
        result.chunks.push_back(descriptor);

        hash_value(layout_hash, descriptor.type);
        hash_value(layout_hash, descriptor.n_tokens);
        hash_value(layout_hash, descriptor.n_pos);
        if (descriptor.type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n_text_tokens = 0;
            const llama_token * tokens = mtmd_input_chunk_get_tokens_text(chunk, &n_text_tokens);
            hash_bytes(layout_hash, tokens, n_text_tokens * sizeof(llama_token));
        } else {
            last_media_chunk = static_cast<int32_t>(i);
            ++result.media_chunks;
            if (descriptor.type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                result.image_tokens += descriptor.n_tokens;
            }
            hash_string(layout_hash, descriptor.id);
        }
        chunk_position += descriptor.n_pos;
    }
    if (chunk_position != result.prefix_positions) {
        throw std::runtime_error("sample " + sample.id + " inconsistent MTMD position accounting");
    }
    if (last_media_chunk < 0) {
        throw std::runtime_error("sample " + sample.id + " prompt produced no MTMD image chunk");
    }
    result.layout_hash = layout_hash;

    if (static_cast<uint64_t>(result.prefix_positions) + result.answer_tokens.size() > llama_n_ctx(lctx)) {
        throw std::runtime_error(
            "sample " + sample.id + " exceeds context size: prefix positions=" +
            std::to_string(result.prefix_positions) + ", answer tokens=" +
            std::to_string(result.answer_tokens.size()) + ", context=" +
            std::to_string(llama_n_ctx(lctx)));
    }

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_pos n_past = 0;
    uint64_t token_offset = 0;
    std::vector<llama_token> post_prompt_tokens;
    for (size_t i = 0; i < n_chunks; ++i) {
        const auto * chunk = mtmd_input_chunks_get(chunks.ptr.get(), i);
        if (static_cast<int32_t>(i) <= last_media_chunk) {
            const int32_t eval_result = mtmd_helper_eval_chunk_single(
                mctx, lctx, chunk, n_past, 0, params.n_batch, false, &n_past);
            if (eval_result != 0) {
                throw std::runtime_error(
                    "sample " + sample.id + " failed to evaluate MTMD chunk " + std::to_string(i));
            }
        } else {
            if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_TEXT) {
                throw std::runtime_error("sample " + sample.id + " has media after the recorded last media chunk");
            }
            size_t n_text_tokens = 0;
            const llama_token * tokens = mtmd_input_chunk_get_tokens_text(chunk, &n_text_tokens);
            post_prompt_tokens.insert(post_prompt_tokens.end(), tokens, tokens + n_text_tokens);
            eval_text_tokens_collect_logits(
                lctx,
                tokens,
                n_text_tokens,
                n_past,
                params.n_batch,
                n_vocab,
                token_offset,
                static_cast<int32_t>(i),
                result,
                sample.id);
        }
        token_offset += result.chunks[i].n_tokens;
    }
    if (n_past != result.prefix_positions) {
        throw std::runtime_error(
            "sample " + sample.id + " decoded position count differs from tokenized layout");
    }
    if (post_prompt_tokens.empty()) {
        throw std::runtime_error(
            "sample " + sample.id + " has no text position after the final image for answer scoring");
    }

    const size_t n_decode = result.answer_tokens.size() - 1;
    if (n_decode > 0) {
        eval_text_tokens_collect_logits(
            lctx,
            result.answer_tokens.data(),
            n_decode,
            n_past,
            params.n_batch,
            n_vocab,
            result.prefix_tokens,
            -1,
            result,
            sample.id);
    }

    std::vector<llama_token> post_sequence = post_prompt_tokens;
    post_sequence.insert(post_sequence.end(), result.answer_tokens.begin(), result.answer_tokens.end());
    if (result.score_rows.size() + 1 != post_sequence.size()) {
        throw std::runtime_error("sample " + sample.id + " produced inconsistent T_post score rows");
    }
    const size_t post_prompt_count = post_prompt_tokens.size();
    for (size_t i = 0; i < result.score_rows.size(); ++i) {
        const size_t target_index = i + 1;
        auto & row = result.score_rows[i];
        row.target_token = post_sequence[target_index];
        if (target_index >= post_prompt_count) {
            row.answer_token_index = static_cast<int32_t>(target_index - post_prompt_count);
        }
    }

    const size_t expected_logits = result.score_rows.size() * static_cast<size_t>(n_vocab);
    if (result.logits.size() != expected_logits) {
        throw std::runtime_error("sample " + sample.id + " produced an unexpected number of logits");
    }
    return result;
}

static row_summary summarize_row(const float * logits, int32_t n_vocab, llama_token target) {
    if (target < 0 || target >= n_vocab) {
        throw std::runtime_error("target token is outside the model vocabulary");
    }
    float max_logit = -std::numeric_limits<float>::infinity();
    int32_t top_token = -1;
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error("encountered NaN or Inf in full-vocabulary logits");
        }
        if (top_token < 0 || logits[i] > max_logit) {
            max_logit = logits[i];
            top_token = i;
        }
    }
    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_logit));
    }
    row_summary result;
    result.log_z = static_cast<double>(max_logit) + std::log(sum_exp);
    result.log_p_target = static_cast<double>(logits[target]) - result.log_z;
    result.p_target = std::exp(result.log_p_target);
    result.top_token = top_token;
    return result;
}

static double exact_kl(
        const float * base,
        const row_summary & base_summary,
        const float * quant,
        const row_summary & quant_summary,
        int32_t n_vocab) {
    double value = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double log_p = static_cast<double>(base[i]) - base_summary.log_z;
        const double log_q = static_cast<double>(quant[i]) - quant_summary.log_z;
        const double p = std::exp(log_p);
        value += p * (log_p - log_q);
    }
    return value;
}

static json chunks_to_json(const evaluated_sample & sample) {
    json output = json::array();
    uint64_t token_begin = 0;
    int32_t position_begin = 0;
    for (size_t i = 0; i < sample.chunks.size(); ++i) {
        const auto & chunk = sample.chunks[i];
        size_t post_score_positions = 0;
        for (const auto & row : sample.score_rows) {
            post_score_positions += row.source_chunk_index == static_cast<int32_t>(i);
        }
        json item = {
            {"index", i},
            {"type", chunk_type_name(chunk.type)},
            {"token_begin", token_begin},
            {"token_end", token_begin + chunk.n_tokens},
            {"n_tokens", chunk.n_tokens},
            {"position_begin", position_begin},
            {"position_end", position_begin + chunk.n_pos},
            {"n_positions", chunk.n_pos},
            {"post_score_positions", post_score_positions},
        };
        if (!chunk.id.empty()) {
            item["media_id"] = chunk.id;
        }
        output.push_back(std::move(item));
        token_begin += chunk.n_tokens;
        position_begin += chunk.n_pos;
    }
    return output;
}

static json media_to_json(const evaluated_sample & sample) {
    json output = json::array();
    for (size_t i = 0; i < sample.media.size(); ++i) {
        const auto & media = sample.media[i];
        output.push_back({
            {"index", i},
            {"path", media.path},
            {"media_id", media.id},
            {"width", media.width},
            {"height", media.height},
        });
    }
    return output;
}

static json last_image_boundary_json(const evaluated_sample & sample) {
    uint64_t token_begin = 0;
    int32_t position_begin = 0;
    json output = json::object();
    for (const auto & chunk : sample.chunks) {
        if (chunk.type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            output = {
                {"chunk_type", "image"},
                {"last_token_position", token_begin + chunk.n_tokens - 1},
                {"last_decoder_position", position_begin + chunk.n_pos - 1},
            };
        }
        token_begin += chunk.n_tokens;
        position_begin += chunk.n_pos;
    }
    return output;
}

static json row_location_json(const score_row_descriptor & row, size_t row_index) {
    json output = {
        {"post_token_index", row_index},
        {"score_token_position", row.token_position},
        {"score_decoder_position", row.decoder_position},
        {"target_token_id", row.target_token},
    };
    if (row.source_chunk_index >= 0) {
        output["source_chunk_index"] = row.source_chunk_index;
        output["source"] = "prompt_text_chunk";
    } else {
        output["source_chunk_index"] = nullptr;
        output["source"] = "teacher_forced_answer";
    }
    if (row.answer_token_index >= 0) {
        output["answer_token_index"] = row.answer_token_index;
        output["scope"] = row.answer_token_index == 0 ? "T_first,T_ans,T_post" : "T_ans,T_post";
    } else {
        output["answer_token_index"] = nullptr;
        output["scope"] = "T_post";
    }
    return output;
}

static std::vector<size_t> all_row_indices(const evaluated_sample & sample) {
    std::vector<size_t> indices(sample.score_rows.size());
    std::iota(indices.begin(), indices.end(), 0);
    return indices;
}

static std::vector<size_t> answer_row_indices(const evaluated_sample & sample) {
    std::vector<size_t> indices;
    indices.reserve(sample.answer_tokens.size());
    for (size_t i = 0; i < sample.score_rows.size(); ++i) {
        if (sample.score_rows[i].answer_token_index >= 0) {
            indices.push_back(i);
        }
    }
    if (indices.size() != sample.answer_tokens.size()) {
        throw std::runtime_error("answer score-row count does not match answer token count");
    }
    return indices;
}

static ppl_aggregate aggregate_ppl_rows(
        const std::vector<ppl_row_metrics> & rows,
        const std::vector<size_t> & indices) {
    if (indices.empty()) {
        throw std::runtime_error("cannot aggregate an empty perplexity score scope");
    }
    ppl_aggregate result;
    result.count = indices.size();
    for (size_t index : indices) {
        result.nll += rows.at(index).nll;
        result.gold_p += rows.at(index).gold_p;
    }
    result.nll /= result.count;
    result.gold_p /= result.count;
    return result;
}

static json ppl_aggregate_json(const ppl_aggregate & metrics) {
    return {
        {"score_positions", metrics.count},
        {"nll", metrics.nll},
        {"ppl", std::exp(metrics.nll)},
        {"gold_probability", metrics.gold_p},
        {"finite_ratio", 1.0},
    };
}

static kl_aggregate aggregate_kl_rows(
        const std::vector<kl_row_metrics> & rows,
        const std::vector<size_t> & indices) {
    if (indices.empty()) {
        throw std::runtime_error("cannot aggregate an empty KL score scope");
    }
    kl_aggregate result;
    result.count = indices.size();
    double delta_p2 = 0.0;
    for (size_t index : indices) {
        const auto & row = rows.at(index);
        result.mean_kld += row.kld;
        result.same_top_p += row.same_top;
        result.mean_delta_p += row.delta_p;
        delta_p2 += row.delta_p * row.delta_p;
        result.base_nll += row.base_nll;
        result.quant_nll += row.quant_nll;
        result.base_gold_p += row.base_gold_p;
        result.quant_gold_p += row.quant_gold_p;
    }
    const double count = result.count;
    result.mean_kld /= count;
    result.same_top_p /= count;
    result.mean_delta_p /= count;
    result.rms_delta_p = std::sqrt(delta_p2 / count);
    result.base_nll /= count;
    result.quant_nll /= count;
    result.base_gold_p /= count;
    result.quant_gold_p /= count;
    return result;
}

static json kl_aggregate_json(const kl_aggregate & metrics) {
    return {
        {"score_positions", metrics.count},
        {"mean_kld", metrics.mean_kld},
        {"same_top_p", metrics.same_top_p},
        {"mean_delta_p", metrics.mean_delta_p},
        {"rms_delta_p", metrics.rms_delta_p},
        {"base_nll", metrics.base_nll},
        {"quant_nll", metrics.quant_nll},
        {"delta_nll", metrics.quant_nll - metrics.base_nll},
        {"base_ppl", std::exp(metrics.base_nll)},
        {"quant_ppl", std::exp(metrics.quant_nll)},
        {"ppl_ratio", std::exp(metrics.quant_nll - metrics.base_nll)},
        {"base_gold_probability", metrics.base_gold_p},
        {"quant_gold_probability", metrics.quant_gold_p},
        {"finite_ratio", 1.0},
    };
}

static void add_kl_scope_totals(
        kl_scope_totals & totals,
        const kl_aggregate & aggregate,
        const std::vector<kl_row_metrics> & rows,
        const std::vector<size_t> & indices) {
    totals.item_kld.push_back(aggregate.mean_kld);
    totals.item_same_top.push_back(aggregate.same_top_p);
    totals.item_delta_p.push_back(aggregate.mean_delta_p);
    totals.item_rms_delta_p.push_back(aggregate.rms_delta_p);
    totals.item_base_nll.push_back(aggregate.base_nll);
    totals.item_quant_nll.push_back(aggregate.quant_nll);
    totals.item_base_gold_p.push_back(aggregate.base_gold_p);
    totals.item_quant_gold_p.push_back(aggregate.quant_gold_p);

    for (size_t index : indices) {
        const auto & row = rows.at(index);
        totals.sum_base_nll += row.base_nll;
        totals.sum_quant_nll += row.quant_nll;
        totals.sum_kld += row.kld;
        totals.sum_delta_p += row.delta_p;
        totals.sum_delta_p2 += row.delta_p * row.delta_p;
        totals.sum_base_gold_p += row.base_gold_p;
        totals.sum_quant_gold_p += row.quant_gold_p;
        totals.same_top += row.same_top;
        ++totals.count;
        totals.token_kld.push_back(row.kld);
    }
}

static json ppl_chunk_metrics_json(
        const evaluated_sample & sample,
        const std::vector<ppl_row_metrics> & metrics) {
    json output = json::array();
    for (size_t chunk_index = 0; chunk_index < sample.chunks.size(); ++chunk_index) {
        std::vector<size_t> indices;
        for (size_t i = 0; i < sample.score_rows.size(); ++i) {
            if (sample.score_rows[i].source_chunk_index == static_cast<int32_t>(chunk_index)) {
                indices.push_back(i);
            }
        }
        if (!indices.empty()) {
            output.push_back({
                {"source_chunk_index", chunk_index},
                {"source", "prompt_text_chunk"},
                {"metrics", ppl_aggregate_json(aggregate_ppl_rows(metrics, indices))},
            });
        }
    }
    std::vector<size_t> answer_source_indices;
    for (size_t i = 0; i < sample.score_rows.size(); ++i) {
        if (sample.score_rows[i].source_chunk_index < 0) {
            answer_source_indices.push_back(i);
        }
    }
    if (!answer_source_indices.empty()) {
        output.push_back({
            {"source_chunk_index", nullptr},
            {"source", "teacher_forced_answer"},
            {"metrics", ppl_aggregate_json(aggregate_ppl_rows(metrics, answer_source_indices))},
        });
    }
    return output;
}

static json kl_chunk_metrics_json(
        const evaluated_sample & sample,
        const std::vector<kl_row_metrics> & metrics) {
    json output = json::array();
    for (size_t chunk_index = 0; chunk_index < sample.chunks.size(); ++chunk_index) {
        std::vector<size_t> indices;
        for (size_t i = 0; i < sample.score_rows.size(); ++i) {
            if (sample.score_rows[i].source_chunk_index == static_cast<int32_t>(chunk_index)) {
                indices.push_back(i);
            }
        }
        if (!indices.empty()) {
            output.push_back({
                {"source_chunk_index", chunk_index},
                {"source", "prompt_text_chunk"},
                {"metrics", kl_aggregate_json(aggregate_kl_rows(metrics, indices))},
            });
        }
    }
    std::vector<size_t> answer_source_indices;
    for (size_t i = 0; i < sample.score_rows.size(); ++i) {
        if (sample.score_rows[i].source_chunk_index < 0) {
            answer_source_indices.push_back(i);
        }
    }
    if (!answer_source_indices.empty()) {
        output.push_back({
            {"source_chunk_index", nullptr},
            {"source", "teacher_forced_answer"},
            {"metrics", kl_aggregate_json(aggregate_kl_rows(metrics, answer_source_indices))},
        });
    }
    return output;
}

static json score_ppl_item(
        const vision_ppl_sample & sample,
        const evaluated_sample & evaluated,
        int32_t n_vocab,
        ppl_totals & totals) {
    std::vector<ppl_row_metrics> rows;
    rows.reserve(evaluated.score_rows.size());
    json post_token_metrics = json::array();
    for (size_t i = 0; i < evaluated.score_rows.size(); ++i) {
        const float * row = evaluated.logits.data() + i * static_cast<size_t>(n_vocab);
        const auto & descriptor = evaluated.score_rows[i];
        const row_summary summary = summarize_row(row, n_vocab, descriptor.target_token);
        rows.push_back({-summary.log_p_target, summary.p_target, summary.top_token});
        json token = row_location_json(descriptor, i);
        token["nll"] = rows.back().nll;
        token["gold_probability"] = rows.back().gold_p;
        token["top_token_id"] = rows.back().top_token;
        post_token_metrics.push_back(std::move(token));
    }

    const auto answer_indices = answer_row_indices(evaluated);
    const auto post_indices = all_row_indices(evaluated);
    const std::vector<size_t> first_indices = {answer_indices.front()};
    const ppl_aggregate answer = aggregate_ppl_rows(rows, answer_indices);
    const ppl_aggregate first = aggregate_ppl_rows(rows, first_indices);
    const ppl_aggregate post = aggregate_ppl_rows(rows, post_indices);

    for (size_t index : answer_indices) {
        totals.sum_nll += rows[index].nll;
        ++totals.count;
    }
    totals.item_nll.push_back(answer.nll);

    json answer_token_metrics = json::array();
    for (size_t index : answer_indices) {
        answer_token_metrics.push_back(post_token_metrics.at(index));
    }

    json output = {
        {"type", "sample"},
        {"id", sample.id},
        {"layout_hash", hash_hex(evaluated.layout_hash)},
        {"prefix_tokens", evaluated.prefix_tokens},
        {"prefix_positions", evaluated.prefix_positions},
        {"answer_tokens", evaluated.answer_tokens.size()},
        {"media_chunks", evaluated.media_chunks},
        {"image_tokens", evaluated.image_tokens},
        {"media", media_to_json(evaluated)},
        {"last_image_boundary", last_image_boundary_json(evaluated)},
        {"chunks", chunks_to_json(evaluated)},
        {"primary_scope", "T_ans"},
        {"token_metrics", answer_token_metrics},
        {"post_token_metrics", post_token_metrics},
        {"post_chunk_metrics", ppl_chunk_metrics_json(evaluated, rows)},
        {"metrics", ppl_aggregate_json(answer)},
        {"diagnostics", {
            {"T_first", ppl_aggregate_json(first)},
            {"T_post", ppl_aggregate_json(post)},
        }},
    };
    if (!sample.metadata.empty()) {
        output["metadata"] = sample.metadata;
    }
    return output;
}

static json score_kl_item(
        const vision_ppl_sample & sample,
        const evaluated_sample & evaluated,
        const reference_record & reference,
        int32_t n_vocab,
        kl_totals & totals) {
    std::vector<kl_row_metrics> rows;
    rows.reserve(evaluated.score_rows.size());
    json post_token_metrics = json::array();
    for (size_t i = 0; i < evaluated.score_rows.size(); ++i) {
        const float * base = reference.logits.data() + i * static_cast<size_t>(n_vocab);
        const float * quant = evaluated.logits.data() + i * static_cast<size_t>(n_vocab);
        const auto & descriptor = evaluated.score_rows[i];
        const llama_token target = descriptor.target_token;
        const row_summary base_summary = summarize_row(base, n_vocab, target);
        const row_summary quant_summary = summarize_row(quant, n_vocab, target);
        kl_row_metrics row_metrics;
        row_metrics.kld = exact_kl(base, base_summary, quant, quant_summary, n_vocab);
        row_metrics.base_nll = -base_summary.log_p_target;
        row_metrics.quant_nll = -quant_summary.log_p_target;
        row_metrics.base_gold_p = base_summary.p_target;
        row_metrics.quant_gold_p = quant_summary.p_target;
        row_metrics.delta_p = quant_summary.p_target - base_summary.p_target;
        row_metrics.base_top_token = base_summary.top_token;
        row_metrics.quant_top_token = quant_summary.top_token;
        row_metrics.same_top = base_summary.top_token == quant_summary.top_token;
        rows.push_back(row_metrics);

        json token = row_location_json(descriptor, i);
        token["kld"] = row_metrics.kld;
        token["same_top"] = row_metrics.same_top;
        token["base_top_token_id"] = row_metrics.base_top_token;
        token["quant_top_token_id"] = row_metrics.quant_top_token;
        token["base_nll"] = row_metrics.base_nll;
        token["quant_nll"] = row_metrics.quant_nll;
        token["delta_nll"] = row_metrics.quant_nll - row_metrics.base_nll;
        token["base_gold_probability"] = row_metrics.base_gold_p;
        token["quant_gold_probability"] = row_metrics.quant_gold_p;
        token["delta_p"] = row_metrics.delta_p;
        post_token_metrics.push_back(std::move(token));
    }

    const auto answer_indices = answer_row_indices(evaluated);
    const auto post_indices = all_row_indices(evaluated);
    const std::vector<size_t> first_indices = {answer_indices.front()};
    const kl_aggregate answer = aggregate_kl_rows(rows, answer_indices);
    const kl_aggregate first = aggregate_kl_rows(rows, first_indices);
    const kl_aggregate post = aggregate_kl_rows(rows, post_indices);
    add_kl_scope_totals(totals.answer, answer, rows, answer_indices);
    add_kl_scope_totals(totals.first, first, rows, first_indices);
    add_kl_scope_totals(totals.post, post, rows, post_indices);

    json answer_token_metrics = json::array();
    for (size_t index : answer_indices) {
        answer_token_metrics.push_back(post_token_metrics.at(index));
    }

    json output = {
        {"type", "sample"},
        {"id", sample.id},
        {"layout_hash", hash_hex(evaluated.layout_hash)},
        {"prefix_tokens", evaluated.prefix_tokens},
        {"prefix_positions", evaluated.prefix_positions},
        {"answer_tokens", evaluated.answer_tokens.size()},
        {"media_chunks", evaluated.media_chunks},
        {"image_tokens", evaluated.image_tokens},
        {"media", media_to_json(evaluated)},
        {"last_image_boundary", last_image_boundary_json(evaluated)},
        {"chunks", chunks_to_json(evaluated)},
        {"primary_scope", "T_ans"},
        {"token_metrics", answer_token_metrics},
        {"post_token_metrics", post_token_metrics},
        {"post_chunk_metrics", kl_chunk_metrics_json(evaluated, rows)},
        {"metrics", kl_aggregate_json(answer)},
        {"diagnostics", {
            {"T_first", kl_aggregate_json(first)},
            {"T_post", kl_aggregate_json(post)},
        }},
    };
    if (!sample.metadata.empty()) {
        output["metadata"] = sample.metadata;
    }
    return output;
}

static void write_reference_header(std::ostream & out, int32_t n_vocab, uint64_t n_items) {
    out.write(VISION_PPL_MAGIC, sizeof(VISION_PPL_MAGIC));
    if (!out) {
        throw std::runtime_error("failed writing vision perplexity reference magic");
    }
    write_pod(out, n_vocab);
    write_pod(out, n_items);
}

static void read_reference_header(std::istream & in, int32_t expected_vocab, uint64_t expected_items) {
    char magic[sizeof(VISION_PPL_MAGIC)]{};
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, VISION_PPL_MAGIC, sizeof(magic)) != 0) {
        throw std::runtime_error("invalid vision perplexity reference file magic");
    }
    const int32_t n_vocab = read_pod<int32_t>(in);
    const uint64_t n_items = read_pod<uint64_t>(in);
    if (n_vocab != expected_vocab) {
        throw std::runtime_error(
            "reference vocabulary mismatch: " + std::to_string(n_vocab) + " != " +
            std::to_string(expected_vocab));
    }
    if (n_items != expected_items) {
        throw std::runtime_error(
            "reference sample count mismatch: " + std::to_string(n_items) + " != " +
            std::to_string(expected_items));
    }
}

static void write_reference_record(
        std::ostream & out,
        const vision_ppl_sample & sample,
        const evaluated_sample & evaluated) {
    write_string(out, sample.id);
    write_pod(out, evaluated.layout_hash);
    write_pod(out, evaluated.prefix_tokens);
    write_pod(out, evaluated.prefix_positions);

    const uint32_t n_chunks = static_cast<uint32_t>(evaluated.chunks.size());
    write_pod(out, n_chunks);
    for (const auto & chunk : evaluated.chunks) {
        write_pod(out, chunk.type);
        write_pod(out, chunk.n_tokens);
        write_pod(out, chunk.n_pos);
        write_string(out, chunk.id);
    }

    const uint32_t n_answer = static_cast<uint32_t>(evaluated.answer_tokens.size());
    write_pod(out, n_answer);
    out.write(
        reinterpret_cast<const char *>(evaluated.answer_tokens.data()),
        evaluated.answer_tokens.size() * sizeof(llama_token));

    const uint32_t n_rows = static_cast<uint32_t>(evaluated.score_rows.size());
    write_pod(out, n_rows);
    for (const auto & row : evaluated.score_rows) {
        write_pod(out, row.token_position);
        write_pod(out, row.decoder_position);
        write_pod(out, row.source_chunk_index);
        write_pod(out, row.answer_token_index);
        write_pod(out, row.target_token);
    }
    out.write(
        reinterpret_cast<const char *>(evaluated.logits.data()),
        evaluated.logits.size() * sizeof(float));
    if (!out) {
        throw std::runtime_error("failed writing vision perplexity reference record " + sample.id);
    }
}

static reference_record read_reference_record(std::istream & in, int32_t n_vocab) {
    reference_record record;
    record.id = read_string(in);
    record.layout_hash = read_pod<uint64_t>(in);
    record.prefix_tokens = read_pod<uint64_t>(in);
    record.prefix_positions = read_pod<int32_t>(in);

    const uint32_t n_chunks = read_pod<uint32_t>(in);
    record.chunks.resize(n_chunks);
    for (auto & chunk : record.chunks) {
        chunk.type = read_pod<uint32_t>(in);
        chunk.n_tokens = read_pod<uint64_t>(in);
        chunk.n_pos = read_pod<int32_t>(in);
        chunk.id = read_string(in);
    }

    const uint32_t n_answer = read_pod<uint32_t>(in);
    if (n_answer == 0) {
        throw std::runtime_error("reference record has no answer tokens: " + record.id);
    }
    record.answer_tokens.resize(n_answer);
    in.read(
        reinterpret_cast<char *>(record.answer_tokens.data()),
        record.answer_tokens.size() * sizeof(llama_token));
    if (!in) {
        throw std::runtime_error("unexpected end of reference answer tokens: " + record.id);
    }

    const uint32_t n_rows = read_pod<uint32_t>(in);
    if (n_rows == 0) {
        throw std::runtime_error("reference record has no score rows: " + record.id);
    }
    record.score_rows.resize(n_rows);
    for (auto & row : record.score_rows) {
        row.token_position = read_pod<uint64_t>(in);
        row.decoder_position = read_pod<int32_t>(in);
        row.source_chunk_index = read_pod<int32_t>(in);
        row.answer_token_index = read_pod<int32_t>(in);
        row.target_token = read_pod<llama_token>(in);
    }

    const size_t n_logits = static_cast<size_t>(n_rows) * static_cast<size_t>(n_vocab);
    if (n_vocab <= 0 || n_logits / static_cast<size_t>(n_vocab) != n_rows) {
        throw std::runtime_error("reference logits size overflow: " + record.id);
    }
    record.logits.resize(n_logits);
    in.read(reinterpret_cast<char *>(record.logits.data()), record.logits.size() * sizeof(float));
    if (!in) {
        throw std::runtime_error("unexpected end of reference logits: " + record.id);
    }
    return record;
}

static void verify_reference(
        const vision_ppl_sample & sample,
        const evaluated_sample & evaluated,
        const reference_record & reference) {
    if (reference.id != sample.id) {
        throw std::runtime_error(
            "reference sample id mismatch: " + reference.id + " != " + sample.id);
    }
    if (reference.layout_hash != evaluated.layout_hash ||
        reference.prefix_tokens != evaluated.prefix_tokens ||
        reference.prefix_positions != evaluated.prefix_positions ||
        reference.chunks.size() != evaluated.chunks.size()) {
        throw std::runtime_error("sample " + sample.id + " prompt/image layout differs from reference");
    }
    for (size_t i = 0; i < evaluated.chunks.size(); ++i) {
        const auto & lhs = reference.chunks[i];
        const auto & rhs = evaluated.chunks[i];
        if (lhs.type != rhs.type || lhs.n_tokens != rhs.n_tokens || lhs.n_pos != rhs.n_pos || lhs.id != rhs.id) {
            throw std::runtime_error(
                "sample " + sample.id + " chunk " + std::to_string(i) + " differs from reference");
        }
    }
    if (reference.answer_tokens != evaluated.answer_tokens) {
        throw std::runtime_error("sample " + sample.id + " answer tokens differ from reference");
    }
    if (reference.score_rows.size() != evaluated.score_rows.size()) {
        throw std::runtime_error("sample " + sample.id + " score-row count differs from reference");
    }
    for (size_t i = 0; i < evaluated.score_rows.size(); ++i) {
        const auto & lhs = reference.score_rows[i];
        const auto & rhs = evaluated.score_rows[i];
        if (lhs.token_position != rhs.token_position ||
            lhs.decoder_position != rhs.decoder_position ||
            lhs.source_chunk_index != rhs.source_chunk_index ||
            lhs.answer_token_index != rhs.answer_token_index ||
            lhs.target_token != rhs.target_token) {
            throw std::runtime_error(
                "sample " + sample.id + " score row " + std::to_string(i) + " differs from reference");
        }
    }
}

static double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    if (fraction <= 0.0) {
        return values.front();
    }
    if (fraction >= 1.0) {
        return values.back();
    }
    const double position = fraction * (values.size() - 1);
    const size_t index = static_cast<size_t>(position);
    const double remainder = position - index;
    return values[index] * (1.0 - remainder) + values[std::min(index + 1, values.size() - 1)] * remainder;
}

static double mean(const std::vector<double> & values) {
    if (values.empty()) {
        throw std::runtime_error("cannot calculate the mean of an empty metric vector");
    }
    return std::accumulate(values.begin(), values.end(), 0.0) / values.size();
}

static std::pair<double, double> bootstrap_mean_ci(
        const std::vector<double> & values,
        uint64_t seed) {
    if (values.empty()) {
        throw std::runtime_error("cannot bootstrap an empty metric vector");
    }
    if (values.size() == 1) {
        return {values.front(), values.front()};
    }

    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<size_t> draw(0, values.size() - 1);
    std::vector<double> estimates;
    estimates.reserve(BOOTSTRAP_SAMPLES);
    for (size_t iteration = 0; iteration < BOOTSTRAP_SAMPLES; ++iteration) {
        double value = 0.0;
        for (size_t i = 0; i < values.size(); ++i) {
            value += values[draw(rng)];
        }
        estimates.push_back(value / values.size());
    }
    return {percentile(estimates, 0.025), percentile(estimates, 0.975)};
}

static json ppl_summary_json(const ppl_totals & totals, size_t n_items) {
    const double token_nll = totals.sum_nll / totals.count;
    const double item_nll = mean(totals.item_nll);
    const auto ci = bootstrap_mean_ci(totals.item_nll, 0x564c50504c4e4c4cULL);
    json metrics = {
        {"items", n_items},
        {"score_positions", totals.count},
        {"item_macro_nll", item_nll},
        {"item_macro_ppl", std::exp(item_nll)},
        {"item_macro_nll_ci95", {{"lower", ci.first}, {"upper", ci.second}}},
        {"item_nll_p95", percentile(totals.item_nll, 0.95)},
        {"item_nll_max", percentile(totals.item_nll, 1.0)},
        {"token_micro_nll", token_nll},
        {"token_micro_ppl", std::exp(token_nll)},
        {"finite_ratio", 1.0},
    };
    return {
        {"type", "summary"},
        {"items", n_items},
        {"primary_scope", "T_ans"},
        {"bootstrap_samples", BOOTSTRAP_SAMPLES},
        {"finite_ratio", 1.0},
        {"metrics", metrics},
    };
}

static json kl_scope_summary_json(const kl_scope_totals & totals, uint64_t bootstrap_seed) {
    const double count = totals.count;
    const double item_base_nll = mean(totals.item_base_nll);
    const double item_quant_nll = mean(totals.item_quant_nll);
    const auto ci = bootstrap_mean_ci(totals.item_kld, bootstrap_seed);
    return {
        {"items", totals.item_kld.size()},
        {"score_positions", totals.count},
        {"finite_ratio", 1.0},
        {"mean_kld", mean(totals.item_kld)},
        {"mean_kld_ci95", {{"lower", ci.first}, {"upper", ci.second}}},
        {"item_kld_p95", percentile(totals.item_kld, 0.95)},
        {"item_kld_max", percentile(totals.item_kld, 1.0)},
        {"same_top_p", mean(totals.item_same_top)},
        {"mean_delta_p", mean(totals.item_delta_p)},
        {"rms_delta_p", mean(totals.item_rms_delta_p)},
        {"base_nll", item_base_nll},
        {"quant_nll", item_quant_nll},
        {"delta_nll", item_quant_nll - item_base_nll},
        {"base_ppl", std::exp(item_base_nll)},
        {"quant_ppl", std::exp(item_quant_nll)},
        {"ppl_ratio", std::exp(item_quant_nll - item_base_nll)},
        {"base_gold_probability", mean(totals.item_base_gold_p)},
        {"quant_gold_probability", mean(totals.item_quant_gold_p)},
        {"token_micro_kld", totals.sum_kld / count},
        {"token_micro_same_top_p", static_cast<double>(totals.same_top) / count},
        {"token_micro_mean_delta_p", totals.sum_delta_p / count},
        {"token_micro_rms_delta_p", std::sqrt(totals.sum_delta_p2 / count)},
        {"token_micro_base_nll", totals.sum_base_nll / count},
        {"token_micro_quant_nll", totals.sum_quant_nll / count},
        {"token_micro_base_gold_probability", totals.sum_base_gold_p / count},
        {"token_micro_quant_gold_probability", totals.sum_quant_gold_p / count},
        {"token_kld_p95", percentile(totals.token_kld, 0.95)},
        {"token_kld_max", percentile(totals.token_kld, 1.0)},
    };
}

static json kl_summary_json(const kl_totals & totals, size_t n_items) {
    return {
        {"type", "summary"},
        {"items", n_items},
        {"primary_scope", "T_ans"},
        {"bootstrap_samples", BOOTSTRAP_SAMPLES},
        {"finite_ratio", 1.0},
        {"metrics", kl_scope_summary_json(totals.answer, 0x564c50504c414e53ULL)},
        {"diagnostics", {
            {"T_first", kl_scope_summary_json(totals.first, 0x564c50504c465253ULL)},
            {"T_post", kl_scope_summary_json(totals.post, 0x564c50504c504f53ULL)},
        }},
    };
}

static void log_ppl_summary(const ppl_totals & totals, size_t n_items) {
    const json summary = ppl_summary_json(totals, n_items);
    const auto & metrics = summary.at("metrics");
    LOG("\n====== Vision perplexity statistics ======\n");
    LOG("Scored items          : %zu\n", n_items);
    LOG("Scored answer tokens  : %" PRIu64 "\n", totals.count);
    LOG("Item-macro NLL        : %.8f\n", metrics.at("item_macro_nll").get<double>());
    LOG("Item-macro PPL        : %.8f\n", metrics.at("item_macro_ppl").get<double>());
    LOG("Item NLL P95 / Max    : %.8f / %.8f\n",
        metrics.at("item_nll_p95").get<double>(), metrics.at("item_nll_max").get<double>());
    LOG("Token-micro NLL       : %.8f\n", metrics.at("token_micro_nll").get<double>());
    LOG("Token-micro PPL       : %.8f\n", metrics.at("token_micro_ppl").get<double>());
    LOG("Finite ratio          : 100.000000%%\n");
}

static void log_kl_summary(const kl_totals & totals, size_t n_items) {
    const json summary = kl_summary_json(totals, n_items);
    const auto & metrics = summary.at("metrics");
    const auto & ci = metrics.at("mean_kld_ci95");
    LOG("\n====== Vision KL divergence statistics ======\n");
    LOG("Scored items          : %zu\n", n_items);
    LOG("Scored answer tokens  : %" PRIu64 "\n", totals.answer.count);
    LOG("Mean KLD (item macro) : %.8f\n", metrics.at("mean_kld").get<double>());
    LOG("Bootstrap 95%% CI      : [%.8f, %.8f]\n",
        ci.at("lower").get<double>(), ci.at("upper").get<double>());
    LOG("Item KLD P95 / Max    : %.8f / %.8f\n",
        metrics.at("item_kld_p95").get<double>(), metrics.at("item_kld_max").get<double>());
    LOG("Mean PPL(base)        : %.8f\n", metrics.at("base_ppl").get<double>());
    LOG("Mean PPL(quant)       : %.8f\n", metrics.at("quant_ppl").get<double>());
    LOG("Mean Delta NLL        : %.8f\n", metrics.at("delta_nll").get<double>());
    LOG("Mean PPL ratio        : %.8f\n", metrics.at("ppl_ratio").get<double>());
    LOG("RMS Delta p           : %.8f\n", metrics.at("rms_delta_p").get<double>());
    LOG("Same top p            : %.6f%%\n", 100.0 * metrics.at("same_top_p").get<double>());
    LOG("Token-micro KLD (aux) : %.8f\n", metrics.at("token_micro_kld").get<double>());
    LOG("Finite ratio          : 100.000000%%\n");
}

} // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    ggml_time_init();
    common_init();

    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_VISION_PERPLEXITY, show_additional_info)) {
        return 1;
    }

    try {
        if (params.prompt_file.empty()) {
            show_additional_info(argc, argv);
            throw std::invalid_argument("a JSONL input file is required via -f/--file");
        }
        if (params.mmproj.path.empty()) {
            throw std::invalid_argument("a multimodal projector is required via --mmproj");
        }
        if (params.kl_divergence && params.logits_file.empty()) {
            throw std::invalid_argument("--kl-divergence requires --kl-divergence-base FILE");
        }
        if (params.n_chunks == 0 || params.n_chunks < -1) {
            throw std::invalid_argument("--limit must be a positive integer or -1");
        }
        if (!params.out_file.empty() && !params.logits_file.empty() &&
            fs::absolute(params.out_file).lexically_normal() == fs::absolute(params.logits_file).lexically_normal()) {
            throw std::invalid_argument("JSONL output and reference logits must use different files");
        }
        if (params.enable_reasoning > 0) {
            LOG_WRN(
                "reasoning is enabled; results do not follow the standard direct-answer distribution-fidelity protocol\n");
        }

        const fs::path manifest = fs::weakly_canonical(params.prompt_file);
        if (!fs::is_regular_file(manifest)) {
            throw std::invalid_argument("JSONL input file does not exist: " + manifest.string());
        }
        params.prompt.clear();

        ggml_backend_load_all();
        auto llama_init = common_init_from_params(params);
        if (!llama_init || !llama_init->model() || !llama_init->context()) {
            throw std::runtime_error("failed to initialize the text model");
        }
        llama_model * model = llama_init->model();
        llama_context * lctx = llama_init->context();
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);

        mtmd_context_params mparams = mtmd_context_params_default();
        mparams.use_gpu = params.mmproj_use_gpu;
        mparams.print_timings = true;
        mparams.n_threads = params.cpuparams.n_threads;
        mparams.flash_attn_type = params.flash_attn_type;
        mparams.warmup = params.warmup;
        mparams.image_min_tokens = params.image_min_tokens;
        mparams.image_max_tokens = params.image_max_tokens;
        mparams.batch_max_tokens = params.mtmd_batch_max_tokens;
        mtmd::context_ptr mctx(mtmd_init_from_file(params.mmproj.path.c_str(), model, mparams));
        if (!mctx) {
            throw std::runtime_error("failed to initialize mmproj: " + params.mmproj.path);
        }
        if (!mtmd_support_vision(mctx.get())) {
            throw std::runtime_error("the supplied mmproj does not support visual input");
        }
        if (!mtmd_helper_model_can_chat(lctx, mctx.get())) {
            throw std::runtime_error("the text model/mmproj pair does not support chat templating");
        }

        auto templates = common_chat_templates_init(model, params.chat_template);
        if (!templates) {
            throw std::runtime_error("failed to initialize chat templates");
        }
        const std::string marker = mtmd_get_marker(mctx.get());
        auto samples = load_samples(manifest, params.n_chunks, marker);
        LOG_INF("loaded %zu multimodal dialogue samples from %s\n", samples.size(), manifest.string().c_str());

        std::ofstream jsonl_output;
        if (!params.out_file.empty()) {
            jsonl_output.open(params.out_file);
            if (!jsonl_output) {
                throw std::runtime_error("failed to open JSONL output: " + params.out_file);
            }
        }

        std::ofstream reference_output;
        std::ifstream reference_input;
        if (params.kl_divergence) {
            reference_input.open(params.logits_file, std::ios::binary);
            if (!reference_input) {
                throw std::runtime_error("failed to open reference logits: " + params.logits_file);
            }
            read_reference_header(reference_input, n_vocab, samples.size());
        } else if (!params.logits_file.empty()) {
            reference_output.open(params.logits_file, std::ios::binary);
            if (!reference_output) {
                throw std::runtime_error("failed to open reference logits output: " + params.logits_file);
            }
            write_reference_header(reference_output, n_vocab, samples.size());
            LOG_INF("saving exact FP32 T_post logits to %s\n", params.logits_file.c_str());
        }

        ppl_totals ppl;
        kl_totals kld;
        for (size_t i = 0; i < samples.size(); ++i) {
            const auto & sample = samples[i];
            LOG_INF("evaluating sample %zu/%zu: %s\n", i + 1, samples.size(), sample.id.c_str());
            evaluated_sample evaluated = evaluate_sample(
                lctx, mctx.get(), templates.get(), params, sample);

            json item;
            if (params.kl_divergence) {
                reference_record reference = read_reference_record(reference_input, n_vocab);
                verify_reference(sample, evaluated, reference);
                item = score_kl_item(sample, evaluated, reference, n_vocab, kld);
                const auto & metrics = item.at("metrics");
                LOG("%6zu  id=%s  tok=%zu  KLD=%.8f  dNLL=%+.8f  RMSdp=%.8f  same=%.3f%%\n",
                    i + 1,
                    sample.id.c_str(),
                    evaluated.answer_tokens.size(),
                    metrics.at("mean_kld").get<double>(),
                    metrics.at("delta_nll").get<double>(),
                    metrics.at("rms_delta_p").get<double>(),
                    100.0 * metrics.at("same_top_p").get<double>());
            } else {
                item = score_ppl_item(sample, evaluated, n_vocab, ppl);
                if (reference_output.is_open()) {
                    write_reference_record(reference_output, sample, evaluated);
                }
                const auto & metrics = item.at("metrics");
                LOG("%6zu  id=%s  tok=%zu  NLL=%.8f  PPL=%.8f\n",
                    i + 1,
                    sample.id.c_str(),
                    evaluated.answer_tokens.size(),
                    metrics.at("nll").get<double>(),
                    metrics.at("ppl").get<double>());
            }
            if (jsonl_output.is_open()) {
                jsonl_output << item.dump() << '\n';
            }
        }

        if (reference_input.is_open() && reference_input.peek() != std::char_traits<char>::eof()) {
            throw std::runtime_error("reference logits file contains trailing records or bytes");
        }

        json summary;
        if (params.kl_divergence) {
            log_kl_summary(kld, samples.size());
            summary = kl_summary_json(kld, samples.size());
        } else {
            log_ppl_summary(ppl, samples.size());
            summary = ppl_summary_json(ppl, samples.size());
        }
        summary["run"] = {
            {"build_info", llama_build_info()},
            {"mode", params.kl_divergence ? "kl" : params.logits_file.empty() ? "ppl" : "reference"},
            {"text_model", file_metadata(params.model.path)},
            {"mmproj", file_metadata(params.mmproj.path)},
            {"manifest", manifest.string()},
            {"reference_logits", params.logits_file},
            {"exact_full_vocab", true},
            {"reference_logit_dtype", "f32"},
            {"direct_answer", params.enable_reasoning <= 0},
            {"jinja", params.use_jinja},
            {"context_size", llama_n_ctx(lctx)},
            {"batch_size", params.n_batch},
            {"ubatch_size", params.n_ubatch},
            {"cache_type_k", ggml_type_name(params.cache_type_k)},
            {"cache_type_v", ggml_type_name(params.cache_type_v)},
            {"flash_attention", llama_flash_attn_type_name(params.flash_attn_type)},
            {"mmproj_offload", params.mmproj_use_gpu},
            {"image_min_tokens", params.image_min_tokens},
            {"image_max_tokens", params.image_max_tokens},
            {"mtmd_batch_max_tokens", params.mtmd_batch_max_tokens},
        };
        if (jsonl_output.is_open()) {
            jsonl_output << summary.dump() << '\n';
            jsonl_output.flush();
            if (!jsonl_output) {
                throw std::runtime_error("failed while writing JSONL output: " + params.out_file);
            }
        }
        if (reference_output.is_open()) {
            reference_output.flush();
            if (!reference_output) {
                throw std::runtime_error("failed while writing reference logits: " + params.logits_file);
            }
        }
        llama_perf_context_print(lctx);
        return 0;
    } catch (const std::exception & error) {
        LOG_ERR("llama-vision-perplexity: %s\n", error.what());
        return 1;
    }
}
