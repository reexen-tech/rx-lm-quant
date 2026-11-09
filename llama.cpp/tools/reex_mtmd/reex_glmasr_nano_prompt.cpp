#include "reex_glmasr_nano_prompt.h"

#ifdef REEX_AUDIO_ADAPTERS

#include "gguf.h"
#include "hash/hash.h"
#include "llama.h"
#include "reex_audio_quant_plan.h"
#include "../../src/llama-reex-ftype.h"
#include "../../src/reex/llama-reex-audio-model.h"
#include "../../vendor/nlohmann/json.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

namespace {

[[noreturn]] void invalid(const std::string & message) {
    throw std::runtime_error("modern audio prompt contract: " + message);
}

std::string audio_string(const gguf_context * metadata, const std::string & key) {
    const int64_t index = gguf_find_key(metadata, key.c_str());
    if (index < 0 || gguf_get_kv_type(metadata, index) != GGUF_TYPE_STRING) {
        invalid("missing or invalid audio string field " + key);
    }
    return gguf_get_val_str(metadata, index);
}

std::string model_string(const llama_model * model, const std::string & key) {
    const int32_t size = llama_model_meta_val_str(model, key.c_str(), nullptr, 0);
    if (size < 0) {
        invalid("missing text field " + key);
    }
    std::vector<char> buffer(static_cast<size_t>(size) + 1);
    if (llama_model_meta_val_str(model, key.c_str(), buffer.data(), buffer.size()) != size) {
        invalid("cannot read text field " + key);
    }
    return std::string(buffer.data(), static_cast<size_t>(size));
}

bool is_digest(const std::string & value) {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](char ch) {
        return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
    });
}

void require_token(const llama_vocab * vocab, const char * piece, llama_token expected) {
    llama_token tokens[2] = {};
    const int32_t size = llama_tokenize(vocab, piece, static_cast<int32_t>(std::strlen(piece)),
                                      tokens, 2, false, true);
    if (size != 1 || tokens[0] != expected ||
            !(llama_vocab_get_attr(vocab, expected) & LLAMA_TOKEN_ATTR_CONTROL)) {
        invalid(std::string("actual tokenizer token mismatch for ") + piece);
    }
}

} // namespace

void reex_glmasr_nano_validate_pair_fields(
        const gguf_context * audio, const reex_glmasr_text_metadata & text_field) {
    if (!audio || !text_field) {
        invalid("audio metadata and text metadata reader are required");
    }
    const std::string prefix = "reex.glmasr.";
    const std::string audio_storage = audio_string(audio, prefix + "storage_dtype");
    const std::string text_storage = text_field(prefix + "storage_dtype");
    const std::set<std::string> supported_storage {"bf16", "q8_0_64", "q4_0_64"};
    if (!supported_storage.count(audio_storage) || !supported_storage.count(text_storage)) {
        invalid("unsupported current audio/text storage dtype");
    }
    const bool quantized = reex_audio_quant_plan_present(audio);
    if (quantized) {
        reex_audio_quant_plan_validate_metadata(audio);
        const std::string expected_storage = audio_string(audio, "reex.audio.quant.mode") == "w4a8" ?
            "q4_0_64" : "q8_0_64";
        if (audio_storage != expected_storage ||
                audio_string(audio, prefix + "source_storage_dtype") != "bf16") {
            invalid("incompatible quantized artifact or source storage dtype");
        }
    }
    if (!quantized && audio_storage != "bf16") {
        invalid("quantized audio storage requires a validated audio quant plan");
    }
    if (text_storage != "bf16" && text_field(prefix + "source_storage_dtype") != "bf16") {
        invalid("incompatible quantized text source storage dtype");
    }
    if (text_storage != "bf16") {
#ifndef GGML_USE_REEX_Q64
        invalid("quantized text requires a GGML_USE_REEX_Q64 build");
#endif
#ifndef GGML_REEX_BF16_SCALE
        invalid("quantized text requires a GGML_REEX_BF16_SCALE build");
#endif
    }
    const int64_t version = gguf_find_key(audio, (prefix + "contract_version").c_str());
    if (version < 0 || gguf_get_kv_type(audio, version) != GGUF_TYPE_UINT32 ||
            gguf_get_val_u32(audio, version) != 1 || text_field(prefix + "contract_version") != "1") {
        invalid("unsupported pair contract version");
    }
    for (const auto & expected : std::vector<std::pair<std::string, std::string>> {
            {"architecture", "GlmAsrForConditionalGeneration"},
            {"required_runtime", "REEX_GLM_ASR_NANO"}}) {
        if (audio_string(audio, prefix + expected.first) != expected.second ||
                text_field(prefix + expected.first) != expected.second) {
            invalid("incompatible pair field " + expected.first);
        }
    }
    if (audio_string(audio, prefix + "role") != "audio" || text_field(prefix + "role") != "text") {
        invalid("incorrect audio/text role");
    }
    for (const char * field : {"source_sha256", "weights_sha256", "pair_id", "config_sha256",
            "tokenizer_sha256", "tokenizer_config_sha256", "processor_sha256",
            "chat_template_sha256", "generation_config_sha256"}) {
        const std::string key = prefix + field;
        const std::string audio_value = audio_string(audio, key);
        const std::string text_value = text_field(key);
        if (!is_digest(audio_value) || !is_digest(text_value) || audio_value != text_value) {
            invalid("missing, invalid, or mismatched pair digest " + key);
        }
    }
    const std::string canonical = "{\"architecture\":\"GlmAsrForConditionalGeneration\",\"contract_version\":1,"
        "\"required_runtime\":\"REEX_GLM_ASR_NANO\",\"source_sha256\":\"" +
        audio_string(audio, prefix + "source_sha256") + "\",\"storage_dtype\":\"bf16\"}";
    if (hash_sha256_hex(canonical.data(), canonical.size()) != audio_string(audio, prefix + "pair_id")) {
        invalid("pair ID disagrees with declared source/storage contract");
    }
}

void reex_glmasr_nano_validate_text_pair(const char * audio_path, const llama_model * text_model) {
    if (!audio_path || !text_model) {
        invalid("a paired text model is required");
    }
    gguf_init_params params{};
    params.no_alloc = true;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> audio(gguf_init_from_file(audio_path, params), gguf_free);
    if (!audio) {
        invalid("cannot read audio metadata");
    }
    reex_glmasr_nano_validate_pair_fields(audio.get(), [&](const std::string & key) {
        return model_string(text_model, key);
    });
    const std::string storage = model_string(text_model, "reex.glmasr.storage_dtype");
    const uint32_t file_type = storage == "bf16" ? LLAMA_FTYPE_MOSTLY_BF16 :
        storage == "q8_0_64" ? LLAMA_FTYPE_MOSTLY_Q8_0_64 : LLAMA_FTYPE_MOSTLY_Q4_0_64;
    if (model_string(text_model, "general.file_type") != std::to_string(file_type)) {
        invalid("current text file type disagrees with storage dtype");
    }
    llama_reex_glmasr_validate_text_storage(text_model, storage.c_str());
    if (model_string(text_model, "general.architecture") != "llama" ||
            model_string(text_model, "llama.embedding_length") != "2048" ||
            (llama_model_n_embd_inp(text_model) != 0 && llama_model_n_embd_inp(text_model) != 2048) ||
            reex_glmasr_nano_text_context(text_model) != 8192) {
        invalid("actual decoder architecture/dimensions disagree with audio contract");
    }
    const llama_vocab * vocab = llama_model_get_vocab(text_model);
    if (!vocab || llama_vocab_n_tokens(vocab) != 59264 ||
            llama_vocab_get_add_bos(vocab) || llama_vocab_get_add_eos(vocab)) {
        invalid("actual tokenizer size or automatic special-token policy mismatch");
    }
    nlohmann::json token_order = nlohmann::json::array();
    for (llama_token token = 0; token < llama_vocab_n_tokens(vocab); ++token) {
        const char * piece = llama_vocab_get_text(vocab, token);
        if (!piece) {
            invalid("actual tokenizer contains a missing token string");
        }
        token_order.push_back(piece);
    }
    const std::string vocabulary = token_order.dump(-1, ' ', false, nlohmann::json::error_handler_t::strict);
    if (hash_sha256_hex(vocabulary.data(), vocabulary.size()) !=
            "06863d0c7f868974e264f8d5605b6698084cf563a16359cc404c8f3255e97a5f") {
        invalid("actual tokenizer token-ID order differs from the supported source vocabulary");
    }
    require_token(vocab, "<|endoftext|>", 59246);
    require_token(vocab, "<|user|>", 59253);
    require_token(vocab, "<|observation|>", 59255);
    require_token(vocab, "<|pad|>", 59260);
    require_token(vocab, "<|begin_of_audio|>", 59261);
    require_token(vocab, "<|end_of_audio|>", 59262);
    const std::set<llama_token> stops {59246, 59253, 59255};
    for (llama_token token = 0; token < llama_vocab_n_tokens(vocab); ++token) {
        if (llama_vocab_is_eog(vocab, token) != (stops.count(token) != 0)) {
            invalid("actual tokenizer generation-stop set mismatch");
        }
    }
    const char * chat_template = llama_model_chat_template(text_model, nullptr);
    if (!chat_template || hash_sha256_hex(chat_template, std::strlen(chat_template)) !=
            audio_string(audio.get(), "reex.glmasr.chat_template_sha256")) {
        invalid("actual decoder chat template does not match the paired template identity");
    }
}

int32_t reex_glmasr_nano_text_context(const llama_model * text_model) {
    if (!text_model || model_string(text_model, "llama.context_length") != "8192") {
        invalid("actual decoder context metadata mismatch");
    }
    const int32_t runtime = llama_model_n_ctx_train(text_model);
    if (runtime != 0 && runtime != 8192) {
        invalid("actual decoder context disagrees with loaded metadata");
    }
    return 8192;
}

std::string reex_glmasr_nano_normalize_prompt(const std::string & rendered, const std::string & marker) {
    if (marker.empty() || marker.find("<|pad|>") != std::string::npos ||
            marker.find("<|begin_of_audio|>") != std::string::npos ||
            marker.find("<|end_of_audio|>") != std::string::npos) {
        invalid("invalid media marker");
    }
    const std::string span = "<|begin_of_audio|><|pad|><|end_of_audio|>";
    std::string result;
    size_t begin = 0;
    while (true) {
        const size_t next = rendered.find(span, begin);
        result.append(rendered, begin, next == std::string::npos ? next : next - begin);
        if (next == std::string::npos) {
            break;
        }
        result += marker;
        begin = next + span.size();
    }
    for (const char * reserved : {"<|pad|>", "<|begin_of_audio|>", "<|end_of_audio|>"}) {
        if (result.find(reserved) != std::string::npos) {
            invalid("audio tokens must occur as one complete unexpanded template span");
        }
    }
    return result;
}

void reex_audio_require_context(size_t positions, int64_t n_past, uint64_t n_ctx, size_t reserve) {
    if (n_past < 0 || n_ctx == 0 || static_cast<uint64_t>(n_past) > n_ctx ||
            positions > n_ctx - static_cast<uint64_t>(n_past) ||
            reserve > n_ctx - static_cast<uint64_t>(n_past) - positions) {
        invalid("decoder context limit exceeded (prompt, previous positions, and reserved output)");
    }
}

#endif
