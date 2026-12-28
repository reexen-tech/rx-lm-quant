#include "reex_glmasr_nano_prompt.h"

#include "gguf.h"
#include "../../vendor/hash/hash.h"
#include "../../vendor/nlohmann/json.hpp"

#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>

using json = nlohmann::ordered_json;

namespace {

const std::string prefix = "reex.glmasr.";

std::map<std::string, std::string> metadata() {
    std::map<std::string, std::string> result {
        {"contract_version", "1"}, {"architecture", "GlmAsrForConditionalGeneration"},
        {"storage_dtype", "bf16"}, {"required_runtime", "REEX_GLM_ASR_NANO"}, {"role", "text"}};
    for (const char * field : {"source_sha256", "weights_sha256", "config_sha256", "tokenizer_sha256",
            "tokenizer_config_sha256", "processor_sha256", "chat_template_sha256", "generation_config_sha256"}) {
        result[field] = std::string(64, 'a');
    }
    const std::string canonical = "{\"architecture\":\"GlmAsrForConditionalGeneration\",\"contract_version\":1,"
        "\"required_runtime\":\"REEX_GLM_ASR_NANO\",\"source_sha256\":\"" + result.at("source_sha256") +
        "\",\"storage_dtype\":\"bf16\"}";
    result["pair_id"] = hash_sha256_hex(canonical.data(), canonical.size());
    return result;
}

using gguf_ptr = std::unique_ptr<gguf_context, decltype(&gguf_free)>;

gguf_ptr audio_metadata(const std::map<std::string, std::string> & fields) {
    gguf_ptr result(gguf_init_empty(), gguf_free);
    gguf_set_val_u32(result.get(), "general.file_type", LLAMA_FTYPE_MOSTLY_BF16);
    for (const auto & field : fields) {
        const std::string key = prefix + field.first;
        if (field.first == "contract_version") {
            gguf_set_val_u32(result.get(), key.c_str(), 1);
        } else {
            gguf_set_val_str(result.get(), key.c_str(), field.first == "role" ? "audio" : field.second.c_str());
        }
    }
    return result;
}

void check_pair(const gguf_context * audio, const std::map<std::string, std::string> & fields) {
    reex_glmasr_nano_validate_pair_fields(audio, [&](const std::string & key) {
        const auto found = fields.find(key.substr(prefix.size()));
        if (found == fields.end()) {
            throw std::runtime_error("missing text metadata " + key);
        }
        return found->second;
    });
}

} // namespace

int main() {
    json cases = json::array();
    auto test = [&](const std::string & name, bool reject, const std::function<void()> & action) {
        bool rejected = false;
        std::string reason;
        try {
            action();
        } catch (const std::exception & error) {
            rejected = true;
            reason = error.what();
        }
        cases.push_back({{"name", name}, {"expected_reject", reject}, {"rejected", rejected},
                         {"reason", reason}, {"passed", rejected == reject}});
    };
    const auto good = metadata();
    const auto audio = audio_metadata(good);
    test("complete_pair", false, [&] { check_pair(audio.get(), good); });
    for (const std::string storage : {"q8_0_64", "q4_0_64"}) {
        test("text_" + storage + "_same_bf16_origin", false, [&] {
            auto quantized = good;
            quantized["storage_dtype"] = storage;
            quantized["source_storage_dtype"] = "bf16";
            check_pair(audio.get(), quantized);
        });
        test("text_" + storage + "_missing_source_storage", true, [&] {
            auto quantized = good;
            quantized["storage_dtype"] = storage;
            check_pair(audio.get(), quantized);
        });
        test("text_" + storage + "_wrong_source_storage", true, [&] {
            auto quantized = good;
            quantized["storage_dtype"] = storage;
            quantized["source_storage_dtype"] = "q8_0_64";
            check_pair(audio.get(), quantized);
        });
    }
    for (const auto & field : good) {
        test("missing_text_" + field.first, true, [&] {
            auto changed = good;
            changed.erase(field.first);
            check_pair(audio.get(), changed);
        });
        test("changed_text_" + field.first, true, [&] {
            auto changed = good;
            changed[field.first] = field.second == "1" ? "2" : std::string(64, 'b');
            check_pair(audio.get(), changed);
        });
        test("missing_audio_" + field.first, true, [&] {
            auto changed = audio_metadata(good);
            gguf_remove_key(changed.get(), (prefix + field.first).c_str());
            check_pair(changed.get(), good);
        });
        test("wrong_audio_type_" + field.first, true, [&] {
            auto changed = audio_metadata(good);
            if (field.first == "contract_version") {
                gguf_set_val_str(changed.get(), (prefix + field.first).c_str(), "1");
            } else {
                gguf_set_val_u32(changed.get(), (prefix + field.first).c_str(), 1);
            }
            check_pair(changed.get(), good);
        });
    }
    test("coordinated_forged_pair_id", true, [&] {
        auto changed = good;
        changed["pair_id"] = std::string(64, 'b');
        auto wrong_audio = audio_metadata(changed);
        check_pair(wrong_audio.get(), changed);
    });
    test("null_audio", true, [&] { check_pair(nullptr, good); });
    test("null_model", true, [&] { reex_glmasr_nano_validate_text_pair("unused", nullptr); });

    const std::string span = "<|begin_of_audio|><|pad|><|end_of_audio|>";
    auto normalize = [&](const std::string & input, const std::string & expected) {
        if (reex_glmasr_nano_normalize_prompt(input, "<media>") != expected) {
            throw std::runtime_error("unexpected normalized prompt");
        }
    };
    test("normalize_plain_text", false, [&] { normalize("plain text", "plain text"); });
    test("normalize_marker", false, [&] { normalize("before<media>after", "before<media>after"); });
    test("normalize_typed_audio", false, [&] { normalize("before" + span + "after", "before<media>after"); });
    test("normalize_multiple_audio", false, [&] { normalize(span + " between " + span, "<media> between <media>"); });
    for (const std::string & invalid_prompt : {"<|pad|>", "<|begin_of_audio|>", "<|end_of_audio|>",
            "<|begin_of_audio|><|pad|><|pad|><|end_of_audio|>",
            "<|begin_of_audio|><|pad|> <|end_of_audio|>"}) {
        test("reject_reserved_" + invalid_prompt, true, [&] {
            reex_glmasr_nano_normalize_prompt(invalid_prompt, "<media>");
        });
    }
    test("reject_empty_marker", true, [&] { reex_glmasr_nano_normalize_prompt(span, ""); });
    test("reject_reserved_marker", true, [&] { reex_glmasr_nano_normalize_prompt(span, "<|pad|>"); });

    test("context_exact", false, [&] { reex_audio_require_context(8192, 0, 8192); });
    test("context_reserve_exact", false, [&] { reex_audio_require_context(8190, 1, 8192, 1); });
    test("context_empty", false, [&] { reex_audio_require_context(0, 0, 1, 1); });
    test("context_runtime_smaller", true, [&] { reex_audio_require_context(257, 0, 256); });
    test("context_prompt_too_long", true, [&] { reex_audio_require_context(8193, 0, 8192); });
    test("context_reserve_too_long", true, [&] { reex_audio_require_context(8192, 0, 8192, 1); });
    test("context_past_too_long", true, [&] { reex_audio_require_context(1, 8192, 8192); });
    test("context_negative_past", true, [&] { reex_audio_require_context(0, -1, 8192); });
    test("context_zero", true, [&] { reex_audio_require_context(0, 0, 0); });
    test("context_positions_overflow", true, [&] {
        reex_audio_require_context(std::numeric_limits<size_t>::max(), 1, 8192);
    });
    test("context_reserve_overflow", true, [&] {
        reex_audio_require_context(1, 1, 8192, std::numeric_limits<size_t>::max());
    });
    size_t failures = 0;
    for (const auto & result : cases) {
        failures += !result.at("passed").get<bool>();
    }
    std::cout << json{{"cases", cases}, {"count", cases.size()}, {"failures", failures}}.dump(2) << '\n';
    return failures ? 1 : 0;
}
