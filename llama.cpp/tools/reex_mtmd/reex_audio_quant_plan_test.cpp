#include "reex_audio_quant_plan.h"
#include "reex_glmasr_nano_loader.h"
#include "reex_glmasr_nano_prompt.h"

#include "ggml.h"
#include "gguf.h"
#include "../../vendor/hash/hash.h"

#include <array>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const std::string prefix = "reex.audio.quant.";
const std::array<const char *, 9> columns = {{
    "tensor_names", "tensor_roles", "source_types", "tensor_types", "logical_shapes", "stored_shapes",
    "reasons", "source_payload_sha256", "payload_sha256",
}};

struct model_metadata {
    gguf_context * metadata = nullptr;
    ggml_context * tensors = nullptr;

    explicit model_metadata(const char * path) {
        metadata = gguf_init_from_file(path, {true, &tensors});
        if (!metadata || !tensors) {
            throw std::runtime_error("cannot read input GGUF metadata");
        }
    }
    ~model_metadata() {
        gguf_free(metadata);
        ggml_free(tensors);
    }
};

void require(bool condition, const std::string & reason) {
    if (!condition) {
        throw std::runtime_error(reason);
    }
}

std::vector<std::string> array(const gguf_context * metadata, const char * field) {
    const int64_t id = gguf_find_key(metadata, (prefix + field).c_str());
    std::vector<std::string> result;
    for (size_t row = 0; row < gguf_get_arr_n(metadata, id); ++row) {
        result.emplace_back(gguf_get_arr_str(metadata, id, row));
    }
    return result;
}

void set_array(gguf_context * metadata, const char * field, const std::vector<std::string> & values) {
    std::vector<const char *> pointers;
    for (const auto & value : values) {
        pointers.push_back(value.c_str());
    }
    gguf_set_arr_str(metadata, (prefix + field).c_str(), pointers.data(), pointers.size());
}

void update_digest(gguf_context * metadata) {
    std::string canonical = "reex-audio-quant-plan-v1\n";
    for (const char * field : {"modality", "mode", "block_size", "scale_dtype", "fallback_dtype", "pad",
            "weight_quantization", "source_bf16_audio_sha256", "source_bf16_text_sha256"}) {
        const int64_t id = gguf_find_key(metadata, (prefix + field).c_str());
        const gguf_type type = gguf_get_kv_type(metadata, id);
        canonical += type == GGUF_TYPE_STRING ? gguf_get_val_str(metadata, id) :
            type == GGUF_TYPE_BOOL ? (gguf_get_val_bool(metadata, id) ? "1" : "0") :
            std::to_string(gguf_get_val_u32(metadata, id));
        canonical += '\n';
    }
    std::array<std::vector<std::string>, 9> records;
    for (size_t column = 0; column < columns.size(); ++column) {
        records[column] = array(metadata, columns[column]);
    }
    std::map<std::string, size_t> ordered;
    for (size_t row = 0; row < records[0].size(); ++row) {
        ordered.emplace(records[0][row], row);
    }
    for (const auto & item : ordered) {
        for (size_t column = 0; column < columns.size(); ++column) {
            canonical += records[column][item.second];
            canonical += column + 1 == columns.size() ? '\n' : '\t';
        }
    }
    gguf_set_val_str(metadata, (prefix + "plan_sha256").c_str(),
        hash_sha256_hex(canonical.data(), canonical.size()).c_str());
}

struct checks {
    int passed = 0;
    int failed = 0;

    void test(const std::string & name, const std::function<void()> & action) {
        try {
            action();
            std::cout << "PASS " << name << '\n';
            ++passed;
        } catch (const std::exception & error) {
            std::cerr << "FAIL " << name << ": " << error.what() << '\n';
            ++failed;
        }
    }

    void reject(const std::string & name, const std::function<void()> & action) {
        test(name, [&] {
            try {
                action();
            } catch (const std::runtime_error & error) {
                std::cout << "REJECT " << name << ": " << error.what() << '\n';
                return;
            }
            throw std::runtime_error("negative control was accepted");
        });
    }
};

} // namespace

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::cerr << "usage: reex-audio-quant-plan-test Q8_AUDIO_GGUF BF16_TEXT_GGUF\n";
        return 2;
    }
    checks check;
    const char * audio_path = argv[1];
    model_metadata text(argv[2]);
    auto text_field = [&](const std::string & name) {
        const int64_t id = gguf_find_key(text.metadata, name.c_str());
        require(id >= 0, "missing text metadata");
        if (gguf_get_kv_type(text.metadata, id) == GGUF_TYPE_STRING) {
            return std::string(gguf_get_val_str(text.metadata, id));
        }
        return std::to_string(gguf_get_val_u32(text.metadata, id));
    };
    check.test("real-q8-plan-types-shapes-flags-and-source-pair", [&] {
        model_metadata audio(audio_path);
        reex_glmasr_nano_validate(audio.metadata, audio.tensors);
        reex_glmasr_nano_validate_pair_fields(audio.metadata, text_field);
        size_t quantized = 0;
        size_t retained = 0;
        for (int64_t id = 0; id < gguf_get_n_tensors(audio.metadata); ++id) {
            const ggml_tensor * tensor = ggml_get_tensor(audio.tensors, gguf_get_tensor_name(audio.metadata, id));
            if (tensor->type == GGML_TYPE_Q8_0_64) {
                require(tensor->flags & GGML_TENSOR_FLAG_REEX_VISION_Q64, "Q8 target was not marked");
                ++quantized;
            } else {
                require(tensor->type == GGML_TYPE_BF16 && !(tensor->flags & GGML_TENSOR_FLAG_REEX_VISION_Q64),
                    "retained tensor entered strict target set");
                ++retained;
            }
        }
        require(quantized == 194 && retained == 296, "current checkpoint inventory changed");
    });
    check.test("all-real-payload-sha256-and-stream-position", [&] {
        model_metadata audio(audio_path);
        std::ifstream source(audio_path, std::ios::binary);
        source.seekg(17);
        reex_glmasr_nano_validate_payload_extent(audio.metadata, source);
        require(source.tellg() == std::streampos(17), "payload verifier moved read position");
    });
    auto mutate = [&](const std::string & name, const std::function<void(model_metadata &)> & action) {
        check.reject(name, [&] {
            model_metadata audio(audio_path);
            action(audio);
            reex_glmasr_nano_validate(audio.metadata, audio.tensors);
        });
    };
    std::vector<std::string> mandatory;
    {
        model_metadata audio(audio_path);
        for (int64_t id = 0; id < gguf_get_n_kv(audio.metadata); ++id) {
            const std::string name = gguf_get_key(audio.metadata, id);
            if (reex_audio_quant_plan_metadata_key(name)) {
                mandatory.push_back(name);
            }
        }
    }
    for (const auto & name : mandatory) {
        mutate("missing-" + name, [&](model_metadata & audio) { gguf_remove_key(audio.metadata, name.c_str()); });
        mutate("wrong-type-" + name, [&](model_metadata & audio) {
            gguf_set_val_f64(audio.metadata, name.c_str(), 1.0);
        });
    }
    for (const auto & item : std::map<std::string, std::string> {
            {"modality", "vision"}, {"mode", "w8w4a8"}, {"scale_dtype", "fp16"},
            {"fallback_dtype", "f16"}, {"weight_quantization", "gptq"},
            {"source_bf16_audio_sha256", "invalid"}, {"source_bf16_text_sha256", "invalid"},
            {"plan_sha256", std::string(64, '0')}}) {
        mutate("bad-policy-" + item.first, [&](model_metadata & audio) {
            gguf_set_val_str(audio.metadata, (prefix + item.first).c_str(), item.second.c_str());
        });
    }
    mutate("unknown-schema", [&](model_metadata & audio) {
        gguf_set_val_u32(audio.metadata, (prefix + "schema_version").c_str(), 2);
    });
    mutate("wrong-block", [&](model_metadata & audio) {
        gguf_set_val_u32(audio.metadata, (prefix + "block_size").c_str(), 32);
    });
    mutate("padding-not-enabled", [&](model_metadata & audio) {
        gguf_set_val_bool(audio.metadata, (prefix + "pad").c_str(), true);
    });
    mutate("vision-modality", [&](model_metadata & audio) {
        gguf_set_val_bool(audio.metadata, "clip.has_vision_encoder", true);
    });
    mutate("audio-modality-missing", [&](model_metadata & audio) {
        gguf_set_val_bool(audio.metadata, "clip.has_audio_encoder", false);
    });
    mutate("unknown-plan-field", [&](model_metadata & audio) {
        gguf_set_val_str(audio.metadata, (prefix + "unknown").c_str(), "value");
    });
    mutate("vision-schema-not-reused", [&](model_metadata & audio) {
        gguf_set_val_u32(audio.metadata, "reex.vision.quant.schema_version", 1);
    });
    mutate("quantized-cannot-pretend-bf16", [&](model_metadata & audio) {
        gguf_set_val_u32(audio.metadata, "general.file_type", 32);
        gguf_set_val_str(audio.metadata, "reex.glmasr.storage_dtype", "bf16");
    });
    mutate("q8-payload-without-plan", [&](model_metadata & audio) {
        for (const auto & name : mandatory) {
            gguf_remove_key(audio.metadata, name.c_str());
        }
    });
    mutate("actual-type-differs-from-plan", [&](model_metadata & audio) {
        const auto names = array(audio.metadata, "tensor_names");
        const auto types = array(audio.metadata, "tensor_types");
        for (size_t row = 0; row < names.size(); ++row) {
            if (types[row] == "Q8_0_64") {
                ggml_get_tensor(audio.tensors, names[row].c_str())->type = GGML_TYPE_BF16;
                break;
            }
        }
    });
    for (const auto & item : std::map<std::string, std::string> {
            {"source_types", "F16"}, {"tensor_types", "F16"}, {"tensor_roles", "unknown"},
            {"reasons", "undeclared-fallback"}, {"logical_shapes", "0"},
            {"stored_shapes", "129,1280"}, {"payload_sha256", "invalid"}}) {
        mutate("bad-record-" + item.first, [&](model_metadata & audio) {
            auto values = array(audio.metadata, item.first.c_str());
            values[0] = item.second;
            set_array(audio.metadata, item.first.c_str(), values);
            update_digest(audio.metadata);
        });
    }
    mutate("shape-product-overflow", [&](model_metadata & audio) {
        auto values = array(audio.metadata, "stored_shapes");
        values[0] = "9223372036854775744,2";
        set_array(audio.metadata, "stored_shapes", values);
        update_digest(audio.metadata);
    });
    mutate("duplicate-plan-name", [&](model_metadata & audio) {
        auto values = array(audio.metadata, "tensor_names");
        values[1] = values[0];
        set_array(audio.metadata, "tensor_names", values);
    });
    mutate("missing-plan-record", [&](model_metadata & audio) {
        auto values = array(audio.metadata, "tensor_names");
        values.pop_back();
        set_array(audio.metadata, "tensor_names", values);
    });
    mutate("retained-tensor-cannot-have-strict-flag", [&](model_metadata & audio) {
        ggml_get_tensor(audio.tensors, "a.conv1d.1.bias")->flags |= GGML_TENSOR_FLAG_REEX_VISION_Q64;
    });
    check.reject("different-current-payload-with-valid-plan-digest", [&] {
        model_metadata audio(audio_path);
        auto values = array(audio.metadata, "payload_sha256");
        const auto types = array(audio.metadata, "tensor_types");
        for (size_t row = 0; row < values.size(); ++row) {
            if (types[row] == "Q8_0_64") {
                values[row] = std::string(64, '0');
                break;
            }
        }
        set_array(audio.metadata, "payload_sha256", values);
        update_digest(audio.metadata);
        reex_glmasr_nano_validate(audio.metadata, audio.tensors);
        std::ifstream source(audio_path, std::ios::binary);
        reex_audio_quant_plan_validate_payload(audio.metadata, source);
    });
    check.reject("wrong-text-source-pair", [&] {
        model_metadata audio(audio_path);
        reex_glmasr_nano_validate_pair_fields(audio.metadata, [&](const std::string & name) {
            return name == "reex.glmasr.source_sha256" ? std::string(64, '0') : text_field(name);
        });
    });
    std::cout << "SUMMARY audio_quant_plan_passed=" << check.passed << " failed=" << check.failed << '\n';
    return check.failed ? 1 : 0;
}
