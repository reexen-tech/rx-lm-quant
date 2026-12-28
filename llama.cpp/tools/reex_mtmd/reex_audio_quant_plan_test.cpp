#include "reex_audio_quant_plan.h"
#include "reex_glmasr_nano_loader.h"
#include "reex_glmasr_nano_prompt.h"

#include "ggml.h"
#include "gguf.h"
#include "ggml-backend.h"
#include "llama.h"
#include "../../vendor/hash/hash.h"

#include <array>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../src/reex/llama-reex-glmasr-quant.h"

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

void check_extent_without_reading(const gguf_context * metadata, const char * path) {
    struct seek_only_file : std::filebuf {
        std::streamsize xsgetn(char *, std::streamsize) override {
            throw std::runtime_error("extent check read the weight data");
        }
        int_type underflow() override {
            throw std::runtime_error("extent check read the weight data");
        }
    } file;
    require(file.open(path, std::ios::in | std::ios::binary) != nullptr, "cannot open audio GGUF");
    std::istream source(&file);
    source.exceptions(std::ios::badbit);
    source.seekg(17);
    reex_glmasr_nano_validate_payload_extent(metadata, source);
    require(source.tellg() == std::streampos(17), "extent check moved read position");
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
    const uint32_t version = gguf_get_val_u32(metadata, gguf_find_key(metadata, (prefix + "schema_version").c_str()));
    std::string canonical = "reex-audio-quant-plan-v" + std::to_string(version) + "\n";
    for (const char * field : {"modality", "mode", "block_size", "scale_dtype", "fallback_dtype", "pad",
            "weight_quantization", "source_bf16_audio_sha256", "source_bf16_text_sha256"}) {
        const int64_t id = gguf_find_key(metadata, (prefix + field).c_str());
        const gguf_type type = gguf_get_kv_type(metadata, id);
        canonical += type == GGUF_TYPE_STRING ? gguf_get_val_str(metadata, id) :
            type == GGUF_TYPE_BOOL ? (gguf_get_val_bool(metadata, id) ? "1" : "0") :
            std::to_string(gguf_get_val_u32(metadata, id));
        canonical += '\n';
    }
    if (version == 3) {
        for (const char * field : {"calibration_sha256", "rotation"}) {
            canonical += std::string(gguf_get_val_str(metadata, gguf_find_key(metadata, (prefix + field).c_str()))) + "\n";
        }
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

int text_scale_matrix(const char * audio_path, const char * text_path, const std::string & output_prefix) {
    model_metadata audio(audio_path);
    reex_glmasr_nano_validate(audio.metadata, audio.tensors);
    std::ifstream audio_payload(audio_path, std::ios::binary);
    reex_glmasr_nano_validate_payload_extent(audio.metadata, audio_payload);
    model_metadata source(text_path);
    const size_t payload_offset = gguf_get_data_offset(source.metadata);
    std::ifstream original(text_path, std::ios::binary | std::ios::ate);
    require(original.good(), "cannot open source text payload");
    const size_t payload_bytes = static_cast<size_t>(original.tellg()) - payload_offset;
    original.seekg(payload_offset);
    const std::string payload_sha256 = hash_sha256_hex(original, payload_bytes);
    const std::string storage = gguf_get_val_str(source.metadata,
        gguf_find_key(source.metadata, "reex.glmasr.storage_dtype"));
    struct scale_case {
        const char * name;
        bool valid_q64;
        std::function<void(gguf_context *)> set;
    };
    const std::vector<scale_case> cases {
        {"absent", true, [](gguf_context * ctx) { gguf_remove_key(ctx, GLMASR_SCALE_DTYPE); }},
        {"string-bf16", true, [](gguf_context * ctx) { gguf_set_val_str(ctx, GLMASR_SCALE_DTYPE, "bf16"); }},
        {"string-fp16", false, [](gguf_context * ctx) { gguf_set_val_str(ctx, GLMASR_SCALE_DTYPE, "fp16"); }},
        {"string-empty", false, [](gguf_context * ctx) { gguf_set_val_str(ctx, GLMASR_SCALE_DTYPE, ""); }},
        {"string-other", false, [](gguf_context * ctx) { gguf_set_val_str(ctx, GLMASR_SCALE_DTYPE, "BF16"); }},
        {"array-bf16", false, [](gguf_context * ctx) {
            const char * values[] = {"bf16"}; gguf_set_arr_str(ctx, GLMASR_SCALE_DTYPE, values, 1);
        }},
        {"array-fp16", false, [](gguf_context * ctx) {
            const char * values[] = {"fp16"}; gguf_set_arr_str(ctx, GLMASR_SCALE_DTYPE, values, 1);
        }},
        {"array-empty", false, [](gguf_context * ctx) { gguf_set_arr_str(ctx, GLMASR_SCALE_DTYPE, nullptr, 0); }},
        {"array-u32", false, [](gguf_context * ctx) {
            const uint32_t value = 1; gguf_set_arr_data(ctx, GLMASR_SCALE_DTYPE, GGUF_TYPE_UINT32, &value, 1);
        }},
        {"bool", false, [](gguf_context * ctx) { gguf_set_val_bool(ctx, GLMASR_SCALE_DTYPE, true); }},
        {"u8", false, [](gguf_context * ctx) { gguf_set_val_u8(ctx, GLMASR_SCALE_DTYPE, 1); }},
        {"i8", false, [](gguf_context * ctx) { gguf_set_val_i8(ctx, GLMASR_SCALE_DTYPE, -1); }},
        {"u16", false, [](gguf_context * ctx) { gguf_set_val_u16(ctx, GLMASR_SCALE_DTYPE, 1); }},
        {"i16", false, [](gguf_context * ctx) { gguf_set_val_i16(ctx, GLMASR_SCALE_DTYPE, -1); }},
        {"u32", false, [](gguf_context * ctx) { gguf_set_val_u32(ctx, GLMASR_SCALE_DTYPE, 1); }},
        {"i32", false, [](gguf_context * ctx) { gguf_set_val_i32(ctx, GLMASR_SCALE_DTYPE, -1); }},
        {"u64", false, [](gguf_context * ctx) { gguf_set_val_u64(ctx, GLMASR_SCALE_DTYPE, 1); }},
        {"i64", false, [](gguf_context * ctx) { gguf_set_val_i64(ctx, GLMASR_SCALE_DTYPE, -1); }},
        {"f32", false, [](gguf_context * ctx) { gguf_set_val_f32(ctx, GLMASR_SCALE_DTYPE, 1.0f); }},
        {"f64", false, [](gguf_context * ctx) { gguf_set_val_f64(ctx, GLMASR_SCALE_DTYPE, 1.0); }},
    };
    ggml_backend_load_all();
    llama_backend_init();
    checks check;
    for (const auto & item : cases) {
        check.test(std::string("text-scale-") + storage + "-" + item.name, [&] {
            model_metadata fixture(text_path);
            item.set(fixture.metadata);
            const std::string path = output_prefix + "-" + item.name + ".gguf";
            require(!std::ifstream(path).good(), "fixture output already exists: " + path);
            require(gguf_write_to_file(fixture.metadata, path.c_str(), true), "cannot write fixture metadata");
            original.clear();
            original.seekg(payload_offset);
            {
                std::ofstream output(path, std::ios::binary | std::ios::app);
                output << original.rdbuf();
                require(output.good(), "cannot copy complete text payload");
            }
            model_metadata readback(path.c_str());
            std::ifstream payload(path, std::ios::binary | std::ios::ate);
            const size_t new_offset = gguf_get_data_offset(readback.metadata);
            require(static_cast<size_t>(payload.tellg()) == new_offset + payload_bytes, "fixture payload extent differs");
            payload.seekg(new_offset);
            const std::string digest = hash_sha256_hex(payload, payload_bytes);
            require(digest == payload_sha256, "fixture changed full weight region");
            std::cout << "FIXTURE " << path << " payload_sha256=" << digest << '\n';
            const int64_t scale = gguf_find_key(readback.metadata, GLMASR_SCALE_DTYPE);
            const bool accept = scale < 0 || (storage != "bf16" && item.valid_q64);
            const std::string type = scale < 0 ? "absent" : gguf_type_name(gguf_get_kv_type(readback.metadata, scale));
            std::string messages;
            llama_log_set([](ggml_log_level, const char * text, void * user) {
                static_cast<std::string *>(user)->append(text);
                std::fputs(text, stderr);
            }, &messages);
            llama_model_params params = llama_model_default_params();
            params.n_gpu_layers = 0;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(path.c_str(), params), llama_model_free);
            llama_log_set(nullptr, nullptr);
            if (model) {
                try {
                    reex_glmasr_nano_validate_text_pair(audio_path, model.get());
                } catch (const std::runtime_error & error) {
                    messages += error.what();
                    model.reset();
                }
            }
            if (accept) {
                require(model != nullptr, "valid text scale declaration rejected: " + messages);
            } else {
                require(model == nullptr, "invalid text scale declaration accepted");
                require(messages.find(std::string("incompatible text Q64 scale dtype: ") + GLMASR_SCALE_DTYPE) != std::string::npos,
                        "missing scale-specific rejection: " + messages);
                require(messages.find("GGUF type " + type) != std::string::npos, "missing incompatible GGUF type");
            }
        });
    }
    std::cout << "text scale matrix: " << check.passed << " passed, " << check.failed << " failed\n";
    return check.failed ? 1 : 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 5 && std::string(argv[3]) == "--text-scale-matrix") {
        try {
            return text_scale_matrix(argv[1], argv[2], argv[4]);
        } catch (const std::exception & error) {
            std::cerr << error.what() << '\n';
            return 2;
        }
    }
    if (argc == 4 && std::string(argv[3]) == "--full-text-pair") {
        try {
            model_metadata audio(argv[1]);
            reex_glmasr_nano_validate(audio.metadata, audio.tensors);
            check_extent_without_reading(audio.metadata, argv[1]);
            ggml_backend_load_all();
            llama_backend_init();
            llama_model_params params = llama_model_default_params();
            params.n_gpu_layers = 0;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
                llama_model_load_from_file(argv[2], params), llama_model_free);
            require(model != nullptr, "cannot load full text model");
            reex_glmasr_nano_validate_text_pair(argv[1], model.get());
            std::cout << "full loaded text/audio pair accepted; no graph executed\n";
            return 0;
        } catch (const std::exception & error) {
            std::cerr << error.what() << '\n';
            return 2;
        }
    }
    if (argc != 3) {
        std::cerr << "usage: reex-audio-quant-plan-test AUDIO_GGUF TEXT_GGUF [--full-text-pair | --text-scale-matrix OUTPUT_PREFIX]\n";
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
    check.test("real-q64-plan-types-shapes-flags-and-source-pair", [&] {
        model_metadata audio(audio_path);
        reex_glmasr_nano_validate(audio.metadata, audio.tensors);
        reex_glmasr_nano_validate_pair_fields(audio.metadata, text_field);
        size_t quantized = 0;
        size_t retained = 0;
        for (int64_t id = 0; id < gguf_get_n_tensors(audio.metadata); ++id) {
            const ggml_tensor * tensor = ggml_get_tensor(audio.tensors, gguf_get_tensor_name(audio.metadata, id));
            if (tensor->type == GGML_TYPE_Q8_0_64 || tensor->type == GGML_TYPE_Q4_0_64) {
                require(tensor->flags & GGML_TENSOR_FLAG_REEX_VISION_Q64, "Q64 target was not marked");
                require(ggml_blck_size(tensor->type) == 64 && ggml_type_size(tensor->type) ==
                    (tensor->type == GGML_TYPE_Q4_0_64 ? 34 : 66), "actual Q64 block byte size changed");
                ++quantized;
            } else {
                require(tensor->type == GGML_TYPE_BF16 && !(tensor->flags & GGML_TENSOR_FLAG_REEX_VISION_Q64),
                    "retained tensor entered strict target set");
                ++retained;
            }
        }
        require(quantized == 194 && retained == 296, "current checkpoint inventory changed");
    });
    for (const auto & storage : {"q8_0_64", "q4_0_64"}) {
        check.test(std::string("quantized-text-current-storage-") + storage, [&] {
            model_metadata audio(audio_path);
            reex_glmasr_nano_validate_pair_fields(audio.metadata, [&](const std::string & name) {
                if (name == "reex.glmasr.storage_dtype") { return std::string(storage); }
                if (name == "reex.glmasr.source_storage_dtype") { return std::string("bf16"); }
                return text_field(name);
            });
        });
        check.reject(std::string("quantized-text-wrong-source-storage-") + storage, [&] {
            model_metadata audio(audio_path);
            reex_glmasr_nano_validate_pair_fields(audio.metadata, [&](const std::string & name) {
                if (name == "reex.glmasr.storage_dtype") { return std::string(storage); }
                if (name == "reex.glmasr.source_storage_dtype") { return std::string("q8_0_64"); }
                return text_field(name);
            });
        });
    }
    check.test("real-payload-extent-without-weight-reads", [&] {
        model_metadata audio(audio_path);
        check_extent_without_reading(audio.metadata, audio_path);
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
    const bool calibrated = std::find(mandatory.begin(), mandatory.end(), prefix + "calibration_sha256") != mandatory.end();
    if (calibrated) {
        for (const auto & item : std::map<std::string, std::string> {
                {"calibration_sha256", "incorrect"}, {"rotation", "unsupported"}}) {
            mutate("invalid-gptq-" + item.first, [&](model_metadata & audio) {
                gguf_set_val_str(audio.metadata, (prefix + item.first).c_str(), item.second.c_str());
                update_digest(audio.metadata);
            });
        }
        for (const char * field : {"reex.glmasr.audio.payload_sha256", "reex.glmasr.quant.scale_dtype",
                                   "reex.glmasr.audio.weight_quantization"}) {
            mutate(std::string("missing-gptq-") + field, [&](model_metadata & audio) {
                gguf_remove_key(audio.metadata, field);
            });
        }
    }
    for (const auto & item : std::map<std::string, std::string> {
            {"modality", "vision"}, {"mode", "w8w4a8"}, {"scale_dtype", "fp16"},
            {"fallback_dtype", "f16"}, {"weight_quantization", calibrated ? "basic-quantization" : "gptq"},
            {"source_bf16_audio_sha256", "invalid"}, {"source_bf16_text_sha256", "invalid"},
            {"plan_sha256", std::string(64, '0')}}) {
        mutate("bad-policy-" + item.first, [&](model_metadata & audio) {
            gguf_set_val_str(audio.metadata, (prefix + item.first).c_str(), item.second.c_str());
        });
    }
    mutate("unknown-schema", [&](model_metadata & audio) {
        gguf_set_val_u32(audio.metadata, (prefix + "schema_version").c_str(), 4);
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
    mutate("q64-payload-without-plan", [&](model_metadata & audio) {
        for (const auto & name : mandatory) {
            gguf_remove_key(audio.metadata, name.c_str());
        }
    });
    mutate("actual-type-differs-from-plan", [&](model_metadata & audio) {
        const auto names = array(audio.metadata, "tensor_names");
        const auto types = array(audio.metadata, "tensor_types");
        for (size_t row = 0; row < names.size(); ++row) {
            if (types[row] == "Q8_0_64" || types[row] == "Q4_0_64") {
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
    mutate("changed-payload-digest-with-stale-plan-digest", [&](model_metadata & audio) {
        auto values = array(audio.metadata, "payload_sha256");
        const auto types = array(audio.metadata, "tensor_types");
        for (size_t row = 0; row < values.size(); ++row) {
            if (types[row] == "Q8_0_64" || types[row] == "Q4_0_64") {
                values[row] = std::string(64, '0');
                break;
            }
        }
        set_array(audio.metadata, "payload_sha256", values);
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
