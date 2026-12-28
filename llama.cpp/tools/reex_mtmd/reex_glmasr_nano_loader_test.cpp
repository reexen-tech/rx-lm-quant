#include "reex_glmasr_nano_loader.h"

#ifdef REEX_AUDIO_ADAPTERS

#include "clip-model.h"
#include "gguf.h"

#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct model_metadata {
    gguf_context * metadata = nullptr;
    ggml_context * tensors = nullptr;

    explicit model_metadata(const char * path) {
        const gguf_init_params params { true, &tensors };
        metadata = gguf_init_from_file(path, params);
        if (!metadata || !tensors) {
            throw std::runtime_error("failed to read test GGUF metadata");
        }
    }

    ~model_metadata() {
        if (metadata) {
            gguf_free(metadata);
        }
        if (tensors) {
            ggml_free(tensors);
        }
    }

    model_metadata(const model_metadata &) = delete;
    model_metadata & operator=(const model_metadata &) = delete;
};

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

    void rejects(const std::string & name, const char * path,
                 const std::function<void(model_metadata &)> & mutate) {
        test(name, [&]() {
            model_metadata candidate(path);
            mutate(candidate);
            try {
                reex_glmasr_nano_validate(candidate.metadata, candidate.tensors);
            } catch (const std::runtime_error &) {
                return;
            }
            throw std::runtime_error("invalid model metadata was accepted");
        });
    }
};

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void rejects_action(checks & check, const std::string & name, const std::function<void()> & action) {
    check.test(name, [&]() {
        try {
            action();
        } catch (const std::runtime_error &) {
            return;
        }
        throw std::runtime_error("invalid payload operation was accepted");
    });
}

int payload_unit_tests() {
    checks check;
    const ggml_init_params params { 2 * ggml_tensor_overhead(), nullptr, true };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(ggml_init(params), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(gguf_init_empty(), gguf_free);
    if (!tensors || !metadata) {
        std::cerr << "failed to create payload unit metadata\n";
        return 1;
    }
    ggml_tensor * tensor = ggml_new_tensor_1d(tensors.get(), GGML_TYPE_BF16, 4);
    ggml_set_name(tensor, "payload-unit");
    gguf_add_tensor(metadata.get(), tensor);
    const size_t payload_end = gguf_get_data_offset(metadata.get()) + gguf_get_tensor_size(metadata.get(), 0);
    check.test("payload-extent-exact-and-position-restored", [&]() {
        std::istringstream source(std::string(payload_end, 'x'));
        source.seekg(3);
        reex_glmasr_nano_validate_payload_extent(metadata.get(), source);
        require(source.tellg() == std::streampos(3), "extent check moved the next read position");
    });
    check.test("payload-extent-trailing-padding-allowed", [&]() {
        std::istringstream source(std::string(payload_end + 31, 'x'));
        reex_glmasr_nano_validate_payload_extent(metadata.get(), source);
    });
    rejects_action(check, "payload-extent-missing-final-byte", [&]() {
        std::istringstream source(std::string(payload_end - 1, 'x'));
        reex_glmasr_nano_validate_payload_extent(metadata.get(), source);
    });
    rejects_action(check, "payload-extent-no-payload", [&]() {
        std::istringstream source;
        reex_glmasr_nano_validate_payload_extent(metadata.get(), source);
    });
    rejects_action(check, "payload-extent-initial-stream-failure", [&]() {
        std::istringstream source(std::string(payload_end, 'x'));
        source.setstate(std::ios::failbit);
        reex_glmasr_nano_validate_payload_extent(metadata.get(), source);
    });
    rejects_action(check, "payload-extent-missing-metadata", [&]() {
        std::istringstream source(std::string(payload_end, 'x'));
        reex_glmasr_nano_validate_payload_extent(nullptr, source);
    });
    struct nonseekable_buffer : std::stringbuf {
        pos_type seekoff(off_type, std::ios_base::seekdir, std::ios_base::openmode) override {
            return pos_type(off_type(-1));
        }
    } buffer;
    rejects_action(check, "payload-extent-nonseekable-stream", [&]() {
        std::istream source(&buffer);
        reex_glmasr_nano_validate_payload_extent(metadata.get(), source);
    });
    check.test("payload-read-exact-final-read", [&]() {
        std::istringstream source("ab");
        char data[2];
        source.read(data, 2);
        reex_glmasr_nano_require_payload_read(source, "payload-unit", 2);
        require(data[0] == 'a' && data[1] == 'b', "complete read changed payload bytes");
    });
    rejects_action(check, "payload-read-short-after-extent-check", [&]() {
        // An extent check cannot protect a later read if the open file shrinks.
        std::istringstream source(std::string(payload_end, 'x'));
        reex_glmasr_nano_validate_payload_extent(metadata.get(), source);
        source.str("ab");
        char data[3];
        source.read(data, 3);
        reex_glmasr_nano_require_payload_read(source, "payload-unit", 3);
    });
    rejects_action(check, "payload-read-mismatched-byte-count", [&]() {
        std::istringstream source("ab");
        char data[2];
        source.read(data, 2);
        reex_glmasr_nano_require_payload_read(source, "payload-unit", 1);
    });
    rejects_action(check, "payload-read-failed-stream", [&]() {
        std::istringstream source("ab");
        char data[2];
        source.read(data, 2);
        source.setstate(std::ios::badbit);
        reex_glmasr_nano_require_payload_read(source, "payload-unit", 2);
    });
    rejects_action(check, "payload-read-byte-count-overflow", [&]() {
        std::istringstream source;
        reex_glmasr_nano_require_payload_read(source, "payload-unit", std::numeric_limits<size_t>::max());
    });
    std::cout << "SUMMARY payload_unit_passed=" << check.passed << " failed=" << check.failed << '\n';
    return check.failed ? 1 : 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--payload-unit") {
        return payload_unit_tests();
    }
    if (argc != 2) {
        std::cerr << "usage: reex-glmasr-nano-loader-test APPROVED_AUDIO_GGUF|--payload-unit\n";
        return 2;
    }
    const char * path = argv[1];
    checks check;
    check.test("reviewed-bf16-profile", [&]() {
        model_metadata baseline(path);
        reex_glmasr_nano_validate(baseline.metadata, baseline.tensors);
    });
    if (check.failed) {
        return 1;
    }
    check.test("equivalent-descriptive-metadata", [&]() {
        model_metadata baseline(path);
        gguf_set_val_str(baseline.metadata, "general.description", "metadata-only loader test");
        reex_glmasr_nano_validate(baseline.metadata, baseline.tensors);
    });
    check.test("reviewed-hparams", [&]() {
        model_metadata baseline(path);
        clip_hparams hparams;
        reex_glmasr_nano_load_hparams(baseline.metadata, hparams);
        require(hparams.n_embd == 1280 && hparams.n_ff == 5120 && hparams.n_layer == 32 &&
                hparams.n_head == 20 && hparams.n_head_kv == 20 && hparams.n_embd_head == 64 &&
                hparams.n_mel_bins == 128 && hparams.proj_stack_factor == 4 &&
                hparams.projection_dim == 2048 && hparams.audio_max_pos_emb == 1500 &&
                hparams.ffn_op == FFN_GELU_ERF && hparams.eps == 1e-5f &&
                hparams.rope_theta == 10000.0f && hparams.audio_sample_rate == 16000 &&
                hparams.audio_n_fft == 400 && hparams.audio_hop_len == 160,
                "loaded hyperparameters differ from approved semantic profile");
    });
    check.test("conv-projector-tensor-assignments", [&]() {
        model_metadata baseline(path);
        clip_model model;
        std::set<std::string> requested;
        reex_glmasr_nano_load_tensor_fields(model, [&](const std::string & name, bool required) {
            require(required && requested.insert(name).second, "optional or duplicate required tensor assignment");
            ggml_tensor * tensor = ggml_get_tensor(baseline.tensors, name.c_str());
            require(tensor != nullptr, "missing assigned tensor");
            return tensor;
        });
        require(requested.size() == 8 && model.conv1d_1_w->ne[0] == 3 &&
                model.conv1d_1_b->ne[0] == 1280 && model.conv1d_2_w->ne[1] == 1280 &&
                model.mm_1_w->ne[0] == 5120 && model.mm_1_b->ne[0] == 4096 &&
                model.mm_2_w->ne[1] == 2048 && model.mm_2_b->ne[0] == 2048,
                "incorrect modern convolution/projector tensor assignment");
    });

    // Every mandatory actual metadata field must fail closed when absent or wrongly typed.
    std::vector<std::string> mandatory;
    {
        model_metadata baseline(path);
        for (int64_t index = 0; index < gguf_get_n_kv(baseline.metadata); ++index) {
            const std::string key = gguf_get_key(baseline.metadata, index);
            if (key.compare(0, 5, "clip.") == 0 || key.compare(0, 12, "reex.glmasr.") == 0 ||
                    key == "general.architecture" || key == "general.type" || key == "general.file_type") {
                mandatory.push_back(key);
            }
        }
    }
    for (const std::string & key : mandatory) {
        check.rejects("missing-" + key, path, [&](model_metadata & model) {
            gguf_remove_key(model.metadata, key.c_str());
        });
        check.rejects("wrong-type-" + key, path, [&](model_metadata & model) {
            gguf_set_val_f64(model.metadata, key.c_str(), 1.0);
        });
    }

    const std::vector<std::pair<std::string, std::string>> changed_strings = {
        { "clip.audio.projector_type", "glma" }, { "reex.glmasr.audio.rope.type", "linear" },
        { "reex.glmasr.audio.rope.layout", "interleaved" },
        { "reex.glmasr.audio.stack.layout", "channel-contiguous" },
        { "reex.glmasr.audio.source_tensor_transform", "transpose" },
        { "reex.glmasr.audio.activation", "silu" },
        { "reex.glmasr.audio.projector.activation", "silu" },
        { "reex.glmasr.audio.weight_storage", "F16" },
        { "reex.glmasr.storage_dtype", "f16" }, { "reex.glmasr.role", "text" },
        { "reex.glmasr.pair_id", std::string(64, '0') },
        { "reex.glmasr.source_sha256", std::string(64, '0') },
        { "reex.glmasr.required_runtime", "UNKNOWN" },
        { "reex.glmasr.audio.default_transcription_prompt", "unsupported prompt" },
    };
    for (const auto & changed : changed_strings) {
        check.rejects("changed-" + changed.first, path, [&](model_metadata & model) {
            gguf_set_val_str(model.metadata, changed.first.c_str(), changed.second.c_str());
        });
    }
    const std::vector<std::pair<std::string, uint32_t>> changed_integers = {
        { "clip.audio.attention.head_count_kv", 4 }, { "clip.audio.attention.head_dim", 128 },
        { "clip.audio.projector.stack_factor", 2 }, { "clip.audio.block_count", 31 },
        { "clip.audio.embedding_length", 1024 }, { "reex.glmasr.audio.rotary_dimension_count", 64 },
        { "reex.glmasr.audio.sample_rate", 8000 }, { "reex.glmasr.audio.projector.input_dimension", 1280 },
        { "reex.glmasr.audio.schema_version", 2 }, { "reex.glmasr.contract_version", 2 },
    };
    for (const auto & changed : changed_integers) {
        check.rejects("changed-" + changed.first, path, [&](model_metadata & model) {
            gguf_set_val_u32(model.metadata, changed.first.c_str(), changed.second);
        });
    }
    for (const std::string key : { "clip.audio.attention.causal", "reex.glmasr.audio.attention.causal" }) {
        check.rejects("unsupported-" + key, path, [&](model_metadata & model) {
            gguf_set_val_bool(model.metadata, key.c_str(), true);
        });
    }
    check.rejects("unsupported-rope-scaling-override", path, [&](model_metadata & model) {
        gguf_set_val_f32(model.metadata, "clip.audio.rope.scaling.factor", 2.0f);
    });
    check.rejects("changed-rope-theta", path, [&](model_metadata & model) {
        gguf_set_val_f32(model.metadata, "reex.glmasr.audio.rope.theta", 500000.0f);
    });
    check.rejects("changed-layernorm-epsilon", path, [&](model_metadata & model) {
        gguf_set_val_f32(model.metadata, "clip.audio.attention.layer_norm_epsilon", 1e-6f);
    });
    check.rejects("changed-convolution-stride", path, [&](model_metadata & model) {
        const int32_t values[] = { 2, 2 };
        gguf_set_arr_data(model.metadata, "reex.glmasr.audio.conv.strides", GGUF_TYPE_INT32, values, 2);
    });
    check.rejects("changed-convolution-array-type", path, [&](model_metadata & model) {
        const uint32_t values[] = { 1, 2 };
        gguf_set_arr_data(model.metadata, "reex.glmasr.audio.conv.strides", GGUF_TYPE_UINT32, values, 2);
    });
    check.rejects("malformed-source-digest", path, [&](model_metadata & model) {
        gguf_set_val_str(model.metadata, "reex.glmasr.weights_sha256", "not-a-sha256");
    });
    check.rejects("changed-tensor-dtype", path, [&](model_metadata & model) {
        gguf_set_tensor_type(model.metadata, "a.conv1d.1.weight", GGML_TYPE_F16);
    });
    check.rejects("changed-tensor-shape", path, [&](model_metadata & model) {
        gguf_set_tensor_nd(model.metadata, "a.conv1d.1.weight", 128, 3, 1280, 1);
    });
    check.rejects("changed-tensor-context-type", path, [&](model_metadata & model) {
        ggml_get_tensor(model.tensors, "mm.a.mlp.1.weight")->type = GGML_TYPE_F16;
    });
    check.rejects("changed-tensor-context-shape", path, [&](model_metadata & model) {
        ggml_get_tensor(model.tensors, "mm.a.mlp.1.weight")->ne[0] = 4096;
    });
    check.rejects("missing-one-tensor", path, [&](model_metadata & model) {
        gguf_context * reduced = gguf_init_empty();
        gguf_set_kv(reduced, model.metadata);
        for (int64_t index = 1; index < gguf_get_n_tensors(model.metadata); ++index) {
            gguf_add_tensor(reduced, ggml_get_tensor(model.tensors, gguf_get_tensor_name(model.metadata, index)));
        }
        gguf_free(model.metadata);
        model.metadata = reduced;
    });
    check.rejects("extra-unexpected-tensor", path, [&](model_metadata & model) {
        ggml_tensor extra = *ggml_get_tensor(model.tensors, "a.conv1d.1.bias");
        ggml_set_name(&extra, "a.unexpected.bias");
        gguf_add_tensor(model.metadata, &extra);
    });
    check.rejects("same-count-unexpected-tensor-replacement", path, [&](model_metadata & model) {
        gguf_context * changed = gguf_init_empty();
        gguf_set_kv(changed, model.metadata);
        for (int64_t index = 1; index < gguf_get_n_tensors(model.metadata); ++index) {
            gguf_add_tensor(changed, ggml_get_tensor(model.tensors, gguf_get_tensor_name(model.metadata, index)));
        }
        ggml_tensor extra = *ggml_get_tensor(model.tensors, "a.conv1d.1.bias");
        ggml_set_name(&extra, "a.unexpected.bias");
        gguf_add_tensor(changed, &extra);
        gguf_free(model.metadata);
        model.metadata = changed;
    });
    check.test("source-file-remains-loadable-after-in-memory-mutations", [&]() {
        model_metadata baseline(path);
        reex_glmasr_nano_validate(baseline.metadata, baseline.tensors);
    });
    std::cout << "SUMMARY passed=" << check.passed << " failed=" << check.failed
              << " source_read_only=true tensor_payload_accessed=false\n";
    return check.failed ? 1 : 0;
}

#endif
