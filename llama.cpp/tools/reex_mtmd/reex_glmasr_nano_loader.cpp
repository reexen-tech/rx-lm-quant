#include "reex_glmasr_nano_loader.h"

#ifdef REEX_AUDIO_ADAPTERS

#include "clip-model.h"
#include "reex_audio_quant_plan.h"
#include "../../src/llama-reex-ftype.h"
#include "../../src/reex/llama-reex-glmasr-quant.h"
#include "gguf.h"
#include "hash/hash.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <istream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

[[noreturn]] void invalid(const std::string & message) {
    throw std::runtime_error("GLM-ASR-Nano loader: " + message);
}

struct metadata_contract {
    const gguf_context * metadata;
    std::set<std::string> allowed;

    int64_t key(const std::string & name, gguf_type type) {
        allowed.insert(name);
        const int64_t index = gguf_find_key(metadata, name.c_str());
        if (index < 0 || gguf_get_kv_type(metadata, index) != type) {
            invalid("missing or wrong metadata type: " + name);
        }
        return index;
    }

    void u32(const std::string & name, uint32_t value, bool required = true) {
        allowed.insert(name);
        if (!required && gguf_find_key(metadata, name.c_str()) < 0) {
            return;
        }
        if (gguf_get_val_u32(metadata, key(name, GGUF_TYPE_UINT32)) != value) {
            invalid("unsupported integer metadata: " + name);
        }
    }

    void f32(const std::string & name, float value) {
        if (gguf_get_val_f32(metadata, key(name, GGUF_TYPE_FLOAT32)) != value) {
            invalid("unsupported floating metadata: " + name);
        }
    }

    void boolean(const std::string & name, bool value) {
        if (gguf_get_val_bool(metadata, key(name, GGUF_TYPE_BOOL)) != value) {
            invalid("unsupported boolean metadata: " + name);
        }
    }

    std::string text(const std::string & name) {
        return gguf_get_val_str(metadata, key(name, GGUF_TYPE_STRING));
    }

    void text(const std::string & name, const std::string & value) {
        if (text(name) != value) {
            invalid("unsupported string metadata: " + name);
        }
    }

    std::string digest(const std::string & name) {
        const std::string value = text(name);
        if (value.size() != 64 || !std::all_of(value.begin(), value.end(), [](char c) {
                    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
                })) {
            invalid("invalid SHA256 identity: " + name);
        }
        return value;
    }

    void pair_array(const std::string & name, int32_t first, int32_t second) {
        const int64_t index = key(name, GGUF_TYPE_ARRAY);
        if (gguf_get_arr_type(metadata, index) != GGUF_TYPE_INT32 || gguf_get_arr_n(metadata, index) != 2) {
            invalid("unsupported metadata array type or length: " + name);
        }
        const auto * values = static_cast<const int32_t *>(gguf_get_arr_data(metadata, index));
        if (values[0] != first || values[1] != second) {
            invalid("unsupported metadata array values: " + name);
        }
    }

    void reject_unknown() const {
        static const std::set<std::string> descriptive = {
            "name", "author", "version", "organization", "finetune", "basename", "description",
            "quantized_by", "size_label", "license", "license.name", "license.link", "url", "doi",
            "uuid", "repo_url", "source.url", "source.doi", "source.uuid", "source.repo_url", "tags", "languages",
        };
        for (int64_t index = 0; index < gguf_get_n_kv(metadata); ++index) {
            const std::string name = gguf_get_key(metadata, index);
            if (allowed.count(name)) {
                continue;
            }
            if (reex_audio_quant_plan_metadata_key(name)) {
                continue;
            }
            if (name.compare(0, 8, "general.") == 0) {
                const std::string suffix = name.substr(8);
                if (descriptive.count(suffix) || suffix.compare(0, 11, "base_model.") == 0 ||
                        suffix.compare(0, 8, "dataset.") == 0) {
                    continue;
                }
            }
            invalid("unrecognized semantic metadata: " + name);
        }
    }
};

using shape = std::array<int64_t, GGML_MAX_DIMS>;

std::map<std::string, shape> expected_tensors() {
    std::map<std::string, shape> expected = {
        { "a.conv1d.1.weight", { 3, 128, 1280, 1 } },
        { "a.conv1d.1.bias", { 1280, 1, 1, 1 } },
        { "a.conv1d.2.weight", { 3, 1280, 1280, 1 } },
        { "a.conv1d.2.bias", { 1280, 1, 1, 1 } },
        { "a.post_ln.weight", { 1280, 1, 1, 1 } },
        { "a.post_ln.bias", { 1280, 1, 1, 1 } },
        { "mm.a.mlp.1.weight", { 5120, 4096, 1, 1 } },
        { "mm.a.mlp.1.bias", { 4096, 1, 1, 1 } },
        { "mm.a.mlp.2.weight", { 4096, 2048, 1, 1 } },
        { "mm.a.mlp.2.bias", { 2048, 1, 1, 1 } },
    };
    const std::vector<std::pair<std::string, shape>> per_layer = {
        { "ln1.weight", { 1280, 1, 1, 1 } }, { "ln1.bias", { 1280, 1, 1, 1 } },
        { "ln2.weight", { 1280, 1, 1, 1 } }, { "ln2.bias", { 1280, 1, 1, 1 } },
        { "attn_q.weight", { 1280, 1280, 1, 1 } }, { "attn_q.bias", { 1280, 1, 1, 1 } },
        { "attn_k.weight", { 1280, 1280, 1, 1 } },
        { "attn_v.weight", { 1280, 1280, 1, 1 } }, { "attn_v.bias", { 1280, 1, 1, 1 } },
        { "attn_out.weight", { 1280, 1280, 1, 1 } }, { "attn_out.bias", { 1280, 1, 1, 1 } },
        { "ffn_up.weight", { 1280, 5120, 1, 1 } }, { "ffn_up.bias", { 5120, 1, 1, 1 } },
        { "ffn_down.weight", { 5120, 1280, 1, 1 } }, { "ffn_down.bias", { 1280, 1, 1, 1 } },
    };
    for (int layer = 0; layer < 32; ++layer) {
        for (const auto & item : per_layer) {
            expected.emplace("a.blk." + std::to_string(layer) + "." + item.first, item.second);
        }
    }
    return expected;
}

} // namespace

std::string reex_glmasr_nano_audio_storage(const gguf_context * metadata) {
    metadata_contract check { metadata, {} };
    const uint32_t ftype = gguf_get_val_u32(metadata, check.key("general.file_type", GGUF_TYPE_UINT32));
    const bool has_plan = reex_audio_quant_plan_present(metadata);
    const bool calibrated = gguf_find_key(metadata, "reex.glmasr.audio.weight_quantization") >= 0;
    if (calibrated && !has_plan) {
        invalid("calibrated audio requires its full GPTQ plan");
    }
    if (ftype == LLAMA_FTYPE_MOSTLY_BF16) {
        if (has_plan || gguf_find_key(metadata, GLMASR_SCALE_DTYPE) >= 0 ||
                gguf_find_key(metadata, GLMASR_AUDIO_PAYLOAD_SHA256) >= 0) {
            invalid("BF16 file type disagrees with quantized audio metadata");
        }
        return "bf16";
    }
    if (ftype != LLAMA_FTYPE_MOSTLY_Q4_0_64 && ftype != LLAMA_FTYPE_MOSTLY_Q8_0_64) {
        invalid("unsupported audio general.file_type");
    }
#if !defined(GGML_USE_REEX_Q64) || !defined(GGML_REEX_BF16_SCALE)
    invalid("audio Q64 requires a GGML_USE_REEX_Q64 and GGML_REEX_BF16_SCALE build");
#endif
    const bool q4 = ftype == LLAMA_FTYPE_MOSTLY_Q4_0_64;
    bool legacy_plan = false;
    if (has_plan) {
        reex_audio_quant_plan_validate_metadata(metadata);
        check.text("reex.audio.quant.mode", q4 ? "w4a8" : "w8a8");
        legacy_plan = gguf_get_val_u32(metadata, check.key("reex.audio.quant.schema_version", GGUF_TYPE_UINT32)) < 3;
        if (!legacy_plan) {
            check.text("reex.glmasr.audio.weight_quantization", "gptq");
        } else if (calibrated) {
            invalid("a legacy audio plan cannot declare GPTQ");
        }
    }
    if (!legacy_plan || gguf_find_key(metadata, GLMASR_SCALE_DTYPE) >= 0) {
        check.text(GLMASR_SCALE_DTYPE, "bf16");
    }
    if (!legacy_plan || gguf_find_key(metadata, GLMASR_AUDIO_PAYLOAD_SHA256) >= 0) {
        check.digest(GLMASR_AUDIO_PAYLOAD_SHA256);
    }
    check.text("reex.glmasr.source_storage_dtype", "bf16");
    return q4 ? "q4_0_64" : "q8_0_64";
}

void reex_glmasr_nano_validate_metadata(const gguf_context * metadata) {
    if (!metadata || gguf_get_version(metadata) != 3 || gguf_get_alignment(metadata) != 32) {
        invalid("expected GGUF v3 with 32-byte alignment");
    }
    metadata_contract check { metadata, {} };
    const auto storage = reex_glmasr_nano_audio_storage(metadata);
    const bool quantized = storage != "bf16";
    check.allowed.insert({"general.file_type", GLMASR_SCALE_DTYPE, GLMASR_AUDIO_PAYLOAD_SHA256,
                          "reex.glmasr.audio.weight_quantization"});
    check.text("general.architecture", "clip");
    check.text("general.type", "mmproj");
    check.u32("general.quantization_version", 2, false);
    check.u32("general.alignment", 32, false);
    check.boolean("clip.has_audio_encoder", true);
    check.boolean("clip.has_vision_encoder", false);
    check.text("clip.projector_type", "glmasr_nano");
    check.text("clip.audio.projector_type", "glmasr_nano");
    const std::map<std::string, uint32_t> clip_integers = {
        { "num_mel_bins", 128 }, { "embedding_length", 1280 }, { "feed_forward_length", 5120 },
        { "block_count", 32 }, { "attention.head_count", 20 }, { "attention.head_count_kv", 20 },
        { "attention.head_dim", 64 }, { "projector.stack_factor", 4 }, { "max_pos_emb", 1500 },
        { "projection_dim", 2048 },
    };
    for (const auto & item : clip_integers) {
        check.u32("clip.audio." + item.first, item.second);
    }
    check.f32("clip.audio.attention.layer_norm_epsilon", 1e-5f);
    const std::string prefix = "reex.glmasr.audio.";
    const std::map<std::string, uint32_t> integers = {
        { "schema_version", 1 }, { "rotary_dimension_count", 32 }, { "sample_rate", 16000 },
        { "fft_size", 400 }, { "hop_length", 160 }, { "chunk_samples", 480000 },
        { "max_mel_frames", 3000 }, { "processor.max_audio_seconds", 655 },
        { "processor.max_windows", 21 }, { "processor.max_effective_samples", 10080000 },
        { "text_context_length", 8192 }, { "projector.input_dimension", 5120 },
        { "projector.hidden_dimension", 4096 }, { "projector.output_dimension", 2048 },
        { "audio_token_id", 59260 }, { "audio_start_token_id", 59261 }, { "audio_end_token_id", 59262 },
    };
    for (const auto & item : integers) {
        check.u32(prefix + item.first, item.second);
    }
    const std::map<std::string, std::string> strings = {
        { "activation", "gelu" }, { "projector.activation", "gelu" }, { "rope.type", "default" },
        { "rope.layout", "split-half" }, { "stack.layout", "time-contiguous" },
        { "valid_mel_formula", "ceil(valid_samples/hop_length)" },
        { "valid_projection_formula", "floor(ceil(valid_mel/2)/stack_factor)" },
        { "windowing", "waveform-first-no-empty-tail" }, { "stft.window", "hann-periodic" },
        { "stft.padding", "center-reflect" },
        { "source_tensor_transform", "identity" },
        { "default_transcription_prompt", "Please transcribe this audio into text" },
    };
    for (const auto & item : strings) {
        check.text(prefix + item.first, item.second);
    }
    check.text(prefix + "weight_storage", quantized ? (storage == "q4_0_64" ? "Q4_0_64+BF16" : "Q8_0_64+BF16") : "BF16");
    check.f32(prefix + "rope.theta", 10000.0f);
    check.f32(prefix + "rope.partial_factor", 0.5f);
    check.f32(prefix + "mel.floor", 1e-10f);
    check.pair_array(prefix + "conv.kernel_sizes", 3, 3);
    check.pair_array(prefix + "conv.strides", 1, 2);
    check.pair_array(prefix + "conv.padding", 1, 1);

    check.u32("reex.glmasr.contract_version", 1);
    check.text("reex.glmasr.architecture", "GlmAsrForConditionalGeneration");
    check.text("reex.glmasr.storage_dtype", storage);
    if (quantized) {
        check.text("reex.glmasr.source_storage_dtype", "bf16");
    }
    // Preserve the reviewed M1 identity string; it is not the build option name.
    check.text("reex.glmasr.required_runtime", "REEX_GLM_ASR_NANO");
    check.text("reex.glmasr.role", "audio");
    const std::string source = check.digest("reex.glmasr.source_sha256");
    const std::string pair_id = check.digest("reex.glmasr.pair_id");
    for (const char * field : { "weights_sha256", "config_sha256", "tokenizer_sha256", "tokenizer_config_sha256",
                               "processor_sha256", "chat_template_sha256", "generation_config_sha256" }) {
        check.digest(std::string("reex.glmasr.") + field);
    }
    // Match the existing Python contract's sorted, compact ASCII JSON exactly.
    const std::string canonical = "{\"architecture\":\"GlmAsrForConditionalGeneration\",\"contract_version\":1,"
        "\"required_runtime\":\"REEX_GLM_ASR_NANO\",\"source_sha256\":\"" + source + "\",\"storage_dtype\":\"bf16\"}";
    if (hash_sha256_hex(canonical.data(), canonical.size()) != pair_id) {
        invalid("pair_id disagrees with its declared source/storage contract");
    }
    check.reject_unknown();
}

void reex_glmasr_nano_validate(const gguf_context * metadata, ggml_context * tensors) {
    reex_glmasr_nano_validate_metadata(metadata);
    if (!tensors) {
        invalid("missing tensor metadata context");
    }
    const auto expected = expected_tensors();
    if (gguf_get_n_tensors(metadata) != static_cast<int64_t>(expected.size())) {
        invalid("expected exactly 490 audio/projector tensors");
    }
    std::set<std::string> names;
    std::vector<std::pair<size_t, size_t>> intervals;
    if (reex_audio_quant_plan_present(metadata)) {
        reex_audio_quant_plan_validate(metadata, tensors);
    }
    const uint32_t ftype = gguf_get_val_u32(metadata, gguf_find_key(metadata, "general.file_type"));
    const ggml_type linear_type = ftype == LLAMA_FTYPE_MOSTLY_BF16 ? GGML_TYPE_BF16 :
        ftype == LLAMA_FTYPE_MOSTLY_Q4_0_64 ? GGML_TYPE_Q4_0_64 : GGML_TYPE_Q8_0_64;
    std::vector<ggml_tensor *> targets;
    for (int64_t index = 0; index < gguf_get_n_tensors(metadata); ++index) {
        const std::string name = gguf_get_tensor_name(metadata, index);
        const auto spec = expected.find(name);
        if (spec == expected.end() || !names.insert(name).second) {
            invalid("unexpected or duplicate tensor: " + name);
        }
        ggml_tensor * tensor = ggml_get_tensor(tensors, name.c_str());
        const ggml_type type = gguf_get_tensor_type(metadata, index);
        // Only the known two-dimensional weights in the model inventory are Linear layers.
        const bool linear = spec->second[1] > 1 && spec->second[2] == 1;
        if (!tensor || tensor->type != type || type != (linear ? linear_type : GGML_TYPE_BF16)) {
            invalid("actual tensor type disagrees with expected audio layer storage: " + name);
        }
        if (type != GGML_TYPE_BF16) {
            targets.push_back(tensor);
        } else if (tensor->flags & GGML_TENSOR_FLAG_REEX_VISION_Q64) {
            invalid("retained BF16 tensor has a strict Q64 flag: " + name);
        }
        const int64_t * dimensions = gguf_get_tensor_ne(metadata, index);
        for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
            if (tensor->ne[axis] != spec->second[axis] || dimensions[axis] != spec->second[axis]) {
                invalid("tensor shape/layout mismatch: " + name);
            }
        }
        const size_t block = static_cast<size_t>(ggml_blck_size(type));
        if (!block || dimensions[0] % block != 0) {
            invalid("tensor row is not aligned to its actual type block: " + name);
        }
        size_t bytes = static_cast<size_t>(dimensions[0]) / block;
        const size_t type_bytes = ggml_type_size(type);
        if (!type_bytes || bytes > std::numeric_limits<size_t>::max() / type_bytes) {
            invalid("tensor row byte count overflow: " + name);
        }
        bytes *= type_bytes;
        for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
            if (bytes > std::numeric_limits<size_t>::max() / static_cast<size_t>(dimensions[axis])) {
                invalid("tensor payload byte count overflow: " + name);
            }
            bytes *= static_cast<size_t>(dimensions[axis]);
        }
        if (gguf_get_tensor_size(metadata, index) != bytes || ggml_nbytes(tensor) != bytes) {
            invalid("actual tensor type/block payload byte count mismatch: " + name);
        }
        const size_t offset = gguf_get_tensor_offset(metadata, index);
        if (offset % 32 != 0) {
            invalid("unaligned tensor payload: " + name);
        }
        if (offset > std::numeric_limits<size_t>::max() - bytes) {
            invalid("tensor payload offset overflow: " + name);
        }
        intervals.emplace_back(offset, offset + bytes);
    }
    std::sort(intervals.begin(), intervals.end());
    size_t cursor = 0;
    for (const auto & interval : intervals) {
        if (cursor > std::numeric_limits<size_t>::max() - 31) {
            invalid("aligned tensor payload offset overflow");
        }
        if (interval.first != (cursor + 31) / 32 * 32) {
            invalid("overlapping or unaccounted tensor payload layout");
        }
        cursor = interval.second;
    }
    for (auto * tensor : targets) {
        tensor->flags |= GGML_TENSOR_FLAG_REEX_VISION_Q64;
    }
}

void reex_glmasr_nano_validate_payload_extent(const gguf_context * metadata, std::istream & source) {
    if (!metadata || !source.good()) {
        invalid("cannot inspect tensor payload file extent");
    }
    const std::streampos position = source.tellg();
    if (position == std::streampos(-1)) {
        invalid("cannot inspect tensor payload stream position");
    }
    source.seekg(0, std::ios::end);
    const std::streampos end = source.tellg();
    if (!source.good() || end == std::streampos(-1)) {
        invalid("cannot inspect tensor payload file extent");
    }
    source.seekg(position);
    if (!source.good()) {
        invalid("cannot restore tensor payload stream position");
    }
    const std::streamoff file_bytes = end - std::streampos(0);
    if (file_bytes < 0) {
        invalid("negative tensor payload file extent");
    }
    const size_t data_offset = gguf_get_data_offset(metadata);
    for (int64_t index = 0; index < gguf_get_n_tensors(metadata); ++index) {
        const size_t offset = gguf_get_tensor_offset(metadata, index);
        const size_t bytes = gguf_get_tensor_size(metadata, index);
        if (offset > std::numeric_limits<size_t>::max() - data_offset ||
                bytes > std::numeric_limits<size_t>::max() - data_offset - offset) {
            invalid("absolute tensor payload offset overflow");
        }
        const size_t payload_end = data_offset + offset + bytes;
        if (static_cast<uintmax_t>(payload_end) > static_cast<uintmax_t>(file_bytes)) {
            invalid(std::string("truncated tensor payload: ") + gguf_get_tensor_name(metadata, index));
        }
    }
}

void reex_glmasr_nano_require_payload_read(
        const std::istream & source, const std::string & tensor_name, size_t expected_bytes) {
    if (!source.good() || expected_bytes > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()) ||
            source.gcount() != static_cast<std::streamsize>(expected_bytes)) {
        invalid("incomplete tensor payload read: " + tensor_name);
    }
}

void reex_glmasr_nano_load_hparams(const gguf_context * metadata, clip_hparams & hparams) {
    reex_glmasr_nano_validate_metadata(metadata);
    hparams.n_embd = 1280;
    hparams.n_ff = 5120;
    hparams.n_layer = 32;
    hparams.n_head = 20;
    hparams.n_head_kv = 20;
    hparams.n_embd_head = 64;
    hparams.projection_dim = 2048;
    hparams.n_mel_bins = 128;
    hparams.proj_stack_factor = 4;
    hparams.audio_max_pos_emb = 1500;
    hparams.audio_conv_kernel_size = 3;
    hparams.ffn_op = FFN_GELU_ERF;
    hparams.eps = 1e-5f;
    hparams.rope_theta = 10000.0f;
    hparams.audio_chunk_len = 30;
    hparams.audio_sample_rate = 16000;
    hparams.audio_n_fft = 400;
    hparams.audio_window_len = 400;
    hparams.audio_hop_len = 160;
    hparams.warmup_audio_size = 3000;
}

void reex_glmasr_nano_load_tensor_fields(
        clip_model & model,
        const std::function<ggml_tensor *(const std::string &, bool)> & get_tensor) {
    model.conv1d_1_w = get_tensor("a.conv1d.1.weight", true);
    model.conv1d_1_b = get_tensor("a.conv1d.1.bias", true);
    model.conv1d_2_w = get_tensor("a.conv1d.2.weight", true);
    model.conv1d_2_b = get_tensor("a.conv1d.2.bias", true);
    model.mm_1_w = get_tensor("mm.a.mlp.1.weight", true);
    model.mm_1_b = get_tensor("mm.a.mlp.1.bias", true);
    model.mm_2_w = get_tensor("mm.a.mlp.2.weight", true);
    model.mm_2_b = get_tensor("mm.a.mlp.2.bias", true);
}

#endif
