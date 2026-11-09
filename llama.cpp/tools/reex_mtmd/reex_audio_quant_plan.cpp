#include "reex_audio_quant_plan.h"

#ifdef REEX_AUDIO_ADAPTERS

#include "ggml.h"
#include "gguf.h"
#include "hash/hash.h"

extern "C" {
#include "hash/sha256/sha256.h"
}

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <istream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const std::string prefix = "reex.audio.quant.";
const std::array<const char *, 9> array_fields = {{
    "tensor_names", "tensor_roles", "source_types", "tensor_types", "logical_shapes", "stored_shapes",
    "reasons", "source_payload_sha256", "payload_sha256",
}};

[[noreturn]] void invalid(const std::string & message) {
    throw std::runtime_error("REEX audio quant plan: " + message);
}

void canonical_value(const std::string & value) {
    if (value.empty() || !std::all_of(value.begin(), value.end(), [](unsigned char c) {
                return c >= 32 && c <= 126;
            })) {
        invalid("plan values must be nonempty printable ASCII");
    }
}

int64_t key(const gguf_context * metadata, const std::string & field, gguf_type type) {
    const std::string name = prefix + field;
    const int64_t id = gguf_find_key(metadata, name.c_str());
    if (id < 0 || gguf_get_kv_type(metadata, id) != type) {
        invalid("missing or wrong metadata type: " + name);
    }
    return id;
}

std::string text(const gguf_context * metadata, const std::string & field) {
    const std::string result = gguf_get_val_str(metadata, key(metadata, field, GGUF_TYPE_STRING));
    canonical_value(result);
    return result;
}

bool is_digest(const std::string & value) {
    return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

std::vector<int64_t> shape(const std::string & value) {
    std::vector<int64_t> result;
    size_t start = 0;
    int64_t elements = 1;
    while (start < value.size()) {
        const size_t comma = value.find(',', start);
        const size_t end = comma == std::string::npos ? value.size() : comma;
        int64_t dimension = 0;
        const auto parsed = std::from_chars(value.data() + start, value.data() + end, dimension);
        if (value[start] < '1' || value[start] > '9' || parsed.ec != std::errc{} ||
                parsed.ptr != value.data() + end || dimension <= 0 || result.size() >= GGML_MAX_DIMS) {
            invalid("invalid logical/stored shape: " + value);
        }
        if (elements > std::numeric_limits<int64_t>::max() / dimension) {
            invalid("logical/stored shape element count overflow: " + value);
        }
        elements *= dimension;
        result.push_back(dimension);
        if (comma == std::string::npos) {
            return result;
        }
        start = comma + 1;
    }
    invalid("invalid logical/stored shape: " + value);
}

struct plan {
    std::array<std::vector<std::string>, 9> columns;
};

plan read_plan(const gguf_context * metadata) {
    if (!metadata) {
        invalid("missing GGUF metadata");
    }
    const int64_t audio = gguf_find_key(metadata, "clip.has_audio_encoder");
    const int64_t vision = gguf_find_key(metadata, "clip.has_vision_encoder");
    const int64_t generated = gguf_find_key(metadata, "clip.has_gen_audio_encoder");
    if (audio < 0 || vision < 0 || gguf_get_kv_type(metadata, audio) != GGUF_TYPE_BOOL ||
            gguf_get_kv_type(metadata, vision) != GGUF_TYPE_BOOL ||
            !gguf_get_val_bool(metadata, audio) || gguf_get_val_bool(metadata, vision) ||
            (generated >= 0 && (gguf_get_kv_type(metadata, generated) != GGUF_TYPE_BOOL ||
                               gguf_get_val_bool(metadata, generated)))) {
        invalid("v1 requires a pure audio encoder");
    }
    for (int64_t id = 0; id < gguf_get_n_kv(metadata); ++id) {
        const std::string name = gguf_get_key(metadata, id);
        if (name.compare(0, prefix.size(), prefix) == 0 && !reex_audio_quant_plan_metadata_key(name)) {
            invalid("unknown plan metadata: " + name);
        }
        if (name.compare(0, 18, "reex.vision.quant.") == 0) {
            invalid("audio and vision quant plans cannot be combined");
        }
    }
    const uint32_t version = gguf_get_val_u32(metadata, key(metadata, "schema_version", GGUF_TYPE_UINT32));
    const std::string mode = text(metadata, "mode");
    const bool q4 = version == 2 && mode == "w4a8";
    if ((!q4 && (version != 1 || mode != "w8a8")) ||
            text(metadata, "modality") != "audio" ||
            gguf_get_val_u32(metadata, key(metadata, "block_size", GGUF_TYPE_UINT32)) != 64 ||
            text(metadata, "scale_dtype") != "bf16" || text(metadata, "fallback_dtype") != "bf16" ||
            gguf_get_val_bool(metadata, key(metadata, "pad", GGUF_TYPE_BOOL)) ||
            text(metadata, "weight_quantization") != "basic-quantization") {
        invalid("unsupported audio Q64 schema/mode policy");
    }
#ifndef GGML_USE_REEX_Q64
    invalid("requires a GGML_USE_REEX_Q64 build");
#endif
#ifndef GGML_REEX_BF16_SCALE
    invalid("BF16 scale does not match this build");
#endif
    const std::string source_audio = text(metadata, "source_bf16_audio_sha256");
    const std::string source_text = text(metadata, "source_bf16_text_sha256");
    const std::string digest = text(metadata, "plan_sha256");
    if (!is_digest(source_audio) || !is_digest(source_text) || !is_digest(digest)) {
        invalid("invalid source or plan SHA256");
    }
    plan result;
    const size_t count = static_cast<size_t>(gguf_get_n_tensors(metadata));
    if (!count) {
        invalid("empty tensor set");
    }
    for (size_t column = 0; column < array_fields.size(); ++column) {
        const int64_t id = key(metadata, array_fields[column], GGUF_TYPE_ARRAY);
        if (gguf_get_arr_type(metadata, id) != GGUF_TYPE_STRING || gguf_get_arr_n(metadata, id) != count) {
            invalid(std::string("wrong tensor array type or coverage: ") + array_fields[column]);
        }
        for (size_t row = 0; row < count; ++row) {
            const std::string value = gguf_get_arr_str(metadata, id, row);
            canonical_value(value);
            result.columns[column].push_back(value);
        }
    }
    const std::set<std::string> linear_roles = {
        "encoder_attention_query", "encoder_attention_key", "encoder_attention_value",
        "encoder_attention_output", "encoder_mlp_up", "encoder_mlp_down", "projector_linear",
    };
    std::map<std::string, size_t> ordered;
    size_t target_count = 0;
    for (size_t row = 0; row < count; ++row) {
        const std::string & name = result.columns[0][row];
        if (!ordered.emplace(name, row).second || gguf_find_tensor(metadata, name.c_str()) < 0) {
            invalid("duplicate or unknown tensor: " + name);
        }
        const auto logical = shape(result.columns[4][row]);
        const auto stored = shape(result.columns[5][row]);
        const bool linear = linear_roles.count(result.columns[1][row]);
        if (logical != stored || result.columns[4][row] != result.columns[5][row]) {
            invalid("padding is unsupported in v1: " + name);
        }
        const std::string & reason = result.columns[6][row];
        if ((linear && (reason != "target-linear" || stored.size() != 2 || stored[0] % 64 != 0 ||
                        stored[1] <= 1 || result.columns[3][row] != (q4 ? "Q4_0_64" : "Q8_0_64"))) ||
                (!linear && ((reason != "convolution" && reason != "normalization" && reason != "bias") ||
                             result.columns[1][row] != reason || result.columns[3][row] != "BF16")) ||
                (!linear && ((reason == "convolution" && stored.size() < 3) ||
                             (reason != "convolution" && stored.size() != 1))) ||
                result.columns[2][row] != "BF16" || !is_digest(result.columns[7][row]) ||
                !is_digest(result.columns[8][row]) ||
                (!linear && result.columns[7][row] != result.columns[8][row])) {
            invalid("invalid role/type/source/payload policy: " + name);
        }
        target_count += linear;
    }
    if (!target_count) {
        invalid("quant plan has no target Linear tensors");
    }
    // Version 1 remains byte-for-byte canonical with the reviewed M5 plans.
    std::string canonical = std::string(q4 ? "reex-audio-quant-plan-v2\naudio\nw4a8\n" :
        "reex-audio-quant-plan-v1\naudio\nw8a8\n") + "64\nbf16\nbf16\n0\n"
        "basic-quantization\n" + source_audio + "\n" + source_text + "\n";
    for (const auto & item : ordered) {
        for (size_t column = 0; column < array_fields.size(); ++column) {
            canonical += result.columns[column][item.second];
            canonical += column + 1 == array_fields.size() ? '\n' : '\t';
        }
    }
    if (hash_sha256_hex(canonical.data(), canonical.size()) != digest) {
        invalid("plan SHA256 disagrees with canonical policy/tensor records");
    }
    return result;
}

} // namespace

bool reex_audio_quant_plan_present(const gguf_context * metadata) {
    if (metadata) {
        for (int64_t id = 0; id < gguf_get_n_kv(metadata); ++id) {
            const std::string name = gguf_get_key(metadata, id);
            if (name.compare(0, prefix.size(), prefix) == 0) {
                return true;
            }
        }
    }
    return false;
}

bool reex_audio_quant_plan_metadata_key(const std::string & name) {
    static const std::set<std::string> fields = {
        "schema_version", "modality", "mode", "block_size", "scale_dtype", "fallback_dtype", "pad",
        "weight_quantization", "source_bf16_audio_sha256", "source_bf16_text_sha256", "plan_sha256",
        "tensor_names", "tensor_roles", "source_types", "tensor_types", "logical_shapes", "stored_shapes",
        "reasons", "source_payload_sha256", "payload_sha256",
    };
    return name.compare(0, prefix.size(), prefix) == 0 && fields.count(name.substr(prefix.size()));
}

void reex_audio_quant_plan_validate_metadata(const gguf_context * metadata) {
    read_plan(metadata);
}

void reex_audio_quant_plan_validate(const gguf_context * metadata, ggml_context * tensors) {
    const plan parsed = read_plan(metadata);
    if (!tensors) {
        invalid("missing tensor context");
    }
    std::vector<ggml_tensor *> targets;
    for (size_t row = 0; row < parsed.columns[0].size(); ++row) {
        const std::string & name = parsed.columns[0][row];
        const int64_t id = gguf_find_tensor(metadata, name.c_str());
        ggml_tensor * tensor = ggml_get_tensor(tensors, name.c_str());
        const ggml_type expected = parsed.columns[3][row] == "Q8_0_64" ? GGML_TYPE_Q8_0_64 :
            parsed.columns[3][row] == "Q4_0_64" ? GGML_TYPE_Q4_0_64 : GGML_TYPE_BF16;
        if (!tensor || tensor->type != expected || gguf_get_tensor_type(metadata, id) != expected) {
            invalid("actual tensor type disagrees with plan: " + name);
        }
        const auto dimensions = shape(parsed.columns[5][row]);
        const int64_t * actual = gguf_get_tensor_ne(metadata, id);
        for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
            const int64_t dimension = static_cast<size_t>(axis) < dimensions.size() ? dimensions[axis] : 1;
            if (tensor->ne[axis] != dimension || actual[axis] != dimension) {
                invalid("actual tensor shape disagrees with plan: " + name);
            }
        }
        if (expected == GGML_TYPE_Q8_0_64 || expected == GGML_TYPE_Q4_0_64) {
            targets.push_back(tensor);
        } else if (tensor->flags & GGML_TENSOR_FLAG_REEX_VISION_Q64) {
            invalid("BF16 retained tensor has a strict Q64 flag: " + name);
        }
    }
    for (ggml_tensor * tensor : targets) {
        tensor->flags |= GGML_TENSOR_FLAG_REEX_VISION_Q64;
    }
}

void reex_audio_quant_plan_validate_payload(const gguf_context * metadata, std::istream & source) {
    const plan parsed = read_plan(metadata);
    const std::streampos position = source.tellg();
    if (!source.good() || position == std::streampos(-1)) {
        invalid("cannot inspect payload stream");
    }
    std::array<unsigned char, 1024 * 1024> buffer;
    for (size_t row = 0; row < parsed.columns[0].size(); ++row) {
        const std::string & name = parsed.columns[0][row];
        const int64_t id = gguf_find_tensor(metadata, name.c_str());
        const size_t relative = gguf_get_tensor_offset(metadata, id);
        const size_t data_offset = gguf_get_data_offset(metadata);
        if (relative > std::numeric_limits<size_t>::max() - data_offset ||
                data_offset + relative > static_cast<uintmax_t>(std::numeric_limits<std::streamoff>::max())) {
            invalid("absolute payload stream offset overflow: " + name);
        }
        source.seekg(static_cast<std::streamoff>(data_offset + relative));
        sha256_t hash;
        sha256_init(&hash);
        size_t remaining = gguf_get_tensor_size(metadata, id);
        while (remaining) {
            const size_t bytes = std::min(remaining, buffer.size());
            source.read(reinterpret_cast<char *>(buffer.data()), static_cast<std::streamsize>(bytes));
            if (!source.good() || source.gcount() != static_cast<std::streamsize>(bytes)) {
                invalid("incomplete tensor payload: " + name);
            }
            sha256_update(&hash, buffer.data(), bytes);
            remaining -= bytes;
        }
        unsigned char digest[SHA256_DIGEST_SIZE];
        sha256_final(&hash, digest);
        static constexpr char hex[] = "0123456789abcdef";
        std::string actual;
        for (unsigned char byte : digest) {
            actual.push_back(hex[byte >> 4]);
            actual.push_back(hex[byte & 15]);
        }
        if (actual != parsed.columns[8][row]) {
            invalid("tensor payload SHA256 mismatch: " + name);
        }
    }
    source.seekg(position);
    if (!source.good()) {
        invalid("cannot restore payload stream position");
    }
}

#endif
