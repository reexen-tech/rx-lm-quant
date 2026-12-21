#include "llama-reex-glmasr-quant.h"
#include "../llama-reex-ftype.h"
#include "gguf.h"
#include "hash/hash.h"
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace {
bool string_is(const gguf_context * ctx, const char * key, const char * expected) {
    const int64_t index = gguf_find_key(ctx, key);
    return index >= 0 && gguf_get_kv_type(ctx, index) == GGUF_TYPE_STRING &&
        std::strcmp(gguf_get_val_str(ctx, index), expected) == 0;
}
}

glmasr_quant_role reex_glmasr_prepare_quantization(
        const gguf_context * source, gguf_context * output, llama_ftype target) {
    if ((target != LLAMA_FTYPE_MOSTLY_Q4_0_64 && target != LLAMA_FTYPE_MOSTLY_Q8_0_64) ||
            !string_is(source, "reex.glmasr.architecture", "GlmAsrForConditionalGeneration")) {
        return glmasr_quant_role::none;
    }
#if !defined(GGML_USE_REEX_Q64) || !defined(GGML_REEX_BF16_SCALE)
    throw std::runtime_error("GLM-ASR-Nano Q64 requires GGML_USE_REEX_Q64 and GGML_REEX_BF16_SCALE");
#endif
    const bool audio = string_is(source, "reex.glmasr.role", "audio");
    const int64_t source_type = gguf_find_key(source, "general.file_type");
    if (source_type < 0 || gguf_get_kv_type(source, source_type) != GGUF_TYPE_UINT32 ||
            gguf_get_val_u32(source, source_type) != LLAMA_FTYPE_MOSTLY_BF16 ||
            !string_is(source, "reex.glmasr.storage_dtype", "bf16") ||
            !string_is(source, "general.architecture", audio ? "clip" : "llama") ||
            (!audio && !string_is(source, "reex.glmasr.role", "text"))) {
        throw std::runtime_error("GLM-ASR-Nano Q64 requires a BF16 text or audio source");
    }
    const bool q4 = target == LLAMA_FTYPE_MOSTLY_Q4_0_64;
    gguf_set_val_str(output, "reex.glmasr.source_storage_dtype", "bf16");
    gguf_set_val_str(output, "reex.glmasr.storage_dtype", q4 ? "q4_0_64" : "q8_0_64");
    gguf_set_val_str(output, GLMASR_SCALE_DTYPE, "bf16");
    if (audio) {
        gguf_set_val_str(output, "reex.glmasr.audio.weight_storage", q4 ? "Q4_0_64+BF16" : "Q8_0_64+BF16");
        gguf_set_val_str(output, GLMASR_AUDIO_PAYLOAD_SHA256, std::string(64, '0').c_str());
    }
    return audio ? glmasr_quant_role::audio : glmasr_quant_role::text;
}

void reex_glmasr_finish_audio_quantization(
        gguf_context * metadata, const std::string & path, std::ofstream & output) {
    const size_t offset = gguf_get_meta_size(metadata);
    output.flush();
    std::ifstream payload(path, std::ios::binary);
    payload.seekg(offset);
    const auto digest = hash_sha256_hex(payload, size_t(output.tellp()) - offset);
    gguf_set_val_str(metadata, GLMASR_AUDIO_PAYLOAD_SHA256, digest.c_str());
}
