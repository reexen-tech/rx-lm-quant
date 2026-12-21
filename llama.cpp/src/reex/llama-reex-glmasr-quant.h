#pragma once

#include "llama.h"
#include <iosfwd>
#include <string>

// The type IDs encode the block layout. The 16 scale bits also need an encoding.
static constexpr const char * GLMASR_SCALE_DTYPE = "reex.glmasr.quant.scale_dtype";
// SHA256 from the first tensor byte through the last tensor's alignment padding.
static constexpr const char * GLMASR_AUDIO_PAYLOAD_SHA256 = "reex.glmasr.audio.payload_sha256";

enum class glmasr_quant_role { none, text, audio };

glmasr_quant_role reex_glmasr_prepare_quantization(
        const gguf_context * source, gguf_context * output, llama_ftype target);
void reex_glmasr_finish_audio_quantization(
        gguf_context * metadata, const std::string & path, std::ofstream & output);
