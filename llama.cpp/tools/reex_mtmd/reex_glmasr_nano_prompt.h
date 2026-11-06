#pragma once

#ifdef REEX_AUDIO_ADAPTERS

#include "../mtmd/mtmd.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

struct gguf_context;
struct llama_model;

using reex_glmasr_text_metadata = std::function<std::string(const std::string &)>;

MTMD_API void reex_glmasr_nano_validate_pair_fields(
        const gguf_context * audio, const reex_glmasr_text_metadata & text_field);
MTMD_API void reex_glmasr_nano_validate_text_pair(const char * audio_path, const llama_model * text_model);
MTMD_API int32_t reex_glmasr_nano_text_context(const llama_model * text_model);

// The processor template's complete audio span becomes one MTMD media marker.
MTMD_API std::string reex_glmasr_nano_normalize_prompt(const std::string & rendered, const std::string & marker);

MTMD_API void reex_audio_require_context(
        size_t positions, int64_t n_past, uint64_t n_ctx, size_t reserve = 0);

#endif
