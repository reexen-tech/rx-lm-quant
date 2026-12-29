#pragma once

#ifdef REEX_AUDIO_ADAPTERS

#include "../mtmd/mtmd.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct mtmd_subcontext;
struct mtmd_models;
struct mtmd_image_f32;
struct mtmd_image_f32_batch;

MTMD_API bool reex_glmasr_nano_is_modern_context(const mtmd_context * context);
MTMD_API void reex_glmasr_nano_validate_loaded_pair(
    const char * path, const llama_model * text_model, const mtmd_models & loaded, bool no_alloc);
MTMD_API size_t reex_glmasr_nano_valid_audio_tokens(const mtmd_image_f32 & mel);
MTMD_API bool reex_glmasr_nano_encode_valid_audio(
    mtmd_subcontext * context, const mtmd_image_f32_batch * batch, size_t valid_tokens,
    int threads, std::vector<float> & output);
MTMD_API void reex_glmasr_nano_require_chunks_context(
    const mtmd_input_chunks * chunks, int64_t n_past, uint64_t n_ctx);
MTMD_API void reex_glmasr_nano_require_chunk_context(
    const mtmd_input_chunk * chunk, int64_t n_past, uint64_t n_ctx);
MTMD_API void reex_glmasr_nano_require_plain_part(const std::string & text, const std::string & marker);

#endif
