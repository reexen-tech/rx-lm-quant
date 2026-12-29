#include "reex_glmasr_nano_mtmd.h"

#ifdef REEX_AUDIO_ADAPTERS

#include "reex_glmasr_nano_audio.h"
#include "reex_glmasr_nano_prompt.h"
#include "../mtmd/mtmd-subcontext.h"

#include <limits>
#include <stdexcept>

void reex_glmasr_nano_validate_loaded_pair(
        const char * path, const llama_model * text_model, const mtmd_models & loaded, bool no_alloc) {
    if (!loaded.a || loaded.a->proj_type != PROJECTOR_TYPE_GLMASR_NANO ||
            (no_alloc && !text_model)) {
        return;
    }
    reex_glmasr_nano_validate_text_pair(path, text_model);
}

size_t reex_glmasr_nano_valid_audio_tokens(const mtmd_image_f32 & mel) {
    const int64_t count = reex_glmasr_nano_audio_token_count(mel.audio_n_len_org);
    if (count < 0 || mel.nx() != REEX_GLMASR_AUDIO_MEL_FRAMES || mel.ny() != 128 ||
            mel.get_ro_buf().size() != static_cast<size_t>(mel.nx() * mel.ny())) {
        throw std::runtime_error("modern audio window or effective mel length is invalid");
    }
    return static_cast<size_t>(count);
}

bool reex_glmasr_nano_encode_valid_audio(mtmd_subcontext * context, const mtmd_image_f32_batch * batch,
        size_t valid_tokens, int threads, std::vector<float> & output) {
    if (!context || !batch || batch->entries.size() != 1 || !batch->is_audio) {
        return false;
    }
    const int full_tokens = context->model.n_output_tokens(&batch->entries[0]);
    const int width = context->model.n_mmproj_embd();
    if (full_tokens <= 0 || width <= 0 || valid_tokens > static_cast<size_t>(full_tokens) ||
            static_cast<size_t>(full_tokens) > std::numeric_limits<size_t>::max() / static_cast<size_t>(width)) {
        return false;
    }
    if (valid_tokens == 0) {
        output.clear();
        return true;
    }
    // The graph computes its complete padded window; crop only the returned projector prefix.
    std::vector<float> full(static_cast<size_t>(full_tokens) * width);
    if (!context->encode_batch(threads, batch, full) || full.size() != static_cast<size_t>(full_tokens) * width) {
        return false;
    }
    output.assign(full.begin(), full.begin() + valid_tokens * width);
    return true;
}

void reex_glmasr_nano_require_chunks_context(const mtmd_input_chunks * chunks, int64_t n_past, uint64_t n_ctx) {
    if (!chunks) {
        throw std::runtime_error("modern audio chunks are missing");
    }
    size_t positions = 0;
    for (size_t index = 0; index < mtmd_input_chunks_size(chunks); ++index) {
        const llama_pos count = mtmd_input_chunk_get_n_pos(mtmd_input_chunks_get(chunks, index));
        if (count < 0 || static_cast<size_t>(count) > std::numeric_limits<size_t>::max() - positions) {
            throw std::runtime_error("modern audio chunk position overflow");
        }
        positions += static_cast<size_t>(count);
    }
    reex_audio_require_context(positions, n_past, n_ctx);
}

void reex_glmasr_nano_require_chunk_context(const mtmd_input_chunk * chunk, int64_t n_past, uint64_t n_ctx) {
    if (!chunk || mtmd_input_chunk_get_n_pos(chunk) < 0) {
        throw std::runtime_error("modern audio chunk is missing or invalid");
    }
    reex_audio_require_context(static_cast<size_t>(mtmd_input_chunk_get_n_pos(chunk)), n_past, n_ctx);
}

void reex_glmasr_nano_require_plain_part(const std::string & text, const std::string & marker) {
    if (reex_glmasr_nano_normalize_prompt(text, marker) != text || text.find(marker) != std::string::npos) {
        throw std::runtime_error("explicit media parts must not contain additional audio spans or media markers");
    }
}

#endif
