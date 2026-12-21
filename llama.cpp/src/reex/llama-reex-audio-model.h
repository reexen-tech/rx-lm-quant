#pragma once

#ifdef REEX_AUDIO_ADAPTERS

#include "llama.h"

void llama_reex_glmasr_validate_text_metadata(const gguf_context * metadata);
LLAMA_API void llama_reex_glmasr_validate_text_storage(const llama_model * model, const char * storage);

#endif
