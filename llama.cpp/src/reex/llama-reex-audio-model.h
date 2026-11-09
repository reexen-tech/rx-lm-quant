#pragma once

#ifdef REEX_AUDIO_ADAPTERS

#include "llama.h"

LLAMA_API void llama_reex_glmasr_validate_text_storage(const llama_model * model, const char * storage);

#endif
