#pragma once

#ifdef REEX_AUDIO_ADAPTERS

#include <cstddef>
#include <string>

struct common_chat_msg;

std::string reex_glmasr_nano_cli_default_prompt(const std::string & prompt, size_t media_count);
void reex_glmasr_nano_cli_prepare_message(common_chat_msg & message, const std::string & marker);

#endif
