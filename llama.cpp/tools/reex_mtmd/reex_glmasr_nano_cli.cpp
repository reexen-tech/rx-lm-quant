#include "reex_glmasr_nano_cli.h"

#ifdef REEX_AUDIO_ADAPTERS

#include "../../common/chat.h"

#include <stdexcept>

std::string reex_glmasr_nano_cli_default_prompt(const std::string & prompt, size_t media_count) {
    return prompt.empty() && media_count > 0 ? "Please transcribe this audio into text" : prompt;
}

void reex_glmasr_nano_cli_prepare_message(common_chat_msg & message, const std::string & marker) {
    if (marker.empty()) {
        throw std::runtime_error("modern audio CLI requires a nonempty media marker");
    }
    if (message.role != "user" || message.content.find(marker) == std::string::npos) {
        return;
    }
    if (!message.content_parts.empty()) {
        throw std::runtime_error("modern audio CLI message cannot combine string and typed content");
    }
    size_t start = 0;
    while (true) {
        const size_t next = message.content.find(marker, start);
        const std::string text = message.content.substr(start, next == std::string::npos ? next : next - start);
        if (!text.empty()) {
            message.content_parts.push_back({"text", text, ""});
        }
        if (next == std::string::npos) {
            break;
        }
        message.content_parts.push_back({"audio", "", ""});
        start = next + marker.size();
    }
    message.content.clear();
}

#endif
