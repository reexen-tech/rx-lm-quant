#pragma once

#ifdef REEX_AUDIO_ADAPTERS

#include <iosfwd>
#include <string>

struct gguf_context;
struct ggml_context;

bool reex_audio_quant_plan_present(const gguf_context * metadata);
bool reex_audio_quant_plan_metadata_key(const std::string & key);
void reex_audio_quant_plan_validate_metadata(const gguf_context * metadata);
void reex_audio_quant_plan_validate(const gguf_context * metadata, ggml_context * tensors);
void reex_audio_quant_plan_validate_payload(const gguf_context * metadata, std::istream & source);

#endif
