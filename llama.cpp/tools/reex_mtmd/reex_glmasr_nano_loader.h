#pragma once

#ifdef REEX_AUDIO_ADAPTERS

#include <cstddef>
#include <functional>
#include <iosfwd>
#include <string>

struct gguf_context;
struct ggml_context;
struct ggml_tensor;
struct clip_hparams;
struct clip_model;

std::string reex_glmasr_nano_audio_storage(const gguf_context * metadata);
void reex_glmasr_nano_validate_metadata(const gguf_context * metadata);
void reex_glmasr_nano_validate(const gguf_context * metadata, ggml_context * tensors);
void reex_glmasr_nano_validate_payload_extent(const gguf_context * metadata, std::istream & source);
void reex_glmasr_nano_require_payload_read(
        const std::istream & source, const std::string & tensor_name, size_t expected_bytes);
void reex_glmasr_nano_load_hparams(const gguf_context * metadata, clip_hparams & hparams);
void reex_glmasr_nano_load_tensor_fields(
        clip_model & model,
        const std::function<ggml_tensor *(const std::string &, bool)> & get_tensor);

#endif
