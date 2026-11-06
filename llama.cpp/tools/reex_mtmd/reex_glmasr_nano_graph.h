#pragma once

#ifdef REEX_AUDIO_ADAPTERS

#include "../mtmd/clip-graph.h"

void reex_glmasr_nano_set_inputs(ggml_cgraph * graph, const clip_hparams & hparams);

struct reex_glmasr_nano_graph : clip_graph {
    reex_glmasr_nano_graph(clip_ctx * ctx, const clip_image_f32 & image) : clip_graph(ctx, image) {}

    ggml_cgraph * build() override;

private:
    ggml_tensor * f32(ggml_tensor * tensor) const;
    ggml_tensor * round_bf16(ggml_tensor * tensor) const;
    ggml_tensor * linear(ggml_tensor * input, ggml_tensor * weight, ggml_tensor * bias) const;
    ggml_tensor * layer_norm(ggml_tensor * input, ggml_tensor * weight, ggml_tensor * bias, int trace_layer = -1) const;
    ggml_tensor * conv1d(ggml_tensor * input, ggml_tensor * weight, ggml_tensor * bias, int stride) const;
    ggml_tensor * rotary(ggml_tensor * input, ggml_tensor * cosine, ggml_tensor * sine) const;
    ggml_tensor * attention(ggml_tensor * input, const clip_layer & layer,
                           ggml_tensor * cosine, ggml_tensor * sine, int index) const;
};

#endif
