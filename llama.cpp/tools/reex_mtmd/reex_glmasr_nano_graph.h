#pragma once

#ifdef REEX_AUDIO_ADAPTERS

#include "../mtmd/mtmd-graph.h"

void reex_glmasr_nano_set_inputs(ggml_cgraph * graph, const mtmd_hparams & hparams);

struct reex_glmasr_nano_graph : mtmd_graph {
    reex_glmasr_nano_graph(mtmd_subcontext * ctx, const mtmd_image_f32 & image) : mtmd_graph(ctx, image) {}

    ggml_cgraph * build() override;

private:
    ggml_tensor * f32(ggml_tensor * tensor) const;
    ggml_tensor * round_bf16(ggml_tensor * tensor) const;
    ggml_tensor * linear(ggml_tensor * input, ggml_tensor * weight, ggml_tensor * bias) const;
    ggml_tensor * layer_norm(ggml_tensor * input, ggml_tensor * weight, ggml_tensor * bias, int trace_layer = -1) const;
    ggml_tensor * conv1d(ggml_tensor * input, ggml_tensor * weight, ggml_tensor * bias, int stride) const;
    ggml_tensor * rotary(ggml_tensor * input, ggml_tensor * cosine, ggml_tensor * sine) const;
    ggml_tensor * attention(ggml_tensor * input, const mtmd_layer & layer,
                           ggml_tensor * cosine, ggml_tensor * sine, int index) const;
};

#endif
