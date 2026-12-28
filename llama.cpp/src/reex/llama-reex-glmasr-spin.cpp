#include "llama-reex-glmasr-spin.h"
#include "llama-impl.h"
#include "llama-model.h"

namespace reex_glmasr_spin {

void configure(const gguf_context * ctx, llama_model & model) {
    const auto spin = read(ctx);
    if (!spin.r3 && !spin.r4) {
        return;
    }
    const auto & hparams = model.hparams;
    if (model.arch != LLM_ARCH_LLAMA || hparams.n_layer() != 28 || hparams.n_embd != 2048 || hparams.n_expert) {
        throw std::runtime_error("GLM-ASR rotations require the Nano text decoder");
    }
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (hparams.n_head(il) != 16 || hparams.n_head_kv(il) != 4 ||
                hparams.n_embd_head_k(il) != 128 || hparams.n_embd_head_v(il) != 128 ||
                hparams.n_rot(il) != 128 || hparams.n_ff(il) != 6144) {
            throw std::runtime_error("GLM-ASR rotation dimensions do not match the decoder");
        }
        if (spin.r4) {
            // Folded down weights need the matching activation transform even in text-only inference.
            model.hdmd.weight_blocks.emplace("blk." + std::to_string(il) + ".ffn_down.weight", 64);
        }
    }
    LLAMA_LOG_INFO("load_hparams: GLM-ASR SpinQuant post-RoPE QK R3=%d FFN down R4=%d layers=%u\n",
            spin.r3 ? 128 : 0, spin.r4 ? 64 : 0, hparams.n_layer());
}

} // namespace reex_glmasr_spin
