#include "reex_bf16_pipeline.h"

#ifdef GGML_REEX_BF16_PIPELINE

#include <limits>
#include <stdexcept>

uint32_t reex_bf16_pipeline_graph_max_nodes(
        uint32_t base_max_nodes, uint32_t n_layer, uint64_t moe_extra_roundtrips) {
    // Per layer: 7 Linear, 2 norm, 4 attention, SwiGLU, FFN return,
    // 2 RoPE, 2 residual and optional cvec outputs; plus 6 optional FFN
    // bias/scale boundaries and 2 extra boundaries in the SiLU clamp branch.
    constexpr uint64_t roundtrips_per_layer = 20 + 6 + 2;
    constexpr uint64_t global_roundtrips = 3; // Embedding, final norm and head.
    // These boundaries consume F32: at most one CONT plus the two casts.
    constexpr uint64_t tensors_per_roundtrip = 3;
    const uint64_t available_roundtrips =
            (uint64_t(std::numeric_limits<uint32_t>::max()) - base_max_nodes) / tensors_per_roundtrip;
    const uint64_t fixed_roundtrips = global_roundtrips + roundtrips_per_layer * uint64_t(n_layer);
    // MoE aggregation rounds each add after the first selected expert.
    // Check before adding/multiplying an arbitrary caller-supplied uint64 count.
    if (fixed_roundtrips > available_roundtrips ||
            moe_extra_roundtrips > available_roundtrips - fixed_roundtrips) {
        throw std::overflow_error("BF16 pipeline graph capacity exceeds uint32_t");
    }
    const uint64_t max_nodes = uint64_t(base_max_nodes) +
            tensors_per_roundtrip * (fixed_roundtrips + moe_extra_roundtrips);
    return static_cast<uint32_t>(max_nodes);
}

#endif
