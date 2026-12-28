#pragma once

#ifdef GGML_REEX_BF16_PIPELINE

#include <cstdint>
uint32_t reex_bf16_pipeline_graph_max_nodes(
        uint32_t base_max_nodes, uint32_t n_layer, uint64_t moe_extra_roundtrips = 0);

#endif
