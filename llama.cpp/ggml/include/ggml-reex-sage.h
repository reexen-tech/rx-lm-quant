#pragma once

// Public decls for llama.cpp graph/kv-cache to talk to ggml-cuda REEX Sage 1a store.

#include <cstdint>

struct ggml_tensor;

#ifdef __cplusplus
extern "C" {
#endif

bool ggml_reex_sage_v_pc_enabled(void);
bool ggml_reex_sage_v_pc_register_layer(int32_t il, const struct ggml_tensor * v_cache,
                                        int32_t kv_size, int32_t n_embd_v_gqa, int32_t n_stream);
bool ggml_reex_sage_v_pc_append_rows(const struct ggml_tensor * v_cache,
                                     const float * rows, int row_major,
                                     const int64_t * idxs, int32_t n_tokens);
void ggml_reex_sage_v_pc_unregister_all(void);

#ifdef __cplusplus
}
#endif
