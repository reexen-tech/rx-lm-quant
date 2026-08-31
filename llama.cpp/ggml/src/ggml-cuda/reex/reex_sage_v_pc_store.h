#pragma once

#include "reex_sage_v_per_channel.cuh"

#include <cstdint>

struct ggml_tensor;
struct ggml_backend_cuda_context;

namespace reex_sage {

bool v_pc_env_enabled();
v_scale_policy v_pc_env_policy();

bool v_pc_register_layer(int32_t il, const ggml_tensor * v_cache,
                         int32_t kv_size, int32_t n_embd_v_gqa, int32_t n_stream);

void v_pc_unregister_all();

per_channel_v_cache_view * v_pc_find_by_tensor(const ggml_tensor * v_or_view);

bool v_pc_append_rows(const ggml_tensor * v_cache,
                      const float * rows, bool row_major,
                      const int64_t * idxs, int32_t n_tokens);

} // namespace reex_sage

// Callable from fattn.cu (same ggml-cuda library).
bool reex_sage_try_fused_decode_per_channel_v(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
