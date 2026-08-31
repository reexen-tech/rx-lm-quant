#pragma once

#include "../cpy-utils.cuh"

#include <cstdint>

struct ggml_tensor;

bool reex_sage_v_pc_device_register(
        const ggml_tensor * v_cache,
        int32_t kv_size, int32_t n_embd, int32_t n_stream);

// Called at the end of ggml_cuda_op_set_rows when LLAMA_REEX_SAGE_V_PER_CHANNEL=1
// and dst is a registered V cache tensor. src0 must be F32.
void reex_sage_v_pc_on_set_rows(
        cudaStream_t stream,
        const ggml_tensor * src0,
        const ggml_tensor * idxs,
        ggml_tensor * dst);

// Device pointers for fused 1a decode (null if unavailable).
bool reex_sage_v_pc_device_buffers(
        const ggml_tensor * v_or_view,
        const int8_t ** payload_dev,
        const float ** scale_dev,
        int32_t * n_len,
        int32_t * n_cap,
        int32_t * dv);
