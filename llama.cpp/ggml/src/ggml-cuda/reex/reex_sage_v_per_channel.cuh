#pragma once

// REEX Sage path-1a: per-channel INT8 V cache ABI + host helpers.
//
// Goal: enable true INT8×INT8→INT32 PV without per-tile requant of Q8_0 rows:
//
//   Acc[c] = Σ_t int32(p8[t]) * int32(v_payload[t, c])
//   O[c]   = float(Acc[c]) * scale_p * scale_v[c]
//
// Layout (per KV head, logical):
//   v_payload : int8  [n_kv_cap, head_dim_v]
//   v_scale   : f32   [head_dim_v]     // shared across tokens
//
// Incremental decode policies (must match Python PerChannelVCache):
//   grow_requant : if |V_new[c]| > 127*scale[c], raise scale[c] and requant history
//   clip         : keep scale, saturate new payload to [-127,127]
//   reject       : fail hard on overflow (debug)
//
// Env gate:
//   LLAMA_REEX_SAGE_V_PER_CHANNEL=1
//   LLAMA_REEX_SAGE_V_SCALE_POLICY=grow_requant|clip|reject
//
// Status (decode-only): device side-store via set_rows lazy register;
// fattn tries reex_sage_try_fused_decode_per_channel_v first.
// Prefill / llama-kv-cache explicit register: not required (lazy path).

#include <cstdint>

namespace reex_sage {

enum class v_scale_policy : uint32_t {
    grow_requant = 0,
    clip = 1,
    reject = 2,
};

struct per_channel_v_cache_view {
    int8_t * payload;      // [n_cap * Dv], row-major token-major
    float * scale;         // [Dv]
    int32_t n_cap;
    int32_t n_len;
    int32_t dv;
    v_scale_policy policy;
};

struct per_channel_append_stats {
    int overflow_channels;
    bool requantized;
    bool clipped;
    bool rejected;
};

// Initialize empty cache (scales=1, length=0).
bool per_channel_v_cache_init(per_channel_v_cache_view * view,
                              int8_t * payload, float * scale,
                              int32_t n_cap, int32_t dv,
                              v_scale_policy policy);

// Bulk-quantize contiguous float rows [n_rows, dv] into an empty/init view.
bool per_channel_v_cache_from_float(per_channel_v_cache_view * view,
                                    const float * rows, int32_t n_rows);

// Append one decode row [dv]. Returns stats; on reject, length unchanged.
per_channel_append_stats per_channel_v_cache_append_row(
        per_channel_v_cache_view * view, const float * row);

// Dequantize one stored token into float out[dv].
void per_channel_v_cache_dequantize_row(
        const per_channel_v_cache_view * view, int32_t token, float * out);

} // namespace reex_sage
