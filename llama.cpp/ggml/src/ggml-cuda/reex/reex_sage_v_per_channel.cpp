#include "reex_sage_v_per_channel.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace reex_sage {
namespace {

inline int8_t quantize_one(float x, float scale) {
    const float q = std::nearbyintf(x / scale);
    const int qi = (int) std::max(-127.0f, std::min(127.0f, q));
    return (int8_t) qi;
}

} // namespace

bool per_channel_v_cache_init(per_channel_v_cache_view * view,
                              int8_t * payload, float * scale,
                              int32_t n_cap, int32_t dv,
                              v_scale_policy policy) {
    if (view == nullptr || payload == nullptr || scale == nullptr || n_cap <= 0 || dv <= 0) {
        return false;
    }
    view->payload = payload;
    view->scale = scale;
    view->n_cap = n_cap;
    view->n_len = 0;
    view->dv = dv;
    view->policy = policy;
    for (int32_t c = 0; c < dv; ++c) {
        scale[c] = 1.0f;
    }
    std::memset(payload, 0, (size_t) n_cap * (size_t) dv);
    return true;
}

bool per_channel_v_cache_from_float(per_channel_v_cache_view * view,
                                    const float * rows, int32_t n_rows) {
    if (view == nullptr || rows == nullptr || n_rows < 0 || n_rows > view->n_cap) {
        return false;
    }
    const int32_t dv = view->dv;
    const float tiny = std::numeric_limits<float>::min();
    for (int32_t c = 0; c < dv; ++c) {
        float amax = 0.0f;
        for (int32_t t = 0; t < n_rows; ++t) {
            amax = std::max(amax, std::fabs(rows[t * dv + c]));
        }
        view->scale[c] = std::max(amax / 127.0f, tiny);
    }
    for (int32_t t = 0; t < n_rows; ++t) {
        for (int32_t c = 0; c < dv; ++c) {
            view->payload[t * dv + c] = quantize_one(rows[t * dv + c], view->scale[c]);
        }
    }
    view->n_len = n_rows;
    return true;
}

per_channel_append_stats per_channel_v_cache_append_row(
        per_channel_v_cache_view * view, const float * row) {
    per_channel_append_stats stats{};
    if (view == nullptr || row == nullptr || view->n_len >= view->n_cap) {
        stats.rejected = true;
        return stats;
    }

    const int32_t dv = view->dv;
    const float tiny = std::numeric_limits<float>::min();
    std::vector<uint8_t> overflow((size_t) dv, 0);
    int overflow_n = 0;
    for (int32_t c = 0; c < dv; ++c) {
        const float lim = 127.0f * view->scale[c];
        if (std::fabs(row[c]) > lim + 1e-6f) {
            overflow[(size_t) c] = 1;
            ++overflow_n;
        }
    }
    stats.overflow_channels = overflow_n;

    if (overflow_n == 0) {
        const int32_t t = view->n_len;
        for (int32_t c = 0; c < dv; ++c) {
            view->payload[t * dv + c] = quantize_one(row[c], view->scale[c]);
        }
        view->n_len += 1;
        return stats;
    }

    if (view->policy == v_scale_policy::reject) {
        stats.rejected = true;
        return stats;
    }

    if (view->policy == v_scale_policy::clip) {
        const int32_t t = view->n_len;
        for (int32_t c = 0; c < dv; ++c) {
            view->payload[t * dv + c] = quantize_one(row[c], view->scale[c]);
        }
        view->n_len += 1;
        stats.clipped = true;
        return stats;
    }

    // grow_requant
    std::vector<float> new_scale(view->scale, view->scale + dv);
    for (int32_t c = 0; c < dv; ++c) {
        if (overflow[(size_t) c]) {
            new_scale[(size_t) c] = std::max(std::fabs(row[c]) / 127.0f, tiny);
        }
    }
    if (view->n_len > 0) {
        for (int32_t t = 0; t < view->n_len; ++t) {
            for (int32_t c = 0; c < dv; ++c) {
                const float hist = float(view->payload[t * dv + c]) * view->scale[c];
                view->payload[t * dv + c] = quantize_one(hist, new_scale[(size_t) c]);
            }
        }
        stats.requantized = true;
    }
    for (int32_t c = 0; c < dv; ++c) {
        view->scale[c] = new_scale[(size_t) c];
    }
    const int32_t t = view->n_len;
    for (int32_t c = 0; c < dv; ++c) {
        view->payload[t * dv + c] = quantize_one(row[c], view->scale[c]);
    }
    view->n_len += 1;
    return stats;
}

void per_channel_v_cache_dequantize_row(
        const per_channel_v_cache_view * view, int32_t token, float * out) {
    if (view == nullptr || out == nullptr || token < 0 || token >= view->n_len) {
        return;
    }
    for (int32_t c = 0; c < view->dv; ++c) {
        out[c] = float(view->payload[token * view->dv + c]) * view->scale[c];
    }
}

} // namespace reex_sage
