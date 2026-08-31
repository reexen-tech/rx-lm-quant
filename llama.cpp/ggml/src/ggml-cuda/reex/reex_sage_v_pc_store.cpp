#include "reex_sage_v_pc_store.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace reex_sage {
namespace {

struct layer_entry {
    const ggml_tensor * v_cache = nullptr;
    int32_t il = -1;
    int32_t kv_size = 0;
    int32_t n_embd = 0;
    int32_t n_stream = 0;
    std::vector<int8_t> payload;
    std::vector<float> scale;
    per_channel_v_cache_view view{};
};

std::mutex g_mu;
std::unordered_map<const ggml_tensor *, layer_entry> g_by_tensor;

const ggml_tensor * base_tensor(const ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

} // namespace

bool v_pc_env_enabled() {
    static const bool on = [] {
        const char * v = std::getenv("LLAMA_REEX_SAGE_V_PER_CHANNEL");
        return v && (!std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true"));
    }();
    return on;
}

v_scale_policy v_pc_env_policy() {
    static const v_scale_policy p = [] {
        const char * v = std::getenv("LLAMA_REEX_SAGE_V_SCALE_POLICY");
        if (v && !std::strcmp(v, "clip")) {
            return v_scale_policy::clip;
        }
        if (v && !std::strcmp(v, "reject")) {
            return v_scale_policy::reject;
        }
        // default / "grow" / "grow_requant"
        return v_scale_policy::grow_requant;
    }();
    return p;
}

bool v_pc_register_layer(int32_t il, const ggml_tensor * v_cache,
                         int32_t kv_size, int32_t n_embd_v_gqa, int32_t n_stream) {
    if (!v_pc_env_enabled() || v_cache == nullptr || kv_size <= 0 || n_embd_v_gqa <= 0 || n_stream <= 0) {
        return false;
    }
    const ggml_tensor * base = base_tensor(v_cache);
    std::lock_guard<std::mutex> lock(g_mu);
    layer_entry e;
    e.v_cache = base;
    e.il = il;
    e.kv_size = kv_size;
    e.n_embd = n_embd_v_gqa;
    e.n_stream = n_stream;
    const int64_t cap = int64_t(kv_size) * int64_t(n_stream);
    e.payload.assign(size_t(cap * n_embd_v_gqa), 0);
    e.scale.assign(size_t(n_embd_v_gqa), 1.0f);
    if (!per_channel_v_cache_init(&e.view, e.payload.data(), e.scale.data(),
                                  int32_t(cap), n_embd_v_gqa, v_pc_env_policy())) {
        return false;
    }
    e.view.n_len = 0;
    g_by_tensor[base] = std::move(e);
    return true;
}

void v_pc_unregister_all() {
    std::lock_guard<std::mutex> lock(g_mu);
    g_by_tensor.clear();
}

per_channel_v_cache_view * v_pc_find_by_tensor(const ggml_tensor * v_or_view) {
    if (!v_pc_env_enabled() || v_or_view == nullptr) {
        return nullptr;
    }
    const ggml_tensor * base = base_tensor(v_or_view);
    std::lock_guard<std::mutex> lock(g_mu);
    auto it = g_by_tensor.find(base);
    if (it == g_by_tensor.end()) {
        return nullptr;
    }
    return &it->second.view;
}

bool v_pc_append_rows(const ggml_tensor * v_cache,
                      const float * rows, bool row_major,
                      const int64_t * idxs, int32_t n_tokens) {
    if (!v_pc_env_enabled() || v_cache == nullptr || rows == nullptr || idxs == nullptr || n_tokens <= 0) {
        return false;
    }
    const ggml_tensor * base = base_tensor(v_cache);
    std::lock_guard<std::mutex> lock(g_mu);
    auto it = g_by_tensor.find(base);
    if (it == g_by_tensor.end()) {
        return false;
    }
    layer_entry & e = it->second;
    std::vector<float> tmp((size_t) e.n_embd);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int64_t slot = idxs[i];
        if (slot < 0 || slot >= e.view.n_cap) {
            return false;
        }
        if (row_major) {
            std::memcpy(tmp.data(), rows + size_t(i) * size_t(e.n_embd), sizeof(float) * size_t(e.n_embd));
        } else {
            for (int32_t c = 0; c < e.n_embd; ++c) {
                tmp[(size_t) c] = rows[size_t(c) * size_t(n_tokens) + size_t(i)];
            }
        }
        if (slot == e.view.n_len) {
            auto st = per_channel_v_cache_append_row(&e.view, tmp.data());
            if (st.rejected) {
                return false;
            }
        } else {
            for (int32_t c = 0; c < e.n_embd; ++c) {
                const float q = std::nearbyintf(tmp[(size_t) c] / e.view.scale[c]);
                const int qi = (int) std::max(-127.0f, std::min(127.0f, q));
                e.view.payload[size_t(slot) * size_t(e.n_embd) + size_t(c)] = (int8_t) qi;
            }
            if (slot + 1 > e.view.n_len) {
                e.view.n_len = int32_t(slot + 1);
            }
        }
    }
    return true;
}

} // namespace reex_sage
