#include "reex_sage_v_pc_cuda.cuh"
#include "reex_sage_v_pc_store.h"
#include "reex_sage_v_per_channel.cuh"

#include "../common.cuh"

#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

struct device_layer {
    const ggml_tensor * base = nullptr;
    int32_t kv_size = 0;
    int32_t n_embd = 0;
    int32_t n_stream = 0;
    int32_t n_len = 0;       // host mirror (best-effort)
    int32_t n_cap = 0;
    int8_t * d_payload = nullptr;
    float * d_scale = nullptr;
    int32_t * d_n_len = nullptr; // device atomic max length; graph-safe
};

std::mutex g_dev_mu;
std::unordered_map<const ggml_tensor *, device_layer> g_dev;

const ggml_tensor * base_tensor(const ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

__global__ void k_v_pc_append_rows(
        const float * src,
        const int64_t * idxs,
        int8_t * payload,
        float * scale,
        int32_t * d_n_len,
        const int n_embd,
        const int n_tokens,
        const int n_cap,
        const size_t src_nb1,
        const bool grow_scale) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tokens * n_embd;
    if (tid >= total) {
        return;
    }
    const int t = tid / n_embd;
    const int c = tid % n_embd;
    const int64_t slot = idxs[t];
    if (slot < 0 || slot >= n_cap) {
        return;
    }
    const float * col = reinterpret_cast<const float *>(
            reinterpret_cast<const char *>(src) + t * src_nb1);
    const float v = col[c];
    float s = scale[c];
    if (grow_scale) {
        const float need = fabsf(v) / 127.0f;
        if (need > s) {
            scale[c] = need;
            s = need;
        }
    }
    if (s < 1e-30f) {
        s = 1.0f;
    }
    int q = __float2int_rn(v / s);
    q = max(-127, min(127, q));
    payload[slot * n_embd + c] = static_cast<int8_t>(q);

    // One thread per token updates length (graph-safe, no host sync).
    if (c == 0 && d_n_len != nullptr) {
        atomicMax(d_n_len, int(slot) + 1);
    }
}

bool alloc_layer(device_layer & e, int32_t kv_size, int32_t n_embd, int32_t n_stream) {
    e.kv_size = kv_size;
    e.n_embd = n_embd;
    e.n_stream = n_stream;
    e.n_cap = kv_size * n_stream;
    e.n_len = 0;
    CUDA_CHECK(cudaMalloc(&e.d_payload, size_t(e.n_cap) * size_t(n_embd)));
    CUDA_CHECK(cudaMalloc(&e.d_scale, size_t(n_embd) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&e.d_n_len, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(e.d_payload, 0, size_t(e.n_cap) * size_t(n_embd)));
    CUDA_CHECK(cudaMemset(e.d_n_len, 0, sizeof(int32_t)));
    std::vector<float> ones((size_t) n_embd, 1.0f);
    CUDA_CHECK(cudaMemcpy(e.d_scale, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice));
    return true;
}

} // namespace

bool reex_sage_v_pc_device_register(
        const ggml_tensor * v_cache,
        int32_t kv_size, int32_t n_embd, int32_t n_stream) {
    if (!reex_sage::v_pc_env_enabled() || v_cache == nullptr) {
        return false;
    }
    const ggml_tensor * base = base_tensor(v_cache);
    std::lock_guard<std::mutex> lock(g_dev_mu);
    if (g_dev.count(base)) {
        return true;
    }
    device_layer e;
    e.base = base;
    if (!alloc_layer(e, kv_size, n_embd, n_stream)) {
        return false;
    }
    g_dev[base] = e;
    return true;
}

void reex_sage_v_pc_on_set_rows(
        cudaStream_t stream,
        const ggml_tensor * src0,
        const ggml_tensor * idxs,
        ggml_tensor * dst) {
    if (!reex_sage::v_pc_env_enabled() || src0 == nullptr || idxs == nullptr || dst == nullptr) {
        return;
    }
    if (src0->type != GGML_TYPE_F32) {
        return;
    }

    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    const bool capturing = (capture == cudaStreamCaptureStatusActive);

    const ggml_tensor * base = base_tensor(dst);
    std::lock_guard<std::mutex> lock(g_dev_mu);
    auto it = g_dev.find(base);
    if (it == g_dev.end()) {
        if (capturing) {
            return; // cannot cudaMalloc while capturing
        }
        const int32_t n_embd_reg = int32_t(base->ne[0]);
        const int32_t kv_size = int32_t(base->ne[1]);
        const int32_t n_stream = base->ne[2] > 0 ? int32_t(base->ne[2]) : 1;
        if (n_embd_reg <= 0 || kv_size <= 0 || int(src0->ne[0]) != n_embd_reg) {
            return;
        }
        device_layer e;
        e.base = base;
        if (!alloc_layer(e, kv_size, n_embd_reg, n_stream)) {
            return;
        }
        g_dev[base] = e;
        it = g_dev.find(base);
        if (it == g_dev.end()) {
            return;
        }
        static bool logged_reg = false;
        if (!logged_reg) {
            logged_reg = true;
            fprintf(stderr, "reex_sage_v_pc: lazy register base=%p ne=[%lld,%lld,%lld] cap=%d\n",
                    (const void *) base, (long long) base->ne[0], (long long) base->ne[1],
                    (long long) base->ne[2], e.n_cap);
        }
    }
    device_layer & e = it->second;
    const int n_embd = int(src0->ne[0]);
    const int n_tokens = int(src0->ne[1]);
    if (n_embd != e.n_embd || n_tokens <= 0) {
        return;
    }
    if (idxs->type != GGML_TYPE_I64) {
        return;
    }
    const bool grow = reex_sage::v_pc_env_policy() != reex_sage::v_scale_policy::clip;
    const int total = n_tokens * n_embd;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    k_v_pc_append_rows<<<grid, block, 0, stream>>>(
            (const float *) src0->data,
            (const int64_t *) idxs->data,
            e.d_payload,
            e.d_scale,
            e.d_n_len,
            n_embd,
            n_tokens,
            e.n_cap,
            src0->nb[1],
            grow);
    CUDA_CHECK(cudaGetLastError());

    // Host mirror: optimistic bump (graph-safe). Exact value comes from d_n_len when readable.
    e.n_len = std::min(e.n_cap, e.n_len + n_tokens);

    if (!capturing) {
        int32_t dn = 0;
        CUDA_CHECK(cudaMemcpyAsync(&dn, e.d_n_len, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (dn > e.n_len) {
            e.n_len = std::min(e.n_cap, dn);
        }
    }
}

bool reex_sage_v_pc_device_buffers(
        const ggml_tensor * v_or_view,
        const int8_t ** payload_dev,
        const float ** scale_dev,
        int32_t * n_len,
        int32_t * n_cap,
        int32_t * dv) {
    if (!reex_sage::v_pc_env_enabled() || v_or_view == nullptr) {
        return false;
    }
    const ggml_tensor * base = base_tensor(v_or_view);
    std::lock_guard<std::mutex> lock(g_dev_mu);
    auto it = g_dev.find(base);
    if (it == g_dev.end() || it->second.d_payload == nullptr) {
        return false;
    }
    *payload_dev = it->second.d_payload;
    *scale_dev = it->second.d_scale;
    *n_cap = it->second.n_cap;
    *dv = it->second.n_embd;
    *n_len = it->second.n_len;
    // Registered is enough; caller may use FA k->ne[1] when host n_len is stale under graphs.
    return true;
}

extern "C" {

bool ggml_reex_sage_v_pc_enabled(void) {
    return reex_sage::v_pc_env_enabled();
}

bool ggml_reex_sage_v_pc_register_layer(int32_t il, const struct ggml_tensor * v_cache,
                                        int32_t kv_size, int32_t n_embd_v_gqa, int32_t n_stream) {
    const bool host_ok = reex_sage::v_pc_register_layer(il, v_cache, kv_size, n_embd_v_gqa, n_stream);
    const bool dev_ok = reex_sage_v_pc_device_register(v_cache, kv_size, n_embd_v_gqa, n_stream);
    return host_ok || dev_ok;
}

bool ggml_reex_sage_v_pc_append_rows(const struct ggml_tensor * v_cache,
                                     const float * rows, int row_major,
                                     const int64_t * idxs, int32_t n_tokens) {
    return reex_sage::v_pc_append_rows(v_cache, rows, row_major != 0, idxs, n_tokens);
}

void ggml_reex_sage_v_pc_unregister_all(void) {
    reex_sage::v_pc_unregister_all();
}

} // extern "C"
