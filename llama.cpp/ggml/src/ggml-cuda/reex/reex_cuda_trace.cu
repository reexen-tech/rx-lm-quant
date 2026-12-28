#include "reex_cuda_trace.cuh"

#ifdef GGML_USE_REEX_Q64
#include "reex_q64_strict_dispatch.h"

#include <array>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_set>
#endif

#include <atomic>

namespace {
std::atomic<int> g_reex_cuda_q8_mul_mat_hits{0};
std::atomic<int> g_reex_cuda_q8_mul_mat_id_hits{0};
#ifdef GGML_USE_REEX_Q64
std::atomic<int> g_reex_cuda_q64_w8a8_hits{0};
std::atomic<int> g_reex_cuda_q64_w8a8_fallbacks{0};
#ifdef GGML_REEX_BF16_SCALE
std::atomic<bool> g_reex_cuda_q64_activation_sampled{false};
#endif
std::mutex g_reex_cuda_q64_w8a8_sets_mutex;
std::unordered_set<std::string> g_reex_cuda_q64_w8a8_unique_names;
std::unordered_set<std::string> g_reex_cuda_q64_w8a8_logged_names;

static bool reex_q64_trace_enabled() {
    const char * value = std::getenv("LLAMA_REEX_Q64_TRACE");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

#ifdef GGML_REEX_BF16_SCALE
static uint16_t reex_q64_bf16_rne_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return (uint16_t) ((bits >> 16) | 64U); // mirror device quiet-NaN handling
    }
    return (uint16_t) ((bits + (0x7fffU + ((bits >> 16) & 1U))) >> 16);
}

static float reex_q64_bf16_bits_to_f32(uint16_t bits) {
    const uint32_t fbits = (uint32_t) bits << 16;
    float value = 0.0f;
    std::memcpy(&value, &fbits, sizeof(value));
    return value;
}
#endif
#endif
}

extern "C" void ggml_reex_cuda_reset_q8_stats(void) {
    g_reex_cuda_q8_mul_mat_hits.store(0, std::memory_order_relaxed);
    g_reex_cuda_q8_mul_mat_id_hits.store(0, std::memory_order_relaxed);
}

extern "C" int ggml_reex_cuda_get_q8_mul_mat_hits(void) {
    return g_reex_cuda_q8_mul_mat_hits.load(std::memory_order_relaxed);
}

extern "C" int ggml_reex_cuda_get_q8_mul_mat_id_hits(void) {
    return g_reex_cuda_q8_mul_mat_id_hits.load(std::memory_order_relaxed);
}

#ifdef GGML_USE_REEX_Q64
extern "C" void ggml_reex_cuda_reset_q64_w8a8_stats(void) {
    std::lock_guard<std::mutex> lock(g_reex_cuda_q64_w8a8_sets_mutex);
    g_reex_cuda_q64_w8a8_hits.store(0, std::memory_order_relaxed);
    g_reex_cuda_q64_w8a8_fallbacks.store(0, std::memory_order_relaxed);
#ifdef GGML_REEX_BF16_SCALE
    g_reex_cuda_q64_activation_sampled.store(false, std::memory_order_relaxed);
#endif
    g_reex_cuda_q64_w8a8_unique_names.clear();
    g_reex_cuda_q64_w8a8_logged_names.clear();
}

extern "C" int ggml_reex_cuda_get_q64_w8a8_hits(void) {
    return g_reex_cuda_q64_w8a8_hits.load(std::memory_order_relaxed);
}

extern "C" int ggml_reex_cuda_get_q64_w8a8_unique_hits(void) {
    std::lock_guard<std::mutex> lock(g_reex_cuda_q64_w8a8_sets_mutex);
    return (int) g_reex_cuda_q64_w8a8_unique_names.size();
}

extern "C" int ggml_reex_cuda_get_q64_w8a8_fallbacks(void) {
    return g_reex_cuda_q64_w8a8_fallbacks.load(std::memory_order_relaxed);
}

void ggml_reex_cuda_note_q64_w8a8_hit(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!reex_q64_is_strict_vision_weight(src0)) {
        return;
    }

    bool should_log = false;
    {
        std::lock_guard<std::mutex> lock(g_reex_cuda_q64_w8a8_sets_mutex);
        g_reex_cuda_q64_w8a8_hits.fetch_add(1, std::memory_order_relaxed);
        g_reex_cuda_q64_w8a8_unique_names.emplace(src0->name);
        if (reex_q64_trace_enabled()) {
            should_log = g_reex_cuda_q64_w8a8_logged_names.emplace(src0->name).second;
        }
    }
    if (!should_log) {
        return;
    }

#ifdef GGML_REEX_BF16_SCALE
    constexpr const char * scale_dtype = "bf16";
#else
    constexpr const char * scale_dtype = "fp16";
#endif
    const char * multiply = src0->type == GGML_TYPE_Q4_0_64 ? "int4xint8" : "int8xint8";
    std::fprintf(stderr,
        "REEX_Q64_STRICT dispatch=mmvq tensor=%s weight_type=%s group=64 weight_scale=%s activation_scale=%s "
        "multiply=%s accumulate=int32 src1_type=%s dst_type=%s ncols=%lld "
        "weight_ne=[%lld,%lld,%lld,%lld] src1_ne=[%lld,%lld,%lld,%lld] dst_ne=[%lld,%lld,%lld,%lld]\n",
        src0->name, ggml_type_name(src0->type), scale_dtype, scale_dtype,
        multiply,
        src1 ? ggml_type_name(src1->type) : "null",
        dst ? ggml_type_name(dst->type) : "null",
        (long long) (src1 ? src1->ne[1] : 0),
        (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2], (long long) src0->ne[3],
        (long long) (src1 ? src1->ne[0] : 0), (long long) (src1 ? src1->ne[1] : 0),
        (long long) (src1 ? src1->ne[2] : 0), (long long) (src1 ? src1->ne[3] : 0),
        (long long) (dst ? dst->ne[0] : 0), (long long) (dst ? dst->ne[1] : 0),
        (long long) (dst ? dst->ne[2] : 0), (long long) (dst ? dst->ne[3] : 0));
}

void ggml_reex_cuda_note_q64_w8a8_fallback(const ggml_tensor * src0, const char * reason) {
    if (!reex_q64_is_strict_vision_weight(src0)) {
        return;
    }
    bool should_log = false;
    {
        std::lock_guard<std::mutex> lock(g_reex_cuda_q64_w8a8_sets_mutex);
        g_reex_cuda_q64_w8a8_fallbacks.fetch_add(1, std::memory_order_relaxed);
        should_log = reex_q64_trace_enabled();
    }
    if (should_log) {
        std::fprintf(stderr, "REEX_Q64_STRICT dispatch=fallback tensor=%s weight_type=%s reason=%s\n",
            src0->name, ggml_type_name(src0->type), reason ? reason : "unknown");
    }
}
#endif

void ggml_reex_cuda_note_q8_mul_mat_hit(const ggml_tensor * src0) {
    if (src0 && src0->type == GGML_TYPE_Q4_K) {
        g_reex_cuda_q8_mul_mat_hits.fetch_add(1, std::memory_order_relaxed);
    }
}

void ggml_reex_cuda_note_q8_mul_mat_id_hit(const ggml_tensor * src0) {
    if (src0 && src0->type == GGML_TYPE_Q4_K) {
        g_reex_cuda_q8_mul_mat_id_hits.fetch_add(1, std::memory_order_relaxed);
    }
}

#if defined(GGML_USE_REEX_Q64) && defined(GGML_REEX_BF16_SCALE)
void ggml_reex_cuda_trace_q64_activation(
        const ggml_tensor * src0,
        const float * src1_d,
        const void * src1_q8_1,
        int64_t ne10,
        cudaStream_t stream) {
    if (src0 == nullptr || src0->type != GGML_TYPE_Q8_0_64 ||
        !reex_q64_is_strict_vision_weight(src0) ||
        src1_d == nullptr || src1_q8_1 == nullptr || ne10 < 64 ||
        !reex_q64_trace_enabled()) {
        return;
    }

    {
        std::lock_guard<std::mutex> lock(g_reex_cuda_q64_w8a8_sets_mutex);
        bool expected = false;
        if (!g_reex_cuda_q64_activation_sampled.compare_exchange_strong(expected, true, std::memory_order_relaxed)) {
            return;
        }
    }

    std::array<float, 64> x{};
    std::array<block_q8_1, 2> q_blocks{};
    CUDA_CHECK(cudaMemcpyAsync(
        x.data(), src1_d, sizeof(x), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(
        q_blocks.data(), src1_q8_1, sizeof(q_blocks), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    float amax = 0.0f;
    for (float value : x) {
        amax = fmaxf(amax, fabsf(value));
    }
    const float raw_scale = amax / 127.0f;

    uint32_t ds0_raw = 0;
    uint32_t ds1_raw = 0;
    std::memcpy(&ds0_raw, &q_blocks[0].ds, sizeof(ds0_raw));
    std::memcpy(&ds1_raw, &q_blocks[1].ds, sizeof(ds1_raw));
    const uint16_t stored_d0_bits = (uint16_t) (ds0_raw & 0xFFFFu);
    const uint16_t stored_d1_bits = (uint16_t) (ds1_raw & 0xFFFFu);
    const uint16_t expected_bits = reex_q64_bf16_rne_bits(raw_scale);

    int codes_match = 0;
    for (int i = 0; i < 64; ++i) {
        const int8_t expected_q = raw_scale == 0.0f ? 0 : (int8_t) roundf(x[i] / raw_scale);
        if (q_blocks[i / QK8_1].qs[i % QK8_1] == expected_q) {
            ++codes_match;
        }
    }

    std::fprintf(stderr,
        "REEX_Q64_A8 sample tensor=%s group=64 raw_amax=%.9g raw_scale=%.9g "
        "expected_bf16_bits=0x%04x stored_bf16_bits=[0x%04x,0x%04x] "
        "stored_scale=%.9g scale_bits_match=%s shared_scale=%s codes_match=%d/64\n",
        src0->name, amax, raw_scale,
        (unsigned) expected_bits, (unsigned) stored_d0_bits, (unsigned) stored_d1_bits,
        reex_q64_bf16_bits_to_f32(stored_d0_bits),
        stored_d0_bits == expected_bits ? "true" : "false",
        stored_d0_bits == stored_d1_bits ? "true" : "false",
        codes_match);
}
#endif
