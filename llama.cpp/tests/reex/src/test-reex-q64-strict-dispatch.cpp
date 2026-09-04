#include "reex_q64_strict_dispatch.h"

#if defined(GGML_USE_REEX_Q64) && defined(GGML_REEX_BF16_SCALE)
#include "reex_q64_strict_trace.h"
#endif

#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>

static void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "test-reex-q64-strict-dispatch: %s\n", message);
        std::abort();
    }
}

#if defined(GGML_USE_REEX_Q64) && defined(GGML_REEX_BF16_SCALE)
static void set_trace_env(const char * value) {
#ifdef _WIN32
    _putenv_s("LLAMA_REEX_Q64_TRACE", value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv("LLAMA_REEX_Q64_TRACE");
    } else {
        setenv("LLAMA_REEX_Q64_TRACE", value, 1);
    }
#endif
}
#endif

static void test_strict_names() {
    std::vector<std::string> accepted = { "mm.0.weight", "mm.2.weight" };
    constexpr const char * suffixes[] = { "attn_qkv", "attn_out", "ffn_up" };
    for (int block = 0; block <= 26; ++block) {
        for (const char * suffix : suffixes) {
            accepted.emplace_back("v.blk." + std::to_string(block) + "." + suffix + ".weight");
        }
    }

    require(accepted.size() == 83, "accepted set must contain exactly 83 names");
    for (const std::string & name : accepted) {
        require(reex_q64_is_strict_vision_w8a8_name(name.c_str()), name.c_str());
    }

    constexpr const char * rejected[] = {
        nullptr,
        "",
        "mm.0.weight.extra",
        "mm.0.bias",
        "mm.1.weight",
        "mm.2.weight.extra",
        "mm.2.bias",
        "v.blk.00.attn_qkv.weight",
        "v.blk.01.attn_out.weight",
        "v.blk.27.attn_qkv.weight",
        "v.blk.999.ffn_up.weight",
        "v.blk.-1.ffn_up.weight",
        "v.blk.0x.attn_qkv.weight",
        "v.blk.26x.attn_out.weight",
        "v.blk.9..ffn_up.weight",
        "v.blk.0.attn_qkv.weight.extra",
        "v.blk.0.attn_q.weight",
        "v.blk.0.attn_qkv.bias",
        "v.blk.0.ffn_down.weight",
        "v.blk.26.attn_out.weight.extra",
        "xv.blk.0.attn_qkv.weight",
    };
    for (const char * name : rejected) {
        require(!reex_q64_is_strict_vision_w8a8_name(name), "invalid name was accepted");
    }
}

#if defined(GGML_USE_REEX_Q64) && defined(GGML_REEX_BF16_SCALE)
static ggml_tensor make_tensor(ggml_type type, const char * name) {
    ggml_tensor tensor = {};
    tensor.type = type;
    std::snprintf(tensor.name, sizeof(tensor.name), "%s", name);
    return tensor;
}

static void test_stats_without_trace() {
    set_trace_env(nullptr);
    ggml_reex_cuda_reset_q64_w8a8_stats();

    ggml_tensor strict = make_tensor(GGML_TYPE_Q8_0_64, "v.blk.0.attn_qkv.weight");
    ggml_tensor ordinary = make_tensor(GGML_TYPE_Q8_0_64, "ordinary.weight");
    ggml_tensor wrong_type = make_tensor(GGML_TYPE_Q8_0, "v.blk.1.attn_out.weight");
    ggml_tensor src1 = make_tensor(GGML_TYPE_F32, "activation");
    ggml_tensor dst = make_tensor(GGML_TYPE_F32, "output");

    ggml_reex_cuda_note_q64_w8a8_hit(&ordinary, &src1, &dst);
    ggml_reex_cuda_note_q64_w8a8_hit(&wrong_type, &src1, &dst);
    require(ggml_reex_cuda_get_q64_w8a8_hits() == 0, "ordinary Q8_0_64 changed hits");
    require(ggml_reex_cuda_get_q64_w8a8_unique_hits() == 0, "ordinary Q8_0_64 changed unique hits");

    ggml_reex_cuda_note_q64_w8a8_hit(&strict, &src1, &dst);
    ggml_reex_cuda_note_q64_w8a8_hit(&strict, &src1, &dst);
    require(ggml_reex_cuda_get_q64_w8a8_hits() == 2, "strict repeated hits were not counted");
    require(ggml_reex_cuda_get_q64_w8a8_unique_hits() == 1, "strict repeated name was not deduplicated");

    set_trace_env("0");
    ggml_tensor strict_second = make_tensor(GGML_TYPE_Q8_0_64, "mm.2.weight");
    ggml_reex_cuda_note_q64_w8a8_hit(&strict_second, &src1, &dst);
    require(ggml_reex_cuda_get_q64_w8a8_hits() == 3, "trace=0 suppressed a strict hit");
    require(ggml_reex_cuda_get_q64_w8a8_unique_hits() == 2, "trace=0 suppressed a unique hit");

    ggml_reex_cuda_note_q64_w8a8_fallback(&ordinary, "ignored");
    ggml_reex_cuda_note_q64_w8a8_fallback(&strict, "test");
    require(ggml_reex_cuda_get_q64_w8a8_fallbacks() == 1, "fallback classifier was not strict");

    ggml_reex_cuda_reset_q64_w8a8_stats();
    require(ggml_reex_cuda_get_q64_w8a8_hits() == 0, "reset did not clear hits");
    require(ggml_reex_cuda_get_q64_w8a8_unique_hits() == 0, "reset did not clear unique hits");
    require(ggml_reex_cuda_get_q64_w8a8_fallbacks() == 0, "reset did not clear fallbacks");

    ggml_reex_cuda_note_q64_w8a8_hit(&strict, &src1, &dst);
    require(ggml_reex_cuda_get_q64_w8a8_hits() == 1, "recording after reset failed");
    require(ggml_reex_cuda_get_q64_w8a8_unique_hits() == 1, "unique recording after reset failed");
}
#endif

int main() {
    test_strict_names();
#if defined(GGML_USE_REEX_Q64) && defined(GGML_REEX_BF16_SCALE)
    test_stats_without_trace();
#endif
    return 0;
}
