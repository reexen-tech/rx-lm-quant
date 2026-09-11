#include "reex_q64_strict_dispatch.h"

#ifdef GGML_USE_REEX_Q64
#include "reex_q64_strict_trace.h"
#endif

#include <cstdlib>
#include <cstdio>

static void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "test-reex-q64-strict-dispatch: %s\n", message);
        std::abort();
    }
}

#ifdef GGML_USE_REEX_Q64
static ggml_tensor make_tensor(ggml_type type, const char * name) {
    ggml_tensor tensor = {};
    tensor.type = type;
    std::snprintf(tensor.name, sizeof(tensor.name), "%s", name);
    return tensor;
}

static void test_stats_follow_tensor_flags() {
    ggml_reex_cuda_reset_q64_w8a8_stats();

    ggml_tensor strict_q8 = make_tensor(
        GGML_TYPE_Q8_0_64, "encoder.alpha.weight");
    ggml_tensor strict_q4 = make_tensor(
        GGML_TYPE_Q4_0_64, "encoder.beta.weight");
    strict_q8.flags |= GGML_TENSOR_FLAG_REEX_VISION_Q64;
    strict_q4.flags |= GGML_TENSOR_FLAG_REEX_VISION_Q64;
    ggml_tensor ordinary = make_tensor(
        GGML_TYPE_Q8_0_64, "ordinary.weight");
    ggml_tensor src1 = make_tensor(GGML_TYPE_F32, "activation");
    ggml_tensor dst = make_tensor(GGML_TYPE_F32, "output");

    ggml_reex_cuda_note_q64_w8a8_hit(&ordinary, &src1, &dst);
    ggml_reex_cuda_note_q64_w8a8_hit(&strict_q8, &src1, &dst);
    ggml_reex_cuda_note_q64_w8a8_hit(&strict_q8, &src1, &dst);
    ggml_reex_cuda_note_q64_w8a8_hit(&strict_q4, &src1, &dst);
    require(ggml_reex_cuda_get_q64_w8a8_hits() == 3,
            "registered Q64 hits were not counted");
    require(ggml_reex_cuda_get_q64_w8a8_unique_hits() == 2,
            "registered Q64 names were not deduplicated");

    ggml_reex_cuda_note_q64_w8a8_fallback(&ordinary, "ignored");
    ggml_reex_cuda_note_q64_w8a8_fallback(&strict_q8, "test-q8");
    require(ggml_reex_cuda_get_q64_w8a8_fallbacks() == 1,
            "registered Q64 fallback was not counted");

    ggml_reex_cuda_reset_q64_w8a8_stats();
    require(ggml_reex_cuda_get_q64_w8a8_hits() == 0,
            "stats reset did not clear hits");
    require(ggml_reex_cuda_get_q64_w8a8_unique_hits() == 0,
            "stats reset did not clear unique hits");
    require(ggml_reex_cuda_get_q64_w8a8_fallbacks() == 0,
            "stats reset did not clear fallbacks");
}
#endif

int main() {
#ifdef GGML_USE_REEX_Q64
    test_stats_follow_tensor_flags();
#endif
    return 0;
}
