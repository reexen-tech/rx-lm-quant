// Exercise actual CUDA Sage QK/PV with BF16 operands and their bit-exact F32 expansion.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "../../src/reex/reex_sage_attention.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct test_shape {
    int dim, nk, nq, heads, kv_heads;
};

std::vector<float> run(ggml_backend_t backend, test_shape s, reex_sage_mm_kind kind, bool bf16, bool tagged) {
    const bool qk = kind == REEX_SAGE_MM_QK;
    const int k = qk ? s.dim : s.nk;
    const int m = qk ? s.nk : s.dim;
    ggml_context * ctx = ggml_init({2 << 20, nullptr, true});
    require(ctx, "ggml_init failed");
    auto * kv = ggml_new_tensor_3d(ctx, bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, k, m, s.kv_heads);
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, s.nq, s.heads);
    auto * result = ggml_mul_mat(ctx, kv, input);
    if (tagged) {
        reex_sage_write_mm_tag(result, kind, 1.0f);
        reex_sage_stamp_meta(result, qk ? REEX_SAGE_V_UNSET : REEX_SAGE_V_TRANS, 0, false);
    }
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    auto * storage = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(storage, "CUDA allocation failed");
    std::vector<ggml_bf16_t> packed(ggml_nelements(kv));
    std::vector<float> expanded(packed.size());
    std::vector<float> activations(ggml_nelements(input));
    std::vector<float> values(ggml_nelements(result));
    for (size_t i = 0; i < packed.size(); ++i) {
        packed[i] = ggml_fp32_to_bf16(std::sin(0.143f * float(i)) * 2.5f);
        expanded[i] = ggml_bf16_to_fp32(packed[i]);
    }
    for (size_t i = 0; i < activations.size(); ++i) {
        float x = std::cos(0.17f * float(i));
        activations[i] = qk ? x : (1.0f + x) / k;
    }
    const void * data = bf16 ? static_cast<const void *>(packed.data()) : expanded.data();
    ggml_backend_tensor_set(kv, data, 0, ggml_nbytes(kv));
    ggml_backend_tensor_set(input, activations.data(), 0, ggml_nbytes(input));
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "CUDA computation failed");
    ggml_backend_tensor_get(result, values.data(), 0, ggml_nbytes(result));
    ggml_backend_buffer_free(storage);
    ggml_free(ctx);
    return values;
}

} // namespace

int main() try {
    auto * backend = ggml_backend_cuda_init(0);
    require(backend, "CUDA device required");
    // Text-like single query, audio-like unmasked window, and non-tile-aligned token counts.
    for (test_shape shape : {test_shape{128, 256, 1, 4, 1}, {64, 1500, 1500, 2, 2}, {128, 256, 43, 4, 1}}) {
        for (auto kind : {REEX_SAGE_MM_QK, REEX_SAGE_MM_PV}) {
            const auto tagged = run(backend, shape, kind, true, true);
            const auto reference = run(backend, shape, kind, false, true);
            const auto ordinary = run(backend, shape, kind, false, false);
            require(tagged == reference, "BF16 Sage disagrees with an exact F32 expansion");
            require(tagged != ordinary, "Sage tag did not change the ordinary matrix product");
            require(std::all_of(tagged.begin(), tagged.end(), [](float x) { return std::isfinite(x); }),
                    "non-finite Sage result");
        }
    }
    ggml_backend_free(backend);
    std::puts("Sage BF16 QK/PV checks passed");
    return 0;
} catch (const std::exception & error) {
    std::fprintf(stderr, "Sage BF16 test failed: %s\n", error.what());
    return 1;
}
