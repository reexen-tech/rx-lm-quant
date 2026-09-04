#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

struct test_data {
    std::vector<float> weights;
    std::vector<float> activations;
    std::vector<uint8_t> quantized_weights;
};

static test_data make_test_data(ggml_type weight_type, int64_t k, int64_t n, int64_t tokens) {
    test_data data;
    data.weights.resize((size_t) k * n);
    data.activations.resize((size_t) k * tokens);

    for (int64_t row = 0; row < n; ++row) {
        for (int64_t col = 0; col < k; ++col) {
            // Keep the dot products away from zero so an FP16/BF16 activation
            // scale mismatch cannot hide behind an absolute-error tolerance.
            data.weights[(size_t) row * k + col] =
                0.125f + (float) ((row * 29 + col * 17) % 113) * 0.03125f;
        }
    }

    for (int64_t token = 0; token < tokens; ++token) {
        for (int64_t col = 0; col < k; ++col) {
            data.activations[(size_t) token * k + col] =
                0.0625f + (float) ((token * 31 + col * 37) % 127) * 0.05625f;
        }
        // Exercise a different shared block-64 scale for every block. These
        // values intentionally do not have the same FP16 and BF16 rounding.
        for (int64_t block = 0; block < k / 64; ++block) {
            data.activations[(size_t) token * k + block * 64] =
                7.1375f + (float) block * 0.01875f + (float) token * 0.00625f;
        }
    }

    data.quantized_weights.resize(ggml_row_size(weight_type, k) * (size_t) n);
    const size_t written = ggml_quantize_chunk(
        weight_type, data.weights.data(), data.quantized_weights.data(), 0, n, k, nullptr);
    GGML_ASSERT(written == data.quantized_weights.size());
    return data;
}

static bool compute(
        ggml_backend_t backend,
        ggml_type weight_type,
        int64_t k,
        int64_t n,
        int64_t tokens,
        const test_data & data,
        std::vector<float> & output) {
    ggml_init_params params = { 8 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }

    ggml_tensor * weights = ggml_new_tensor_2d(ctx, weight_type, k, n);
    ggml_tensor * activations = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, tokens);
    ggml_tensor * result = ggml_mul_mat(ctx, weights, activations);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buffer == nullptr) {
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(
        weights, data.quantized_weights.data(), 0, data.quantized_weights.size());
    ggml_backend_tensor_set(
        activations, data.activations.data(), 0, data.activations.size() * sizeof(float));

    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status == GGML_STATUS_SUCCESS) {
        output.resize((size_t) n * tokens);
        ggml_backend_tensor_get(result, output.data(), 0, output.size() * sizeof(float));
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return status == GGML_STATUS_SUCCESS;
}

static bool run_case(
        ggml_backend_t cpu,
        ggml_backend_t cuda,
        ggml_type weight_type,
        int64_t tokens) {
    constexpr int64_t k = 512;
    constexpr int64_t n = 37;
    const test_data data = make_test_data(weight_type, k, n, tokens);

    std::vector<float> expected;
    std::vector<float> actual;
    if (!compute(cpu, weight_type, k, n, tokens, data, expected) ||
        !compute(cuda, weight_type, k, n, tokens, data, actual)) {
        std::fprintf(stderr, "%s tokens=%lld: backend compute failed\n",
                     ggml_type_name(weight_type), (long long) tokens);
        return false;
    }

    float max_abs_error = 0.0f;
    float max_rel_error = 0.0f;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float abs_error = std::fabs(actual[i] - expected[i]);
        const float rel_error = abs_error / std::max(1.0f, std::fabs(expected[i]));
        max_abs_error = std::max(max_abs_error, abs_error);
        max_rel_error = std::max(max_rel_error, rel_error);
    }

    // CPU and CUDA may differ by a few FP32 accumulation ulps, but a mismatched
    // 16-bit activation scale is orders of magnitude larger than this bound.
    const bool ok = max_rel_error <= 2.0e-5f;
    std::fprintf(stdout,
                 "%s tokens=%lld CPU/CUDA activation-scale agreement: %s "
                 "(max_abs=%g max_rel=%g)\n",
                 ggml_type_name(weight_type), (long long) tokens,
                 ok ? "PASS" : "FAIL", max_abs_error, max_rel_error);
    return ok;
}

} // namespace

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    if (cpu == nullptr || cuda == nullptr) {
        std::fprintf(stderr, "Q64 activation-scale test requires CPU and CUDA backends\n");
        if (cuda != nullptr) {
            ggml_backend_free(cuda);
        }
        if (cpu != nullptr) {
            ggml_backend_free(cpu);
        }
        return 1;
    }

    bool ok = true;
    for (const ggml_type type : { GGML_TYPE_Q4_0_64, GGML_TYPE_Q8_0_64 }) {
        ok = run_case(cpu, cuda, type, 1) && ok;
        ok = run_case(cpu, cuda, type, 129) && ok;
    }

    ggml_backend_free(cuda);
    ggml_backend_free(cpu);
    return ok ? 0 : 1;
}
