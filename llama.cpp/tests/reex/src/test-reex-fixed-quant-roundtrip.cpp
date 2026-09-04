#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#ifdef GGML_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int32_t round_to_nearest_even(float x) {
    const float ax = std::fabs(x);
    int32_t rounded = (int32_t) std::floor(ax);
    const float fraction = ax - (float) rounded;
    if (fraction > 0.5f || (fraction == 0.5f && (rounded & 1) != 0)) {
        ++rounded;
    }
    return std::signbit(x) ? -rounded : rounded;
}

static std::vector<float> reference(const std::vector<float> & input, int64_t ne0, int bits) {
    const int32_t qmax = bits == 8 ? 127 : 32767;
    std::vector<float> output(input.size());
    const int64_t rows = (int64_t) input.size() / ne0;
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t block = 0; block < ne0; block += 64) {
            const int64_t size = std::min<int64_t>(64, ne0 - block);
            float amax = 0.0f;
            for (int64_t i = 0; i < size; ++i) {
                amax = std::max(amax, std::fabs(input[row * ne0 + block + i]));
            }
            const float scale = amax == 0.0f ? 0.0f :
                ggml_bf16_to_fp32(ggml_fp32_to_bf16(amax / (float) qmax));
            for (int64_t i = 0; i < size; ++i) {
                int32_t q = scale == 0.0f ? 0 :
                    round_to_nearest_even(input[row * ne0 + block + i] / scale);
                q = std::max(-qmax, std::min(qmax, q));
                output[row * ne0 + block + i] = (float) q * scale;
            }
        }
    }
    return output;
}

static bool run_backend(
        ggml_backend_t backend,
        const char *   name,
        int            bits,
        ggml_type      input_type = GGML_TYPE_F32) {
    constexpr int64_t ne0 = 70; // exercises a partial final block
    constexpr int64_t rows = 3;
    const int32_t qmax = bits == 8 ? 127 : 32767;
    std::vector<float> input(ne0 * rows);
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t i = 0; i < ne0; ++i) {
            input[row * ne0 + i] = (float) (((i * 17 + row * 11) % 97) - 48) * 0.125f;
        }
        input[row * ne0 + 63] = (float) qmax;
        input[row * ne0 + 64] = (float) qmax * 0.5f;
    }
    // Exact scale=1 in the first block verifies ties-to-even.
    input[0] = 0.5f;
    input[1] = 1.5f;
    input[2] = 2.5f;
    input[3] = -1.5f;
    input[4] = (float) qmax - 1.0f;
    input[63] = (float) qmax;

    ggml_init_params params = { 2 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * src = ggml_new_tensor_2d(ctx, input_type, ne0, rows);
    ggml_tensor * dst = ggml_reex_fixed_quant_roundtrip(ctx, src, bits);
    if (dst->type != GGML_TYPE_F32 || dst->op != GGML_OP_REEX_FIXED_QUANT_ROUNDTRIP ||
        dst->ne[0] != ne0 || dst->ne[1] != rows) {
        std::fprintf(stderr, "%s INT%d builder contract failed\n", name, bits);
        ggml_free(ctx);
        return false;
    }

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buffer == nullptr) {
        std::fprintf(stderr, "%s INT%d allocation failed\n", name, bits);
        ggml_free(ctx);
        return false;
    }
    std::vector<float> reference_input = input;
    std::vector<ggml_bf16_t> input_bf16;
    if (input_type == GGML_TYPE_BF16) {
        input_bf16.resize(input.size());
        for (size_t i = 0; i < input.size(); ++i) {
            input_bf16[i] = ggml_fp32_to_bf16(input[i]);
            reference_input[i] = ggml_bf16_to_fp32(input_bf16[i]);
        }
        ggml_backend_tensor_set(src, input_bf16.data(), 0, input_bf16.size() * sizeof(ggml_bf16_t));
    } else {
        ggml_backend_tensor_set(src, input.data(), 0, input.size() * sizeof(float));
    }

    std::vector<float> actual(input.size());
    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(dst, actual.data(), 0, actual.size() * sizeof(float));
    }
    const std::vector<float> expected = reference(reference_input, ne0, bits);
    const bool ok = status == GGML_STATUS_SUCCESS &&
        std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0;
    std::fprintf(stdout, "%s %s->INT%d block-64 partial roundtrip: %s\n",
                 name, ggml_type_name(input_type), bits, ok ? "PASS" : "FAIL");

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main() {
    bool ok = true;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ok = run_backend(cpu, "CPU", 8) && ok;
    ok = run_backend(cpu, "CPU", 16) && ok;
    ok = run_backend(cpu, "CPU", 8, GGML_TYPE_BF16) && ok;
    ggml_backend_free(cpu);

#ifdef GGML_CUDA
    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    if (cuda != nullptr) {
        ok = run_backend(cuda, "CUDA", 8) && ok;
        ok = run_backend(cuda, "CUDA", 16) && ok;
        ok = run_backend(cuda, "CUDA", 8, GGML_TYPE_BF16) && ok;
        ggml_backend_free(cuda);
    }
#endif
    return ok ? 0 : 1;
}
