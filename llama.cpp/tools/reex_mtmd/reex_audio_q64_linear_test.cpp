#include "reex_audio_q64_linear.h"
#include "ggml-backend.h"

#if defined(GGML_CUDA) && defined(GGML_USE_REEX_Q64)
#include "../../ggml/src/ggml-cuda/reex/reex_q64_strict_trace.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Function>
void rejects(Function function, const char * expected) {
    try {
        function();
    } catch (const std::runtime_error & error) {
        require(std::string(error.what()).find(expected) != std::string::npos, "unexpected rejection reason");
        return;
    }
    throw std::runtime_error("invalid audio Q64 Linear was accepted");
}

int host_checks() {
    ggml_context * context = ggml_init({ 2 * 1024 * 1024, nullptr, true });
    require(context != nullptr, "context initialization failed");
    auto input = ggml_new_tensor_2d(context, GGML_TYPE_F32, 128, 17);
    auto bf16_weight = ggml_new_tensor_2d(context, GGML_TYPE_BF16, 128, 32);
    auto ordinary = reex_audio_q64_mul_mat(context, bf16_weight, input);
    require(ordinary->src[0] == bf16_weight && ordinary->src[1] == input && ordinary->type == GGML_TYPE_F32,
        "BF16 Linear did not preserve its existing operands and F32 output");
    int accepted = 1;
    int rejected = 0;
    for (auto type : { GGML_TYPE_Q8_0_64, GGML_TYPE_Q4_0_64 }) {
#ifdef GGML_USE_REEX_Q64
        auto weight = ggml_new_tensor_2d(context, type, 128, 32);
        ggml_set_name(weight, "audio.test.weight");
        rejects([&] { reex_audio_q64_mul_mat(context, weight, input); }, "missing its validated plan strict flag");
        ++rejected;
        weight->flags |= GGML_TENSOR_FLAG_REEX_VISION_Q64;
        auto result = reex_audio_q64_mul_mat(context, weight, input);
        require(result->src[0] == weight && result->src[1] == input && result->type == GGML_TYPE_F32,
            "Q64 Linear replaced the validated weight or F32 activation");
        ++accepted;
        auto bf16_input = ggml_new_tensor_2d(context, GGML_TYPE_BF16, 128, 17);
        rejects([&] { reex_audio_q64_mul_mat(context, weight, bf16_input); }, "F32 activation container");
        ++rejected;
        ggml_tensor changed_input = *input;
        changed_input.ne[0] = 64;
        rejects([&] { reex_audio_q64_mul_mat(context, weight, &changed_input); }, "block-64 matrix shape");
        ++rejected;
        ggml_tensor changed_weight = *weight;
        changed_weight.ne[0] = 96;
        changed_input.ne[0] = 96;
        rejects([&] { reex_audio_q64_mul_mat(context, &changed_weight, &changed_input); }, "block-64 matrix shape");
        ++rejected;
        changed_weight = *weight;
        changed_weight.ne[2] = 2;
        rejects([&] { reex_audio_q64_mul_mat(context, &changed_weight, input); }, "block-64 matrix shape");
        ++rejected;
#else
        // A disabled build must reject before asking ggml for the unavailable type's storage layout.
        ggml_tensor weight = {};
        weight.type = type;
        weight.flags = GGML_TENSOR_FLAG_REEX_VISION_Q64;
        ggml_set_name(&weight, "audio.test.weight");
        rejects([&] { reex_audio_q64_mul_mat(context, &weight, input); }, "requires GGML_USE_REEX_Q64");
        ++rejected;
#endif
    }
    ggml_free(context);
    std::cout << "{\"mode\":\"host\",\"accepted\":" << accepted << ",\"rejected\":" << rejected
#ifdef GGML_USE_REEX_Q64
              << ",\"q64_build\":true"
#else
              << ",\"q64_build\":false"
#endif
              << "}\n";
    return 0;
}

#if defined(GGML_CUDA) && defined(GGML_USE_REEX_Q64)
struct gpu_fixture {
    ggml_context * context = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ~gpu_fixture() {
        if (buffer != nullptr) { ggml_backend_buffer_free(buffer); }
        if (context != nullptr) { ggml_free(context); }
    }
};

void require_stats(int hits, int unique) {
    require(ggml_reex_cuda_get_q64_w8a8_hits() == hits, "unexpected strict hit count");
    require(ggml_reex_cuda_get_q64_w8a8_unique_hits() == unique, "unexpected strict unique count");
    require(ggml_reex_cuda_get_q64_w8a8_fallbacks() == 0, "unexpected strict fallback");
}

int gpu_checks() {
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    setenv("LLAMA_REEX_Q64_TRACE", "1", 1);
    setenv("LLAMA_REEX_A16W4G64", "0", 1);
    ggml_backend_load_all();
    auto device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    require(device != nullptr, "GPU unavailable");
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    require(backend != nullptr, "GPU backend initialization failed");
    int cases = 0;
    try {
        for (auto type : { GGML_TYPE_Q8_0_64, GGML_TYPE_Q4_0_64 }) {
            for (int64_t columns : { 1, 17 }) {
                gpu_fixture fixture;
                fixture.context = ggml_init({ 4 * 1024 * 1024, nullptr, true });
                require(fixture.context != nullptr, "context initialization failed");
                constexpr int64_t k = 128;
                constexpr int64_t rows = 32;
                auto input = ggml_new_tensor_2d(fixture.context, GGML_TYPE_F32, k, columns);
                auto ordinary_weight = ggml_new_tensor_2d(fixture.context, type, k, rows);
                auto strict_weight = ggml_new_tensor_2d(fixture.context, type, k, rows);
                const std::string suffix = std::string(ggml_type_name(type)) + "." + std::to_string(columns);
                ggml_set_name(ordinary_weight, ("ordinary." + suffix).c_str());
                ggml_set_name(strict_weight, ("audio.strict." + suffix).c_str());
                strict_weight->flags |= GGML_TENSOR_FLAG_REEX_VISION_Q64;
                auto ordinary = ggml_mul_mat(fixture.context, ordinary_weight, input);
                auto strict = reex_audio_q64_mul_mat(fixture.context, strict_weight, input);
                ggml_set_output(ordinary);
                ggml_set_output(strict);
                auto ordinary_graph = ggml_new_graph(fixture.context);
                auto strict_graph = ggml_new_graph(fixture.context);
                ggml_build_forward_expand(ordinary_graph, ordinary);
                ggml_build_forward_expand(strict_graph, strict);
                fixture.buffer = ggml_backend_alloc_ctx_tensors(fixture.context, backend);
                require(fixture.buffer != nullptr, "GPU tensor allocation failed");
                std::vector<float> weights(k * rows);
                std::vector<float> activation(k * columns);
                for (size_t i = 0; i < weights.size(); ++i) { weights[i] = std::sin(float(i) * 0.19f); }
                for (size_t i = 0; i < activation.size(); ++i) { activation[i] = std::cos(float(i) * 0.13f) * 3.0f; }
                std::vector<unsigned char> packed(ggml_nbytes(ordinary_weight));
                ggml_quantize_init(type);
                require(ggml_quantize_chunk(type, weights.data(), packed.data(), 0, rows, k, nullptr) == packed.size(),
                    "packed Q64 weight byte count mismatch");
                ggml_backend_tensor_set(ordinary_weight, packed.data(), 0, packed.size());
                ggml_backend_tensor_set(strict_weight, packed.data(), 0, packed.size());
                ggml_backend_tensor_set(input, activation.data(), 0, activation.size() * sizeof(float));

                ggml_reex_cuda_reset_q64_w8a8_stats();
                require_stats(0, 0);
                require(ggml_backend_graph_compute(backend, ordinary_graph) == GGML_STATUS_SUCCESS, "ordinary Q64 execution failed");
                ggml_backend_synchronize(backend);
                require_stats(0, 0);
                std::vector<float> ordinary_values(rows * columns);
                ggml_backend_tensor_get(ordinary, ordinary_values.data(), 0, ordinary_values.size() * sizeof(float));

                for (int repeat = 1; repeat <= 2; ++repeat) {
                    require(ggml_backend_graph_compute(backend, strict_graph) == GGML_STATUS_SUCCESS, "strict Q64 execution failed");
                    ggml_backend_synchronize(backend);
                    require_stats(repeat, 1);
                }
                std::vector<float> strict_values(rows * columns);
                ggml_backend_tensor_get(strict, strict_values.data(), 0, strict_values.size() * sizeof(float));
                require(std::all_of(strict_values.begin(), strict_values.end(), [](float value) { return std::isfinite(value); }),
                    "nonfinite strict Q64 output");
                require(std::memcmp(strict_values.data(), ordinary_values.data(), strict_values.size() * sizeof(float)) == 0,
                    "strict flag changed ordinary Q64 numerical behavior");
                ggml_reex_cuda_reset_q64_w8a8_stats();
                require_stats(0, 0);
                require(ggml_backend_graph_compute(backend, strict_graph) == GGML_STATUS_SUCCESS, "strict Q64 execution after reset failed");
                ggml_backend_synchronize(backend);
                require_stats(1, 1);
                ++cases;
            }
        }
    } catch (...) {
        ggml_backend_free(backend);
        throw;
    }
    ggml_backend_free(backend);
    std::cout << "{\"mode\":\"gpu\",\"cases\":" << cases
              << ",\"ordinary_strict_hits\":0,\"strict_repeated_hits\":2,\"strict_unique_hits\":1,"
                 "\"strict_fallbacks\":0,\"flag_numerical_identity\":true,\"cuda_graphs_disabled\":true}\n";
    return 0;
}
#endif

} // namespace

int main(int argc, char ** argv) {
    try {
        require(argc <= 2, "usage: reex-audio-q64-linear-test [host|gpu]");
        const std::string mode = argc == 2 ? argv[1] : "host";
        if (mode == "host") { return host_checks(); }
#if defined(GGML_CUDA) && defined(GGML_USE_REEX_Q64)
        if (mode == "gpu") { return gpu_checks(); }
#endif
        throw std::runtime_error("requested mode requires a CUDA and Q64 build");
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
