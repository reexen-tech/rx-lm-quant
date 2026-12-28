#include "ggml-backend.h"
#include "ggml.h"
#include "reex/ggml-reex-precise-trig.h"

#ifdef REEX_AUDIO_ADAPTERS

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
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

} // namespace

int main(int argc, char ** argv) {
    ggml_context * context = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    try {
        require(argc == 3, "usage: reex-precise-trig-test cpu|gpu NEW_OUTPUT_DIR");
        const std::string device_name = argv[1];
        require(device_name == "cpu" || device_name == "gpu", "unknown backend");
        const std::filesystem::path output = std::filesystem::absolute(argv[2]);
        require(!std::filesystem::exists(output), "output directory must be new");
        ggml_backend_load_all();
        ggml_backend_dev_t device = ggml_backend_dev_by_type(device_name == "gpu" ?
            GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU);
        require(device != nullptr, "requested backend unavailable");
        backend = ggml_backend_dev_init(device, nullptr);
        require(backend != nullptr, "backend initialization failed");

        const ggml_init_params params { 2 * 1024 * 1024, nullptr, true };
        context = ggml_init(params);
        require(context != nullptr, "context allocation failed");
        const int64_t count = 1500;
        ggml_tensor * input = ggml_new_tensor_1d(context, GGML_TYPE_F32, count);
        ggml_set_input(input);
        ggml_tensor * precise_sin = ggml_reex_sin_precise(context, input);
        ggml_tensor * precise_cos = ggml_reex_cos_precise(context, input);
        ggml_tensor * plain_sin = ggml_sin(context, input);
        ggml_tensor * plain_cos = ggml_cos(context, input);
        require(ggml_reex_is_precise_trig(precise_sin), "precise sine tag missing");
        require(ggml_reex_is_precise_trig(precise_cos), "precise cosine tag missing");
        require(!ggml_reex_is_precise_trig(plain_sin), "plain sine unexpectedly tagged");
        require(!ggml_reex_is_precise_trig(plain_cos), "plain cosine unexpectedly tagged");
        require(!ggml_reex_is_precise_trig(nullptr), "null accepted as precise trig");
        ggml_tensor wrong_operation = *ggml_relu(context, input);
        wrong_operation.op_params[1] = 0x50545247;
        require(!ggml_reex_is_precise_trig(&wrong_operation), "tagged relu accepted");
        ggml_tensor wrong_dtype = *precise_sin;
        wrong_dtype.type = GGML_TYPE_F16;
        require(!ggml_reex_is_precise_trig(&wrong_dtype), "F16 output accepted");
        ggml_tensor wrong_input = *input;
        wrong_input.type = GGML_TYPE_BF16;
        ggml_tensor wrong_source = *precise_sin;
        wrong_source.src[0] = &wrong_input;
        require(!ggml_reex_is_precise_trig(&wrong_source), "BF16 input accepted");

        std::vector<std::pair<std::string, ggml_tensor *>> tensors = {
            {"sin-precise", precise_sin}, {"cos-precise", precise_cos},
            {"sin-plain", plain_sin}, {"cos-plain", plain_cos},
        };
        const size_t direct_count = tensors.size();
        for (size_t index = 0; index < direct_count; ++index) {
            tensors.emplace_back(tensors[index].first + "-bf16",
                ggml_cast(context, ggml_cast(context, tensors[index].second, GGML_TYPE_BF16), GGML_TYPE_F32));
        }
        ggml_tensor * snake_input = ggml_new_tensor_1d(context, GGML_TYPE_F32, count);
        ggml_tensor * snake_scale = ggml_new_tensor_1d(context, GGML_TYPE_F32, 1);
        ggml_tensor * snake_inverse = ggml_new_tensor_1d(context, GGML_TYPE_F32, 1);
        auto snake = [&](bool precise) {
            ggml_tensor * angle = ggml_mul(context, snake_input, snake_scale);
            ggml_tensor * sine = precise ? ggml_reex_sin_precise(context, angle) : ggml_sin(context, angle);
            ggml_tensor * squared = ggml_sqr(context, sine);
            ggml_tensor * correction = ggml_mul(context, squared, snake_inverse);
            return ggml_add(context, snake_input, correction);
        };
        // Only final Snake outputs are marked, leaving the five-op pattern eligible for fusion.
        tensors.emplace_back("snake-precise", snake(true));
        tensors.emplace_back("snake-plain", snake(false));
        ggml_cgraph * graph = ggml_new_graph(context);
        for (const auto & item : tensors) {
            ggml_set_output(item.second);
            ggml_build_forward_expand(graph, item.second);
        }
        buffer = ggml_backend_alloc_ctx_tensors(context, backend);
        require(buffer != nullptr, "backend tensor allocation failed");
        std::vector<float> values(count);
        for (int64_t index = 0; index < count; ++index) {
            values[index] = static_cast<float>(index);
        }
        ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
        std::vector<float> snake_values(count);
        for (int64_t index = 0; index < count; ++index) {
            snake_values[index] = static_cast<float>(index) / 1000.0f;
        }
        const float scale = 1000.0f;
        const float inverse = 1.0f;
        ggml_backend_tensor_set(snake_input, snake_values.data(), 0, snake_values.size() * sizeof(float));
        ggml_backend_tensor_set(snake_scale, &scale, 0, sizeof(scale));
        ggml_backend_tensor_set(snake_inverse, &inverse, 0, sizeof(inverse));
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "graph compute failed");
        require(std::filesystem::create_directory(output), "output directory creation failed");
        for (const auto & item : tensors) {
            std::vector<float> result(count);
            ggml_backend_tensor_get(item.second, result.data(), 0, result.size() * sizeof(float));
            require(std::all_of(result.begin(), result.end(), [](float value) { return std::isfinite(value); }),
                "nonfinite trig output");
            if (item.first == "snake-precise" || item.first == "snake-plain") {
                float maximum_error = 0.0f;
                size_t above_tolerance = 0;
                for (int64_t index = 0; index < count; ++index) {
                    const volatile float angle = snake_values[index] * scale;
                    const volatile float sine = static_cast<float>(std::sin(static_cast<double>(angle)));
                    const volatile float squared = sine * sine;
                    const volatile float correction = squared * inverse;
                    const float expected = snake_values[index] + correction;
                    const float error = std::abs(result[index] - expected);
                    maximum_error = std::max(maximum_error, error);
                    above_tolerance += error > 1e-6f;
                }
                std::cout << item.first << " max_abs=" << maximum_error
                          << " positions_above_1e-6=" << above_tolerance << '\n';
                if (item.first == "snake-precise") {
                    require(maximum_error <= 1e-6f, "precise sine contract bypassed by Snake fusion");
                }
            }
            std::ofstream stream(output / (item.first + ".f32"), std::ios::binary);
            stream.exceptions(std::ios::badbit | std::ios::failbit);
            stream.write(reinterpret_cast<const char *>(result.data()), result.size() * sizeof(float));
        }
        std::cout << "PASS tag whitelist, ordinary-node isolation, 1500 finite positions on " << device_name << '\n';
        ggml_backend_buffer_free(buffer);
        ggml_backend_free(backend);
        ggml_free(context);
        return 0;
    } catch (const std::exception & error) {
        if (buffer != nullptr) {
            ggml_backend_buffer_free(buffer);
        }
        if (backend != nullptr) {
            ggml_backend_free(backend);
        }
        if (context != nullptr) {
            ggml_free(context);
        }
        std::cerr << error.what() << '\n';
        return 1;
    }
}

#endif
