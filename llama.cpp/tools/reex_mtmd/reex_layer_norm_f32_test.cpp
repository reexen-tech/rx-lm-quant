#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "reex/ggml-reex-layer-norm-f32.h"
#include "../../vendor/nlohmann/json.hpp"

#ifdef REEX_AUDIO_ADAPTERS

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::vector<float> read_values(const char * path, size_t count) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    require(stream && stream.tellg() == static_cast<std::streamoff>(count * sizeof(float)), "input byte count mismatch");
    stream.seekg(0);
    std::vector<float> values(count);
    stream.read(reinterpret_cast<char *>(values.data()), count * sizeof(float));
    require(std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }), "nonfinite input");
    return values;
}

} // namespace

int main(int argc, char ** argv) {
    ggml_context * context = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t allocator = nullptr;
    try {
        require(argc == 9, "usage: reex-layer-norm-f32-test cpu|gpu INPUT_F32 GAMMA_F32 BETA_F32 ROWS COLS EPS NEW_OUTPUT_DIR");
        const std::string device_name = argv[1];
        require(device_name == "cpu" || device_name == "gpu", "unknown backend");
        const int64_t rows = std::stoll(argv[5]);
        const int64_t columns = std::stoll(argv[6]);
        const float epsilon = std::stof(argv[7]);
        require(rows > 0 && rows <= INT_MAX && columns > 0 && columns <= 65536 && columns % 4 == 0,
            "unsupported shape");
        require(rows <= 100000000 / columns, "test matrix exceeds 100 million elements");
        require(std::isfinite(epsilon) && epsilon > 0.0f, "invalid epsilon");
        const auto values = read_values(argv[2], static_cast<size_t>(rows * columns));
        const auto gamma_values = read_values(argv[3], static_cast<size_t>(columns));
        const auto beta_values = read_values(argv[4], static_cast<size_t>(columns));
        const std::filesystem::path output = std::filesystem::absolute(argv[8]);
        require(!std::filesystem::exists(output), "output directory must be new");
        ggml_backend_load_all();
        ggml_backend_dev_t device = ggml_backend_dev_by_type(device_name == "gpu" ?
            GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU);
        require(device != nullptr, "requested backend unavailable");
        backend = ggml_backend_dev_init(device, nullptr);
        require(backend != nullptr, "backend initialization failed");
        const ggml_init_params params { 2 * 1024 * 1024, nullptr, true };
        context = ggml_init(params);
        require(context != nullptr, "context initialization failed");
        ggml_tensor * raw_input = ggml_new_tensor_2d(context, GGML_TYPE_F32, columns, rows);
        ggml_tensor * raw_gamma = ggml_new_tensor_1d(context, GGML_TYPE_F32, columns);
        ggml_tensor * raw_beta = ggml_new_tensor_1d(context, GGML_TYPE_F32, columns);
        ggml_set_input(raw_input);
        ggml_set_input(raw_gamma);
        ggml_set_input(raw_beta);
        ggml_tensor * input = ggml_cont(context, raw_input);
        ggml_tensor * gamma = ggml_cont(context, raw_gamma);
        ggml_tensor * beta = ggml_cont(context, raw_beta);
        ggml_tensor * ordinary = ggml_add(context, ggml_mul(context, ggml_norm(context, input, epsilon), gamma), beta);
        ggml_tensor * selected = ggml_reex_layer_norm_f32(context, input, gamma, beta, epsilon);
        require(ggml_reex_is_layer_norm_f32(selected), "valid affine norm rejected");
        require(selected->src[2] == input && selected->src[3] == gamma, "recompute dependencies missing");
        size_t rejected = 0;
        auto rejects = [&](const ggml_tensor * tensor) {
            require(!ggml_reex_is_layer_norm_f32(tensor), "unsupported affine norm accepted");
            ++rejected;
        };
        rejects(nullptr);
        rejects(ordinary);
        ggml_tensor changed = *selected;
        changed.op = GGML_OP_MUL;
        rejects(&changed);
        changed = *selected;
        changed.src[2] = nullptr;
        rejects(&changed);
        changed = *selected;
        changed.src[2] = gamma;
        rejects(&changed);
        changed = *selected;
        changed.src[3] = nullptr;
        rejects(&changed);
        changed = *selected;
        changed.src[3] = beta;
        rejects(&changed);
        changed = *selected;
        changed.type = GGML_TYPE_F16;
        rejects(&changed);
        changed = *selected;
        changed.ne[1] += 1;
        rejects(&changed);
        ggml_tensor changed_beta = *beta;
        changed_beta.ne[0] -= 1;
        changed = *selected;
        changed.src[1] = &changed_beta;
        rejects(&changed);

        const ggml_tensor * selected_multiply = selected->src[0];
        const ggml_tensor * selected_norm = selected_multiply->src[0];
        ggml_tensor changed_input = *input;
        changed_input.type = GGML_TYPE_BF16;
        ggml_tensor changed_norm = *selected_norm;
        changed_norm.src[0] = &changed_input;
        ggml_tensor changed_multiply = *selected_multiply;
        changed_multiply.src[0] = &changed_norm;
        changed = *selected;
        changed.src[0] = &changed_multiply;
        changed.src[2] = &changed_input;
        rejects(&changed);
        changed_norm = *selected_norm;
        float invalid_epsilon = 0.0f;
        std::memcpy(changed_norm.op_params, &invalid_epsilon, sizeof(float));
        changed_multiply = *selected_multiply;
        changed_multiply.src[0] = &changed_norm;
        changed = *selected;
        changed.src[0] = &changed_multiply;
        rejects(&changed);
        changed_norm = *selected_norm;
        changed_norm.op = GGML_OP_RMS_NORM;
        changed_multiply = *selected_multiply;
        changed_multiply.src[0] = &changed_norm;
        changed = *selected;
        changed.src[0] = &changed_multiply;
        rejects(&changed);
        ggml_tensor changed_gamma = *gamma;
        changed_gamma.type = GGML_TYPE_BF16;
        changed_multiply = *selected_multiply;
        changed_multiply.src[1] = &changed_gamma;
        changed = *selected;
        changed.src[0] = &changed_multiply;
        changed.src[3] = &changed_gamma;
        rejects(&changed);
        changed_input = *input;
        changed_input.nb[0] *= 2;
        changed_norm = *selected_norm;
        changed_norm.src[0] = &changed_input;
        changed_multiply = *selected_multiply;
        changed_multiply.src[0] = &changed_norm;
        changed = *selected;
        changed.src[0] = &changed_multiply;
        changed.src[2] = &changed_input;
        rejects(&changed);
        ggml_tensor * tail_input = ggml_new_tensor_2d(context, GGML_TYPE_F32, 6, 1);
        ggml_tensor * tail_gamma = ggml_new_tensor_1d(context, GGML_TYPE_F32, 6);
        ggml_tensor * tail_beta = ggml_new_tensor_1d(context, GGML_TYPE_F32, 6);
        ggml_tensor * tail = ggml_add(context,
            ggml_mul(context, ggml_norm(context, tail_input, epsilon), tail_gamma), tail_beta);
        tail->op_params[3] = 0x4C4E4632;
        tail->src[2] = tail_input;
        tail->src[3] = tail_gamma;
        rejects(tail);

        // Run ordinary first, so it cannot accidentally keep the selected recompute inputs alive.
        const std::vector<std::pair<std::string, ggml_tensor *>> tensors = {
            {"ordinary-f32", ordinary},
            {"ordinary-bf16", ggml_cast(context, ggml_cast(context, ordinary, GGML_TYPE_BF16), GGML_TYPE_F32)},
            {"selected-f32", selected},
            {"selected-bf16", ggml_cast(context, ggml_cast(context, selected, GGML_TYPE_BF16), GGML_TYPE_F32)},
        };
        ggml_cgraph * graph = ggml_new_graph(context);
        for (const auto & item : tensors) {
            ggml_set_output(item.second);
            ggml_build_forward_expand(graph, item.second);
        }
        allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        require(allocator != nullptr && ggml_gallocr_alloc_graph(allocator, graph), "graph allocator failed");
        require(input->data != selected_norm->data && input->data != selected_multiply->data,
            "original input reused before recompute");
        require(gamma->data != selected_multiply->data, "gamma reused before recompute");
        ggml_backend_tensor_set(raw_input, values.data(), 0, values.size() * sizeof(float));
        ggml_backend_tensor_set(raw_gamma, gamma_values.data(), 0, gamma_values.size() * sizeof(float));
        ggml_backend_tensor_set(raw_beta, beta_values.data(), 0, beta_values.size() * sizeof(float));
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "graph compute failed");
        require(std::filesystem::create_directory(output), "output directory creation failed");
        for (const auto & item : tensors) {
            std::vector<float> result(values.size());
            ggml_backend_tensor_get(item.second, result.data(), 0, result.size() * sizeof(float));
            require(std::all_of(result.begin(), result.end(), [](float value) { return std::isfinite(value); }), "nonfinite output");
            std::ofstream stream(output / (item.first + ".f32"), std::ios::binary);
            stream.exceptions(std::ios::badbit | std::ios::failbit);
            stream.write(reinterpret_cast<const char *>(result.data()), result.size() * sizeof(float));
        }
        nlohmann::ordered_json report = {{"schema", "reex-layer-norm-f32-test-v1"}, {"backend", device_name},
            {"rows", rows}, {"columns", columns}, {"epsilon", epsilon}, {"accepted_tag_cases", 1},
            {"rejected_or_unselected_tag_cases", rejected}, {"uses_graph_allocator", true},
            {"explicit_recompute_dependency_identity", true}, {"original_input_gamma_live_until_add", true},
            {"finite", true}, {"numeric_comparison", "external frozen reference required"}};
        std::ofstream summary(output / "manifest.json");
        summary << report.dump(2) << '\n';
        std::cout << report.dump() << '\n';
        ggml_gallocr_free(allocator);
        ggml_backend_free(backend);
        ggml_free(context);
        return 0;
    } catch (const std::exception & error) {
        if (allocator != nullptr) {
            ggml_gallocr_free(allocator);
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
