#include "ggml-backend.h"
#include "ggml.h"
#include "reex/ggml-reex-softmax-f32.h"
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

} // namespace

int main(int argc, char ** argv) {
    ggml_context * context = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    try {
        require(argc == 6, "usage: reex-softmax-f32-test cpu|gpu INPUT_F32 ROWS COLS NEW_OUTPUT_DIR");
        const std::string device_name = argv[1];
        require(device_name == "cpu" || device_name == "gpu", "unknown backend");
        const int64_t rows = std::stoll(argv[3]);
        const int64_t columns = std::stoll(argv[4]);
        require(rows > 0 && rows <= INT_MAX && columns > 0 && columns <= 2048, "unsupported matrix shape");
        require(rows <= 100000000 / columns, "test input exceeds 100 million elements");
        const size_t elements = static_cast<size_t>(rows * columns);
        std::vector<float> values(elements);
        std::ifstream input_file(argv[2], std::ios::binary | std::ios::ate);
        require(input_file && input_file.tellg() == static_cast<std::streamoff>(elements * sizeof(float)),
            "input byte count mismatch");
        input_file.seekg(0);
        input_file.read(reinterpret_cast<char *>(values.data()), elements * sizeof(float));
        require(std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }),
            "input must be finite");
        const std::filesystem::path output = std::filesystem::absolute(argv[5]);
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
        ggml_tensor * input = ggml_new_tensor_2d(context, GGML_TYPE_F32, columns, rows);
        ggml_tensor * precise = ggml_reex_soft_max_f32(context, input);
        ggml_tensor * plain = ggml_soft_max_ext(context, input, nullptr, 1.0f, 0.0f);
        require(ggml_reex_is_softmax_f32(precise), "valid precise softmax rejected");
        size_t rejected = 0;
        auto rejects = [&](const ggml_tensor * tensor) {
            require(!ggml_reex_is_softmax_f32(tensor), "unsupported precision node accepted");
            ++rejected;
        };
        rejects(nullptr);
        rejects(plain);
        ggml_tensor changed = *precise;
        changed.op = GGML_OP_NORM;
        rejects(&changed);
        changed = *precise;
        changed.src[1] = input;
        rejects(&changed);
        changed = *precise;
        changed.src[2] = input;
        rejects(&changed);
        changed = *precise;
        float parameter = 0.5f;
        std::memcpy(changed.op_params, &parameter, sizeof(float));
        rejects(&changed);
        changed = *precise;
        parameter = 0.125f;
        std::memcpy(changed.op_params + 1, &parameter, sizeof(float));
        rejects(&changed);
        changed = *precise;
        changed.type = GGML_TYPE_F16;
        rejects(&changed);
        ggml_tensor changed_input = *input;
        changed_input.type = GGML_TYPE_BF16;
        changed = *precise;
        changed.src[0] = &changed_input;
        rejects(&changed);
        ggml_tensor * layout_input = ggml_new_tensor_2d(context, GGML_TYPE_F32, 2, 2);
        ggml_tensor * layout_output = ggml_reex_soft_max_f32(context, layout_input);
        changed_input = *layout_input;
        changed_input.nb[0] *= 2;
        changed = *layout_output;
        changed.src[0] = &changed_input;
        rejects(&changed);
        changed = *precise;
        changed.ne[1] += 1;
        rejects(&changed);
        ggml_tensor * oversized = ggml_soft_max(context, ggml_new_tensor_2d(context, GGML_TYPE_F32, 2049, 1));
        oversized->op_params[3] = 0x534D4632;
        rejects(oversized);

        const std::vector<std::pair<std::string, ggml_tensor *>> tensors = {
            {"precise-f32", precise}, {"ordinary-f32", plain},
            {"precise-bf16", ggml_cast(context, ggml_cast(context, precise, GGML_TYPE_BF16), GGML_TYPE_F32)},
            {"ordinary-bf16", ggml_cast(context, ggml_cast(context, plain, GGML_TYPE_BF16), GGML_TYPE_F32)},
        };
        ggml_cgraph * graph = ggml_new_graph(context);
        for (const auto & item : tensors) {
            ggml_set_output(item.second);
            ggml_build_forward_expand(graph, item.second);
        }
        buffer = ggml_backend_alloc_ctx_tensors(context, backend);
        require(buffer != nullptr, "backend allocation failed");
        ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "graph compute failed");
        require(std::filesystem::create_directory(output), "output directory creation failed");
        for (const auto & item : tensors) {
            std::vector<float> result(elements);
            ggml_backend_tensor_get(item.second, result.data(), 0, result.size() * sizeof(float));
            require(std::all_of(result.begin(), result.end(), [](float value) { return std::isfinite(value); }),
                "nonfinite softmax output");
            std::ofstream stream(output / (item.first + ".f32"), std::ios::binary);
            stream.exceptions(std::ios::badbit | std::ios::failbit);
            stream.write(reinterpret_cast<const char *>(result.data()), result.size() * sizeof(float));
        }
        nlohmann::ordered_json report = {{"schema", "reex-softmax-f32-test-v1"}, {"backend", device_name},
            {"rows", rows}, {"columns", columns}, {"input", std::filesystem::absolute(argv[2]).string()},
            {"accepted_tag_cases", 1}, {"rejected_or_unselected_tag_cases", rejected},
            {"finite", true}, {"numeric_comparison", "external frozen reference required"}};
        std::ofstream summary(output / "manifest.json");
        summary << report.dump(2) << '\n';
        std::cout << report.dump() << '\n';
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
