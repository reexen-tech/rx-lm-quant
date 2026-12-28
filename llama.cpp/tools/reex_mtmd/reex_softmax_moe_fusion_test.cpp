#include "ggml-backend.h"
#include "ggml.h"
#include "reex/ggml-reex-softmax-f32.h"
#include "../../ggml/src/ggml-impl.h"
#include "../../vendor/nlohmann/json.hpp"

#include <cmath>
#include <cstring>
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

template <typename T>
void write_binary(const std::filesystem::path & path, const std::vector<T> & values) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(T));
    require(bool(file), "cannot write test tensor");
}

} // namespace

int main(int argc, char ** argv) {
    ggml_context * context = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    try {
        require(argc == 5, "usage: reex-softmax-moe-fusion-test delayed|direct tagged|untagged "
                           "fuse|softmax-output|terminal-output NEW_OUTPUT_DIR");
        const std::string architecture = argv[1];
        const std::string selection = argv[2];
        const std::string preservation = argv[3];
        require(architecture == "delayed" || architecture == "direct", "unknown graph architecture");
        require(selection == "tagged" || selection == "untagged", "unknown precision selection");
        require(preservation == "fuse" || preservation == "softmax-output" || preservation == "terminal-output",
            "unknown output preservation mode");
        const std::filesystem::path output_dir = std::filesystem::absolute(argv[4]);
        require(!std::filesystem::exists(output_dir), "output directory must be new");
        ggml_backend_load_all();
        auto device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        require(device != nullptr, "GPU unavailable");
        backend = ggml_backend_dev_init(device, nullptr);
        require(backend != nullptr, "backend initialization failed");
        context = ggml_init({ 8 * 1024 * 1024, nullptr, true });
        require(context != nullptr, "context initialization failed");
        constexpr int experts = 128;
        constexpr int tokens = 5;
        constexpr int selected = 8;
        auto logits = ggml_new_tensor_2d(context, GGML_TYPE_F32, experts, tokens);
        ggml_set_input(logits);
        auto make_softmax = [&](ggml_tensor * input) {
            return selection == "tagged" ? ggml_reex_soft_max_f32(context, input) :
                ggml_soft_max_ext(context, input, nullptr, 1.0f, 0.0f);
        };
        ggml_tensor * softmax = nullptr;
        ggml_tensor * ids = nullptr;
        ggml_tensor * output = nullptr;
        ggml_tensor * start = nullptr;
        if (architecture == "delayed") {
            auto reshaped = ggml_reshape_3d(context, logits, 1, experts, tokens);
            start = ggml_argsort(context, logits, GGML_SORT_ORDER_DESC);
            ids = ggml_view_2d(context, start, selected, tokens, start->nb[1], 0);
            auto picked = ggml_get_rows(context, reshaped, ids);
            auto picked_rows = ggml_reshape_2d(context, picked, selected, tokens);
            softmax = make_softmax(picked_rows);
            output = ggml_reshape_3d(context, softmax, 1, selected, tokens);
        } else {
            softmax = make_softmax(logits);
            start = softmax;
            auto reshaped = ggml_reshape_3d(context, softmax, 1, experts, tokens);
            auto sorted = ggml_argsort(context, softmax, GGML_SORT_ORDER_DESC);
            ids = ggml_view_2d(context, sorted, selected, tokens, sorted->nb[1], 0);
            output = ggml_get_rows(context, reshaped, ids);
        }
        if (preservation == "softmax-output") {
            ggml_set_output(softmax);
        } else if (preservation == "terminal-output") {
            ggml_set_output(output);
        }
        auto graph = ggml_new_graph(context);
        ggml_build_forward_expand(graph, output);
        nlohmann::json nodes = nlohmann::json::array();
        int start_index = -1;
        int ids_index = -1;
        int output_index = -1;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const auto node = ggml_graph_node(graph, i);
            if (node == start) { start_index = i; }
            if (node == ids) { ids_index = i; }
            if (node == output) { output_index = i; }
            nodes.push_back({ { "index", i }, { "op", ggml_op_name(node->op) }, { "flags", node->flags },
                              { "uses", ggml_node_get_use_count(graph, i) } });
        }
        require(start_index >= 0 && ids_index >= 0 && output_index >= 0, "fusion graph nodes missing");
        std::vector<int> indices;
        std::vector<ggml_op> operations;
        for (int i = start_index; i <= output_index; ++i) {
            indices.push_back(i);
            operations.push_back(ggml_graph_node(graph, i)->op);
        }
        const int outputs[] = { ids_index, output_index };
        const bool common_match = ggml_can_fuse_subgraph_ext(graph, indices.data(), indices.size(),
            operations.data(), outputs, 2);
        float scale;
        std::memcpy(&scale, softmax->op_params, sizeof(scale));
        require(ggml_reex_is_softmax_f32(softmax) == (selection == "tagged"), "precision tag mismatch");
        buffer = ggml_backend_alloc_ctx_tensors(context, backend);
        require(buffer != nullptr, "backend tensor allocation failed");
        std::vector<float> input(experts * tokens);
        for (int token = 0; token < tokens; ++token) {
            for (int expert = 0; expert < experts; ++expert) {
                input[token * experts + expert] = std::sin(static_cast<float>(expert * 17 + token * 11)) * 13.0f +
                    static_cast<float>(expert) * 0.0173f;
            }
        }
        ggml_backend_tensor_set(logits, input.data(), 0, input.size() * sizeof(float));
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "graph execution failed");
        std::vector<float> values(selected * tokens);
        std::vector<int32_t> selected_ids(selected * tokens);
        ggml_backend_tensor_get(output, values.data(), 0, values.size() * sizeof(float));
        for (int token = 0; token < tokens; ++token) {
            ggml_backend_tensor_get(ids, selected_ids.data() + token * selected,
                token * ids->nb[1], selected * sizeof(int32_t));
        }
        require(std::filesystem::create_directories(output_dir), "cannot create new output directory");
        write_binary(output_dir / "input.f32", input);
        write_binary(output_dir / "output.f32", values);
        write_binary(output_dir / "ids.i32", selected_ids);
        nlohmann::json report = {
            { "architecture", architecture }, { "selection", selection }, { "preservation", preservation },
            { "experts", experts }, { "tokens", tokens }, { "selected", selected }, { "dtype", "F32" },
            { "common_fusion_match", common_match }, { "softmax_flags", softmax->flags },
            { "scale", scale }, { "mask", softmax->src[1] != nullptr }, { "sinks", softmax->src[2] != nullptr },
            { "nodes", nodes }, { "values", values }, { "ids", selected_ids }
        };
        std::ofstream metadata(output_dir / "graph.json");
        metadata << report.dump(2) << '\n';
        require(bool(metadata), "cannot write graph metadata");
        std::cout << report.dump() << '\n';
        ggml_backend_buffer_free(buffer);
        ggml_backend_free(backend);
        ggml_free(context);
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        if (buffer) { ggml_backend_buffer_free(buffer); }
        if (backend) { ggml_backend_free(backend); }
        if (context) { ggml_free(context); }
        return 1;
    }
}
