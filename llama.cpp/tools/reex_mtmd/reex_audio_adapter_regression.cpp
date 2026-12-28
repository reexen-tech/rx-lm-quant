#include "../mtmd/mtmd-subcontext.h"
#include "../mtmd/mtmd-impl.h"
#include "../../vendor/nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;

int main(int argc, char ** argv) {
    try {
        if (argc != 8) {
            throw std::runtime_error("usage: reex-audio-adapter-regression MODEL audio|vision INPUT_F32 WIDTH HEIGHT NEW_OUTPUT_DIR cpu|gpu");
        }
        const std::string modality = argv[2];
        const std::string backend = argv[7];
        if ((modality != "audio" && modality != "vision") || (backend != "cpu" && backend != "gpu")) {
            throw std::runtime_error("unsupported modality or backend");
        }
        const int width = std::stoi(argv[4]);
        const int height = std::stoi(argv[5]);
        if (width <= 0 || height <= 0 || width > 16384 || height > 16384) {
            throw std::runtime_error("input dimensions out of range");
        }
        ggml_backend_load_all();
        mtmd_context_params params{};
        params.use_gpu = backend == "gpu";
        params.warmup = false;
        if (params.use_gpu) {
            params.device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            if (params.device == nullptr) {
                throw std::runtime_error("GPU unavailable");
            }
        }
        auto buft = ggml_backend_dev_buffer_type(params.device ? params.device :
                ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
        const auto loaded = mtmd_model_load(argv[1], mtmd_model_params{}, buft);
        const auto * model = modality == "audio" ? loaded.a.get() : loaded.v.get();
        if (!model) {
            throw std::runtime_error("requested encoder unavailable");
        }
        mtmd_backends backends(params.device, 4, model->max_nodes, nullptr, nullptr);
        mtmd_subcontext encoder(*model, backends, {MTMD_FLASH_ATTN_TYPE_DISABLED, false});
        auto * context = &encoder;
        const size_t elements = static_cast<size_t>(width) * height * (modality == "audio" ? 1 : 3);
        std::vector<float> input(elements);
        std::ifstream source(argv[3], std::ios::binary | std::ios::ate);
        if (!source || source.tellg() != static_cast<std::streamoff>(elements * sizeof(float))) {
            throw std::runtime_error("input byte count mismatch");
        }
        source.seekg(0);
        source.read(reinterpret_cast<char *>(input.data()), elements * sizeof(float));
        for (float value : input) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("nonfinite input");
            }
        }
        mtmd_image_f32 image;
        image.set_size({width, height}, false, modality == "audio");
        image.cpy_buf(input);
        const int tokens = context->model.n_output_tokens(&image);
        const int dimensions = context->model.n_mmproj_embd();
        if (tokens <= 0 || dimensions <= 0) {
            throw std::runtime_error("invalid output shape");
        }
        std::vector<float> output(static_cast<size_t>(tokens) * dimensions);
        mtmd_image_f32_batch batch;
        batch.is_audio = modality == "audio";
        batch.entries.push_back(std::move(image));
        if (!context->encode_batch(4, &batch, output)) {
            throw std::runtime_error("legacy graph execution failed");
        }
        double square_sum = 0.0;
        for (float value : output) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("nonfinite output");
            }
            square_sum += static_cast<double>(value) * value;
        }
        const fs::path destination = fs::absolute(argv[6]);
        if (!fs::create_directory(destination)) {
            throw std::runtime_error("output directory must be new");
        }
        std::ofstream binary(destination / "output.f32", std::ios::binary);
        binary.exceptions(std::ios::badbit | std::ios::failbit);
        binary.write(reinterpret_cast<const char *>(output.data()), output.size() * sizeof(float));
        binary.close();
        const auto bounds = std::minmax_element(output.begin(), output.end());
        json report = {{"schema", "reex-legacy-graph-regression-v1"},
            {"model", fs::absolute(argv[1]).string()}, {"input", fs::absolute(argv[3]).string()},
            {"modality", modality}, {"backend", backend}, {"flash_attention", false},
            {"input_width", width}, {"input_height", height}, {"output_shape", {tokens, dimensions}},
            {"output_layout", "TC"}, {"output_dtype", "float32_le"}, {"finite", true},
            {"output_rms", std::sqrt(square_sum / output.size())}, {"output_min", *bounds.first},
            {"output_max", *bounds.second}, {"output", (destination / "output.f32").string()}};
        std::ofstream manifest(destination / "result.json");
        manifest.exceptions(std::ios::badbit | std::ios::failbit);
        manifest << report.dump(2) << '\n';
        std::cout << report.dump() << '\n';
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
