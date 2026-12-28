#include "../mtmd/mtmd-subcontext.h"
#include "../mtmd/mtmd-impl.h"
#include "../../vendor/nlohmann/json.hpp"
#if defined(GGML_CUDA) && defined(GGML_USE_REEX_Q64)
#include "../../ggml/src/ggml-cuda/reex/reex_q64_strict_trace.h"
#include <cuda_runtime_api.h>
#endif

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;

struct dump_state {
    fs::path directory;
    json checkpoints = json::array();
    std::set<std::string> names;
    std::string error;
    std::string injection_node;
    fs::path injection_file;
    std::vector<float> injection_values;
    bool injection_applied = false;
    std::set<int> trace_layers;
    bool trace_attention = false;
    bool q64_stats = false;
};

static bool wanted(const std::string & name) {
    static const std::set<std::string> names = {
        "glmasr_conv1", "glmasr_conv1_gelu", "glmasr_conv2", "glmasr_conv2_gelu",
        "glmasr_encoder_norm", "glmasr_stacked", "glmasr_projector_linear1",
        "glmasr_projector_gelu", "projected"};
    return names.count(name) || name.rfind("glmasr_encoder_layer-", 0) == 0;
}

static bool diagnostic_wanted(const std::string & name) {
    static const std::set<std::string> names = {
        "glmasr_attn_norm-20", "glmasr_q_rope-20", "glmasr_k_rope-20",
        "glmasr_attn_values-20", "glmasr_attn_residual-20", "glmasr_ffn_norm-20",
        "glmasr_ffn_up-20", "glmasr_ffn_gelu-20", "glmasr_ffn_down-20",
        "glmasr_rope_cos", "glmasr_rope_sin"};
    return names.count(name) != 0;
}

static bool trace_wanted(const std::string & name, const std::set<int> & layers, bool attention) {
    if (layers.empty()) {
        return false;
    }
    if (name == "glmasr_rope_cos" || name == "glmasr_rope_sin") {
        return true;
    }
    for (int layer : layers) {
        for (const char * prefix : {"glmasr_attn_norm", "glmasr_q_linear", "glmasr_k_linear", "glmasr_v_linear",
                "glmasr_q_rope", "glmasr_k_rope", "glmasr_attn_values", "glmasr_attn_o", "glmasr_attn_residual",
                "glmasr_ffn_norm", "glmasr_ffn_norm_baseline_raw", "glmasr_ffn_norm_baseline_weighted", "glmasr_ffn_norm_affine",
                "glmasr_ffn_up", "glmasr_ffn_gelu", "glmasr_ffn_down"}) {
            if (name == std::string(prefix) + "-" + std::to_string(layer)) {
                return true;
            }
        }
        if (attention) {
            for (const char * prefix : {"glmasr_attn_qk", "glmasr_attn_scores", "glmasr_attn_probs_f32", "glmasr_attn_probs"}) {
                if (name == std::string(prefix) + "-" + std::to_string(layer)) {
                    return true;
                }
            }
        }
    }
    return false;
}

static bool dump_tensor(ggml_tensor * tensor, bool ask, void * userdata) {
    auto & state = *static_cast<dump_state *>(userdata);
    const std::string name = tensor->name;
    if (ask) {
        return wanted(name) || trace_wanted(name, state.trace_layers, state.trace_attention) || (!state.injection_node.empty() &&
               (diagnostic_wanted(name) || name == state.injection_node));
    }
    try {
        if (!state.names.insert(name).second) {
            throw std::runtime_error("duplicate checkpoint " + name);
        }
        if (tensor->type != GGML_TYPE_F32 || tensor->ne[3] != 1) {
            throw std::runtime_error("checkpoint must have at most three F32 dimensions: " + name);
        }
        if (name == state.injection_node) {
            if (state.injection_applied || tensor->ne[2] != 1 || !ggml_is_contiguous(tensor) ||
                    state.injection_values.size() != static_cast<size_t>(ggml_nelements(tensor))) {
                throw std::runtime_error("injection requires one contiguous F32 [channels,time] checkpoint: " + name);
            }
            ggml_backend_tensor_set(tensor, state.injection_values.data(), 0,
                                    state.injection_values.size() * sizeof(float));
            state.injection_applied = true;
        }
        std::vector<uint8_t> storage(ggml_nbytes(tensor));
        ggml_backend_tensor_get(tensor, storage.data(), 0, storage.size());
        std::vector<float> packed;
        packed.reserve(ggml_nelements(tensor));
        for (int64_t outer = 0; outer < tensor->ne[2]; ++outer) {
            for (int64_t row = 0; row < tensor->ne[1]; ++row) {
                for (int64_t channel = 0; channel < tensor->ne[0]; ++channel) {
                    float value;
                    std::memcpy(&value, storage.data() + outer * tensor->nb[2] + row * tensor->nb[1] +
                                channel * tensor->nb[0], sizeof(value));
                    if (!std::isfinite(value)) {
                        throw std::runtime_error("nonfinite checkpoint " + name);
                    }
                    packed.push_back(value);
                }
            }
        }
        const fs::path output = state.directory / (name + ".f32");
        std::ofstream stream(output, std::ios::binary);
        stream.exceptions(std::ios::badbit | std::ios::failbit);
        stream.write(reinterpret_cast<const char *>(packed.data()), packed.size() * sizeof(float));
        stream.close();
        const bool three_dimensions = tensor->ne[2] != 1;
        const bool attention_matrix = name.rfind("glmasr_attn_qk-", 0) == 0 || name.rfind("glmasr_attn_scores-", 0) == 0 ||
                                      name.rfind("glmasr_attn_probs", 0) == 0;
        const json shape = three_dimensions ? json{tensor->ne[2], tensor->ne[1], tensor->ne[0]} :
                                              json{tensor->ne[1], tensor->ne[0]};
        state.checkpoints.push_back({{"name", name}, {"path", fs::absolute(output).string()},
            {"shape", shape}, {"layout", three_dimensions ? (attention_matrix ? "HQT" : "THD") : "TC"},
            {"dtype", "float32_le"}, {"source_dtype", name.rfind("glmasr_attn_probs_f32-", 0) == 0 ||
                name.rfind("glmasr_ffn_norm_baseline_raw-", 0) == 0 || name.rfind("glmasr_ffn_norm_baseline_weighted-", 0) == 0 ||
                name.rfind("glmasr_ffn_norm_affine-", 0) == 0 ?
                "F32 before BF16 RNE" : "BF16 RNE expanded to F32"},
            {"native_strides", {tensor->nb[0], tensor->nb[1], tensor->nb[2], tensor->nb[3]}}});
        if (name.rfind("glmasr_ffn_norm_baseline_", 0) == 0) {
            state.checkpoints.back()["diagnostic_role"] = "unselected baseline; CUDA affine recomputes source-order statistics";
        }
    } catch (const std::exception & error) {
        state.error = error.what();
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    try {
        if (argc != 3 && argc < 6) {
            throw std::runtime_error("usage: reex-glmasr-nano-probe MODEL MEL_F32 FRAMES NEW_OUTPUT_DIR cpu|gpu [--inject NODE F32_TC_FILE] [--trace-layers 0,1,...] [--q64-stats]\n"
                                     "       reex-glmasr-nano-probe MODEL --load-only");
        }
        const uint16_t endian = 1;
        if (*reinterpret_cast<const uint8_t *>(&endian) != 1) {
            throw std::runtime_error("portable probe requires a little-endian host");
        }
        ggml_backend_load_all();
        dump_state state;
        for (int argument = 6; argument < argc;) {
            if (std::string(argv[argument]) == "--q64-stats" && !state.q64_stats) {
                state.q64_stats = true;
                ++argument;
                continue;
            }
            if (std::string(argv[argument]) == "--trace-attention" && !state.trace_attention) {
                state.trace_attention = true;
                ++argument;
                continue;
            }
            if (std::string(argv[argument]) == "--trace-layers" && argument + 1 < argc) {
                std::istringstream stream(argv[argument + 1]);
                std::string token;
                while (std::getline(stream, token, ',')) {
                    size_t consumed = 0;
                    const int layer = std::stoi(token, &consumed);
                    if (consumed != token.size() || layer < 0 || layer >= 32 || !state.trace_layers.insert(layer).second) {
                        throw std::runtime_error("trace layers must be distinct integers in [0,31]");
                    }
                }
                if (state.trace_layers.empty()) {
                    throw std::runtime_error("empty trace layer list");
                }
                argument += 2;
                continue;
            }
            if (std::string(argv[argument]) != "--inject" || argument + 2 >= argc || !state.injection_node.empty()) {
                throw std::runtime_error("expected --inject NODE FILE or --trace-layers LIST");
            }
            state.injection_node = argv[argument + 1];
            state.injection_file = fs::absolute(argv[argument + 2]);
            argument += 3;
            std::ifstream injection(state.injection_file, std::ios::binary | std::ios::ate);
            const std::streamoff bytes = injection ? static_cast<std::streamoff>(injection.tellg()) : -1;
            if (bytes <= 0 || bytes % sizeof(float) != 0 || bytes > 512 * 1024 * 1024) {
                throw std::runtime_error("invalid injection F32 byte count");
            }
            state.injection_values.resize(static_cast<size_t>(bytes) / sizeof(float));
            injection.seekg(0);
            injection.read(reinterpret_cast<char *>(state.injection_values.data()), bytes);
            for (float value : state.injection_values) {
                if (!std::isfinite(value)) {
                    throw std::runtime_error("nonfinite injection input");
                }
            }
        }
        if (state.trace_attention && state.trace_layers.empty()) {
            throw std::runtime_error("--trace-attention requires --trace-layers");
        }
        mtmd_context_params params{};
        params.use_gpu = argc >= 6 && std::string(argv[5]) == "gpu";
        if (argc >= 6 && !params.use_gpu && std::string(argv[5]) != "cpu") {
            throw std::runtime_error("backend must be cpu or gpu");
        }
        params.warmup = false;
        params.cb_eval = dump_tensor;
        params.cb_eval_user_data = &state;
        if (params.use_gpu) {
            params.device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            if (!params.device) {
                throw std::runtime_error("GPU requested but unavailable");
            }
        }
        if (state.q64_stats && (!params.use_gpu || !state.injection_node.empty())) {
            throw std::runtime_error("Q64 execution statistics require the ordinary GPU graph");
        }
#if !defined(GGML_CUDA) || !defined(GGML_USE_REEX_Q64)
        if (state.q64_stats) {
            throw std::runtime_error("Q64 execution statistics require CUDA and Q64 build support");
        }
#endif
        auto buft = ggml_backend_dev_buffer_type(params.device ? params.device :
                ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
        const auto loaded = mtmd_model_load(argv[1], mtmd_model_params{}, buft);
        if (!loaded.a || loaded.v || loaded.gen_a) {
            throw std::runtime_error("expected exactly one audio encoder");
        }
        mtmd_backends backends(params.device, 8, loaded.a->max_nodes, params.cb_eval, params.cb_eval_user_data);
        mtmd_subcontext audio(*loaded.a, backends, {MTMD_FLASH_ATTN_TYPE_DISABLED, false});
        if (argc == 3) {
            if (std::string(argv[2]) != "--load-only") {
                throw std::runtime_error("expected --load-only");
            }
            std::cout << "audio loader accepted\n";
            return 0;
        }
        const int frames = std::stoi(argv[3]);
        if (frames <= 0 || frames > 3000) {
            throw std::runtime_error("frames must be in [1,3000]");
        }
        state.directory = fs::absolute(argv[4]);
        if (!fs::create_directory(state.directory)) {
            throw std::runtime_error("output directory must be new");
        }
        std::vector<float> mel(static_cast<size_t>(frames) * 128);
        std::ifstream input(argv[2], std::ios::binary | std::ios::ate);
        if (!input || input.tellg() != static_cast<std::streamoff>(mel.size() * sizeof(float))) {
            throw std::runtime_error("mel file size mismatch");
        }
        input.seekg(0);
        input.read(reinterpret_cast<char *>(mel.data()), mel.size() * sizeof(float));
        for (float value : mel) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("nonfinite mel input");
            }
        }
        mtmd_image_f32 image;
        image.set_size({frames, 128}, false, true);
        image.cpy_buf(mel);
        std::vector<float> output(audio.model.n_output_tokens(&image) * audio.model.n_mmproj_embd());
        mtmd_image_f32_batch batch;
        batch.is_audio = true;
        batch.entries.push_back(std::move(image));
#if defined(GGML_CUDA) && defined(GGML_USE_REEX_Q64)
        if (state.q64_stats) {
            ggml_reex_cuda_reset_q64_w8a8_stats();
            std::cerr << "M5_AUDIO_Q64_EXEC_BEGIN\n" << std::flush;
        }
#endif
        if (!audio.encode_batch(8, &batch, output) || !state.error.empty()) {
            throw std::runtime_error("native encode failed: " + state.error);
        }
        json strict_stats = nullptr;
#if defined(GGML_CUDA) && defined(GGML_USE_REEX_Q64)
        if (state.q64_stats) {
            if (cudaDeviceSynchronize() != cudaSuccess) {
                throw std::runtime_error("CUDA synchronization failed before Q64 statistics readback");
            }
            strict_stats = {{"hits", ggml_reex_cuda_get_q64_w8a8_hits()},
                {"unique_hits", ggml_reex_cuda_get_q64_w8a8_unique_hits()},
                {"fallbacks", ggml_reex_cuda_get_q64_w8a8_fallbacks()}, {"synchronized", true}};
            std::cerr << "M5_AUDIO_Q64_EXEC_END\n" << std::flush;
            std::ofstream stats_file(state.directory / "q64-statistics.json");
            stats_file.exceptions(std::ios::badbit | std::ios::failbit);
            stats_file << strict_stats.dump(2) << '\n';
        }
#endif
        const size_t ordinary_checkpoints = std::count_if(state.names.begin(), state.names.end(), wanted);
        if (ordinary_checkpoints != 41) {
            throw std::runtime_error("missing checkpoints; expected 41 got " + std::to_string(ordinary_checkpoints));
        }
        if (!state.injection_node.empty() && !state.injection_applied) {
            throw std::runtime_error("injection node not executed: " + state.injection_node);
        }
        const json injection = state.injection_node.empty() ? json(nullptr) : json{
            {"node", state.injection_node}, {"file", state.injection_file.string()},
            {"elements", state.injection_values.size()}, {"layout", "TC"},
            {"dtype", "float32_le"}, {"applied", state.injection_applied}};
        json manifest = {{"schema", state.injection_node.empty() ? "reex-glmasr-native-probe-v1" :
                                                                 "reex-glmasr-native-injection-diagnostic-v1"},
            {"backend", params.use_gpu ? "gpu" : "cpu"},
            {"model", fs::absolute(argv[1]).string()}, {"mel", fs::absolute(argv[2]).string()},
            {"mel_frames", frames}, {"attention", "eager noncausal unmasked"},
            {"execution_kind", state.injection_node.empty() ? "ordinary_native" : "teacher_forced_diagnostic"},
            {"injection", injection},
            {"trace_layers", state.trace_layers},
            {"trace_attention", state.trace_attention},
            {"flash_attention", false}, {"checkpoints", state.checkpoints}};
        if (state.q64_stats) {
            manifest["q64_stats"] = strict_stats;
        }
        std::ofstream report(state.directory / "probe.json");
        report.exceptions(std::ios::badbit | std::ios::failbit);
        report << manifest.dump(2) << '\n';
        std::cout << manifest.dump() << '\n';
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
