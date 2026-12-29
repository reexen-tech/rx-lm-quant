#include "../../../src/llama-ext.h"
#include "../../../src/reex/reex_sage_attention.h"
#ifdef GGML_REEX_BF16_PIPELINE
#include "../../../src/reex/reex_bf16_pipeline.h"
#endif
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int n_layer = 2;
constexpr int n_embd = 64;
constexpr int n_vocab = 32;
constexpr int n_expert = 2;

struct checks {
    int passed = 0;
    int failed = 0;

    void test(bool condition, const std::string & name) {
        std::printf("%s %s\n", condition ? "PASS" : "FAIL", name.c_str());
        condition ? ++passed : ++failed;
    }
};

void fill_tensor(ggml_tensor * tensor, void *) {
    std::vector<float> values(ggml_nelements(tensor));
    const bool norm = std::strstr(tensor->name, "norm") != nullptr;
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = norm ? 1.0f : 0.03125f * std::sin(float(i + 1));
    }
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> packed(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            packed[i] = ggml_fp32_to_bf16(values[i]);
        }
        ggml_backend_tensor_set(tensor, packed.data(), 0, ggml_nbytes(tensor));
    } else {
        throw std::runtime_error("unexpected fixture weight dtype");
    }
}

using metadata_ptr = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;

metadata_ptr metadata(const std::string & kind) {
    metadata_ptr result(gguf_init_empty(), gguf_free);
    const std::string arch = kind == "non-llama" ? "qwen2" : "llama";
    const auto integer = [&](const char * key, uint32_t value) {
        gguf_set_val_u32(result.get(), (arch + "." + key).c_str(), value);
    };
    gguf_set_val_str(result.get(), "general.architecture", arch.c_str());
    gguf_set_val_str(result.get(), "general.name", "GLM-ASR tiny graph fixture");
    integer("vocab_size", n_vocab);
    integer("context_length", 64);
    integer("embedding_length", n_embd);
    integer("block_count", n_layer);
    integer("feed_forward_length", 128);
    integer("attention.head_count", 1);
    integer("attention.head_count_kv", 1);
    integer("rope.dimension_count", n_embd);
    gguf_set_val_f32(result.get(), (arch + ".rope.freq_base").c_str(), 10000.0f);
    gguf_set_val_f32(result.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    gguf_set_val_str(result.get(), "tokenizer.ggml.model", "none");
    if (kind == "reject-r4") {
        gguf_set_val_str(result.get(), "reex.glmasr.spin.r4", "hadamard-64-v1");
    }
    if (kind == "moe") {
        integer("expert_count", n_expert);
        integer("expert_used_count", n_expert);
    }
    if (kind == "plain" || kind == "moe") {
        gguf_set_val_str(result.get(), "general.name", "ordinary llama fixture");
    }
    if (kind != "plain" && kind != "missing-metadata" && kind != "misleading-name" && kind != "moe") {
        gguf_set_val_str(result.get(), "reex.glmasr.role", kind == "wrong-role" ? "audio" : "text");
        gguf_set_val_str(result.get(), "reex.glmasr.architecture", kind == "wrong-architecture" ?
                "OtherForConditionalGeneration" : "GlmAsrForConditionalGeneration");
        gguf_set_val_str(result.get(), "reex.glmasr.required_runtime", kind == "wrong-runtime" ?
                "OTHER_RUNTIME" : "REEX_GLM_ASR_NANO");
        gguf_set_val_u32(result.get(), "reex.glmasr.contract_version", kind == "wrong-version" ? 2 : 1);
    }
    return result;
}

model_ptr load_no_bias_model(gguf_context * meta, const llama_model_params & params, bool moe) {
    const ggml_init_params init = {4 * 1024 * 1024 + size_t(n_layer) * 256 * 1024, nullptr, false};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(ggml_init(init), ggml_free);
    const auto add = [&](const std::string & name, int64_t rows, int64_t columns = 1, int64_t experts = 1) {
        // Match the dense GLM-ASR GGUFs: even Q4 models retain BF16 norm weights.
        const bool norm = name.find("norm") != std::string::npos;
        const ggml_type vector_type = norm && !moe ? GGML_TYPE_BF16 : GGML_TYPE_F32;
        auto * tensor = experts != 1 ? ggml_new_tensor_3d(tensors.get(), GGML_TYPE_F32, rows, columns, experts) :
            columns == 1 ? ggml_new_tensor_1d(tensors.get(), vector_type, rows) :
                ggml_new_tensor_2d(tensors.get(), GGML_TYPE_F32, rows, columns);
        ggml_set_name(tensor, name.c_str());
        if (tensor->type == GGML_TYPE_BF16) {
            std::fill_n(static_cast<ggml_bf16_t *>(tensor->data), rows, ggml_fp32_to_bf16(1.0f));
        } else {
            float * values = static_cast<float *>(tensor->data);
            for (int64_t i = 0; i < rows * columns * experts; ++i) {
                values[i] = norm ? 1.0f : 0.03125f * std::sin(float(i + 1));
            }
        }
        gguf_add_tensor(meta, tensor);
    };
    add("token_embd.weight", n_embd, n_vocab);
    add("output_norm.weight", n_embd);
    add("output.weight", n_embd, n_vocab);
    for (int layer = 0; layer < n_layer; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        for (const char * name : {"attn_norm.weight", "ffn_norm.weight"}) {
            add(prefix + name, n_embd);
        }
        for (const char * name : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"}) {
            add(prefix + name, n_embd, n_embd);
        }
        if (moe) {
            add(prefix + "ffn_gate_inp.weight", n_embd, n_expert);
            add(prefix + "ffn_up_exps.weight", n_embd, 128, n_expert);
            add(prefix + "ffn_gate_exps.weight", n_embd, 128, n_expert);
            add(prefix + "ffn_down_exps.weight", 128, n_embd, n_expert);
        } else {
            add(prefix + "ffn_up.weight", n_embd, 128);
            add(prefix + "ffn_gate.weight", n_embd, 128);
            add(prefix + "ffn_down.weight", 128, n_embd);
        }
    }
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
    if (!file || !gguf_write_to_file_ptr(meta, file.get(), false) || std::fflush(file.get())) {
        throw std::runtime_error("no-bias tiny GGUF serialization failed");
    }
    std::rewind(file.get());
    return model_ptr(llama_model_load_from_file_ptr(file.get(), params), llama_model_free);
}

bool is_view(const ggml_tensor * tensor) {
    return tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_RESHAPE ||
           tensor->op == GGML_OP_PERMUTE || tensor->op == GGML_OP_TRANSPOSE;
}

const ggml_tensor * skip_views(const ggml_tensor * tensor) {
    while (tensor && is_view(tensor)) {
        tensor = tensor->src[0];
    }
    return tensor;
}

bool is_roundtrip(const ggml_tensor * tensor) {
    tensor = skip_views(tensor);
    return tensor && tensor->type == GGML_TYPE_F32 && tensor->op == GGML_OP_CPY &&
        tensor->src[0] && tensor->src[0]->type == GGML_TYPE_BF16 &&
        tensor->src[0]->op == GGML_OP_CPY && tensor->src[0]->src[0] &&
        tensor->src[0]->src[0]->type == GGML_TYPE_F32;
}

ggml_tensor * named(ggml_cgraph * graph, const char * stem, int layer = -1) {
    const std::string name = layer < 0 ? std::string(stem) : std::string(stem) + "-" + std::to_string(layer);
    return ggml_graph_get_tensor(graph, name.c_str());
}

bool has_roundtrip_consumer(ggml_cgraph * graph, const ggml_tensor * source) {
    if (!source) {
        return false;
    }
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto * node = ggml_graph_node(graph, i);
        if (is_roundtrip(node) && skip_views(node)->src[0]->src[0] == source) {
            return true;
        }
    }
    return false;
}

bool is_store_boundary(ggml_cgraph * graph, const ggml_tensor * tensor) {
    if (is_roundtrip(tensor)) {
        return true;
    }
    if (!tensor || tensor->type != GGML_TYPE_BF16 || tensor->op != GGML_OP_CPY ||
            !tensor->src[0] || tensor->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto * node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_CPY && node->type == GGML_TYPE_F32 && node->src[0] == tensor) {
            return true;
        }
    }
    return false;
}

bool linear_boundary(ggml_cgraph * graph, const ggml_tensor * source, bool optional_scales) {
    if (has_roundtrip_consumer(graph, source)) {
        return true;
    }
    if (optional_scales) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const auto * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL && node->src[0] == source && node->src[1] &&
                    std::strstr(node->src[1]->name, "scale") && has_roundtrip_consumer(graph, node)) {
                return true;
            }
        }
    }
    return false;
}

void graph_boundaries(checks & check, ggml_cgraph * graph, bool enabled, bool optional_scales, bool moe) {
    int roundtrips = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto * node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_CPY && is_roundtrip(node)) {
            ++roundtrips;
        }
    }
    std::printf("OBSERVE graph_nodes=%d roundtrips=%d expected_enabled=%d\n",
            ggml_graph_n_nodes(graph), roundtrips, int(enabled));
    if (!enabled) {
        check.test(roundtrips == 0, "disabled graph has no pipeline roundtrip");
        return;
    }
    int linears = 0;
    int expert_linears = 0;
    int norms = 0;
    int fused_swiglu = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto * node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_MUL_MAT && node->src[0] &&
                std::strstr(node->src[0]->name, ".weight")) {
            ++linears;
            check.test(linear_boundary(graph, node, optional_scales), std::string("actual Linear output boundary: ") + node->src[0]->name);
        }
        if (node->op == GGML_OP_MUL_MAT_ID && node->src[0] &&
                std::strstr(node->src[0]->name, ".weight")) {
            ++expert_linears;
            check.test(linear_boundary(graph, node, false), std::string("actual expert Linear output boundary: ") + node->src[0]->name);
        }
        if (node->op == GGML_OP_RMS_NORM) {
            ++norms;
            check.test(node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32, "RMSNorm internal arithmetic remains F32");
        }
        if (node->op == GGML_OP_GLU) {
            ++fused_swiglu;
            check.test(node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
                    node->src[1] && node->src[1]->type == GGML_TYPE_F32, "fused SwiGLU arithmetic remains F32");
        }
    }
    check.test(linears >= 5 * n_layer + 1, "actual per-layer Linear and final head coverage");
    check.test(expert_linears == (moe ? 3 * n_layer : 0), "actual expert Linear coverage");
    check.test(norms == 2 * n_layer + 1 && fused_swiglu == n_layer, "Norm and fused SwiGLU remain single compute operations");
    check.test(is_store_boundary(graph, named(graph, "reex_glmasr_bf16_input_consumed")), "consumed embedding boundary");
    for (int layer = 0; layer < n_layer; ++layer) {
        const std::string suffix = " layer=" + std::to_string(layer);
        for (const char * name : {"attn_norm", moe ? "ffn_moe_hidden_states" : "ffn_norm",
                                 moe ? "ffn_moe_swiglu" : "ffn_swiglu"}) {
            check.test(is_roundtrip(named(graph, name, layer)), std::string(name) + " boundary" + suffix);
        }
        if (moe) {
            for (const char * name : {"ffn_moe_logits", "ffn_moe_probs", "ffn_moe_out"}) {
                check.test(is_roundtrip(named(graph, name, layer)) || has_roundtrip_consumer(graph, named(graph, name, layer)),
                        std::string(name) + " boundary" + suffix);
            }
        }
        const auto * attention_output = named(graph, "attn_out", layer);
        check.test(attention_output && attention_output->type == GGML_TYPE_F32, "attention wrapper carrier remains F32" + suffix);
        for (const char * name : {"reex_glmasr_bf16_q_rope", "reex_glmasr_bf16_k_rope",
                                 "reex_glmasr_bf16_attn_residual", "reex_glmasr_bf16_ffn_residual"}) {
            check.test(is_store_boundary(graph, named(graph, name, layer)), std::string(name) + suffix);
        }
        check.test(has_roundtrip_consumer(graph, named(graph, "kq", layer)), "QK result boundary" + suffix);
        check.test(is_roundtrip(named(graph, "kq_soft_max", layer)), "probability boundary" + suffix);
        check.test(is_roundtrip(named(graph, "kqv", layer)), "PV result boundary" + suffix);
    }
    check.test(is_roundtrip(named(graph, "result_norm")), "final norm boundary");
    check.test(is_roundtrip(named(graph, "result_output")), "final Linear boundary");
}

uint32_t float_bits(float value) {
    uint32_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

float from_bits(uint32_t bits) {
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

uint16_t rne_bf16(uint32_t bits) {
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return uint16_t((bits >> 16) | 0x40U);
    }
    uint32_t kept = bits >> 16;
    const uint32_t discarded = bits & 0xffffU;
    if (discarded > 0x8000U || (discarded == 0x8000U && (kept & 1U))) {
        ++kept;
    }
    return uint16_t(kept);
}

struct execution_observer {
    size_t stores = 0;
    size_t values = 0;
    size_t mismatches = 0;
    size_t embedding_ties = 0;
};

bool observe_rounding(ggml_tensor * tensor, bool ask, void * opaque) {
    const bool store = tensor->op == GGML_OP_CPY && tensor->type == GGML_TYPE_BF16 &&
        tensor->src[0] && tensor->src[0]->type == GGML_TYPE_F32;
    if (ask) {
        return store;
    }
    if (!store) {
        return true;
    }
    auto & observer = *static_cast<execution_observer *>(opaque);
    const size_t size = ggml_nelements(tensor);
    std::vector<float> before(size);
    std::vector<ggml_bf16_t> after(size);
    ggml_backend_tensor_get(tensor->src[0], before.data(), 0, size * sizeof(float));
    ggml_backend_tensor_get(tensor, after.data(), 0, size * sizeof(ggml_bf16_t));
    for (size_t i = 0; i < size; ++i) {
        const uint32_t bits = float_bits(before[i]);
        observer.mismatches += after[i].bits != rne_bf16(bits);
        if (std::strstr(tensor->name, "reex_glmasr_bf16_input_consumed") && (bits & 0xffffU) == 0x8000U) {
            ++observer.embedding_ties;
        }
    }
    ++observer.stores;
    observer.values += size;
    return true;
}

void execute_rounding(checks & check, llama_context * context, execution_observer & observer, bool enabled) {
    const uint32_t patterns[] = {0x3f808000U, 0x3f818000U, 0xbf808000U, 0xbf818000U,
        0x3f807fffU, 0x3f808001U, 0x3f817fffU, 0x3f818001U,
        0x00000000U, 0x80000000U, 0x00000001U, 0x00808000U};
    llama_batch batch = llama_batch_init(4, n_embd, 1);
    batch.n_tokens = 4;
    for (int token = 0; token < batch.n_tokens; ++token) {
        batch.pos[token] = token;
        batch.n_seq_id[token] = 1;
        batch.seq_id[token][0] = 0;
        batch.logits[token] = 1;
        for (int dim = 0; dim < n_embd; ++dim) {
            batch.embd[token * n_embd + dim] = from_bits(patterns[dim % (sizeof(patterns) / sizeof(patterns[0]))]);
        }
    }
    for (int replay = 0; replay < 2; ++replay) {
        llama_memory_clear(llama_get_memory(context), true);
        const int code = llama_decode(context, batch);
        llama_synchronize(context);
        check.test(code == 0, "actual tiny embedding decode replay=" + std::to_string(replay));
        const float * logits = code == 0 ? llama_get_logits(context) : nullptr;
        bool finite = logits != nullptr;
        for (int i = 0; finite && i < batch.n_tokens * n_vocab; ++i) {
            finite = std::isfinite(logits[i]);
        }
        check.test(finite, "actual tiny logits finite replay=" + std::to_string(replay));
    }
    llama_batch_free(batch);
    std::printf("OBSERVE executed_stores=%zu values=%zu mismatches=%zu embedding_ties=%zu\n",
            observer.stores, observer.values, observer.mismatches, observer.embedding_ties);
    check.test(observer.mismatches == 0, "executed BF16 stores match independent bit RNE oracle");
    check.test(enabled ? observer.stores > 0 && observer.embedding_ties > 0 : observer.stores == 0,
            enabled ? "actual embedding tie cases reach pipeline stores" : "disabled actual execution has no pipeline stores");
}

#ifdef GGML_REEX_BF16_PIPELINE
void capacity_budget(checks & check) {
    check.test(reex_bf16_pipeline_graph_max_nodes(2040, 28) == 4401,
            "pipeline capacity includes additional metadata objects");
    check.test(reex_bf16_pipeline_graph_max_nodes(2040, 28, 28) == 4485,
            "MoE capacity includes selected-expert accumulation boundaries");
    const struct { uint32_t base; uint32_t layers; uint64_t moe; } arguments[] = {
        {std::numeric_limits<uint32_t>::max(), 28, 0},
        {0, std::numeric_limits<uint32_t>::max(), 0},
        {0, 1, std::numeric_limits<uint64_t>::max()},
    };
    for (const auto & argument : arguments) {
        bool rejected = false;
        try {
            (void) reex_bf16_pipeline_graph_max_nodes(argument.base, argument.layers, argument.moe);
        } catch (const std::overflow_error &) {
            rejected = true;
        }
        check.test(rejected, "metadata capacity arithmetic rejects uint32 overflow");
    }
}
#endif

void sage_types(checks & check, ggml_cgraph * graph) {
    int qk = 0;
    int pv = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto * node = ggml_graph_node(graph, i);
        if (node->op != GGML_OP_MUL_MAT) {
            continue;
        }
        const int tag = node->op_params[1];
        if (tag != REEX_SAGE_MM_QK && tag != REEX_SAGE_MM_PV) {
            continue;
        }
        tag == REEX_SAGE_MM_QK ? ++qk : ++pv;
        check.test(node->src[2] == nullptr && node->src[3] == nullptr,
                "Sage mask must not occupy a MUL_MAT scale input");
        check.test(node->src[4] != nullptr, "Sage keeps the attention mask as a graph dependency");
        check.test(node->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32,
                tag == REEX_SAGE_MM_QK ? "Sage QK F32 arithmetic carrier" : "Sage PV F32 arithmetic carrier");
        check.test(node->src[0]->type == (tag == REEX_SAGE_MM_QK ? GGML_TYPE_Q8_0 : GGML_TYPE_F16),
                tag == REEX_SAGE_MM_QK ? "Sage primary K remains Q8_0" : "Sage primary V remains F16");
    }
    check.test(qk == n_layer && pv == n_layer, "all layers retain actual tagged Sage QK/PV nodes");
}

} // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string kind = "glm";
    std::string expect = "enabled";
    bool execute = false;
    bool gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--case") == 0 && i + 1 < argc) {
            kind = argv[++i];
        } else if (std::strcmp(argv[i], "--expect") == 0 && i + 1 < argc) {
            expect = argv[++i];
        } else if (std::strcmp(argv[i], "--execute") == 0) {
            execute = true;
        } else if (std::strcmp(argv[i], "--gpu") == 0) {
            gpu = true;
        } else if (std::strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            char * end = nullptr;
            const long parsed = std::strtol(argv[++i], &end, 10);
            if (*end || parsed < 1 || parsed > 64) {
                return 2;
            }
            n_layer = int(parsed);
        } else {
            std::fprintf(stderr, "usage: %s --case CASE --expect enabled|disabled [--execute] [--gpu] [--layers N]\n", argv[0]);
            return 2;
        }
    }
    if (expect != "enabled" && expect != "disabled") {
        return 2;
    }
    checks check;
    std::string errors;
    llama_log_set([](ggml_log_level level, const char * message, void * opaque) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            *static_cast<std::string *>(opaque) += message;
        }
        if (level >= GGML_LOG_LEVEL_WARN || n_layer >= 28) {
            std::fputs(message, stderr);
        }
    }, &errors);
    try {
        ggml_backend_load_all();
        llama_backend_init();
        auto meta = metadata(kind);
        ggml_backend_dev_t devices[] = {ggml_backend_dev_by_type(gpu ? GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU), nullptr};
        if (!devices[0]) {
            throw std::runtime_error("requested backend is unavailable");
        }
        std::printf("OBSERVE requested_backend=%s\n", ggml_backend_dev_name(devices[0]));
        auto model_params = llama_model_default_params();
        model_params.devices = devices;
        model_params.n_gpu_layers = gpu ? 99 : 0;
        model_ptr model = (kind == "glm-no-bias" || kind == "moe") ? load_no_bias_model(meta.get(), model_params, kind == "moe") :
            model_ptr(llama_model_init_from_user(meta.get(), fill_tensor, nullptr, model_params), llama_model_free);
        if (kind == "reject-r4") {
            check.test(!model && errors.find("GGML_USE_REEX_Q64=ON") != std::string::npos,
                    "a build without Q64 rejects folded R4 weights before graph creation");
            return check.failed ? 1 : 0;
        }
        if (!model) {
            throw std::runtime_error("tiny model creation failed before policy selection");
        }
        std::printf("OBSERVE fixture_layers=%d fixture_tensor_count=%lld legacy_tensor_budget=%lld\n", n_layer,
                static_cast<long long>(gguf_get_n_tensors(meta.get())),
                static_cast<long long>(8 * gguf_get_n_tensors(meta.get())));
        auto params = llama_context_default_params();
        params.n_ctx = 64;
        params.n_batch = 8;
        params.n_ubatch = 8;
        params.n_threads = 1;
        params.n_threads_batch = 1;
        params.type_k = GGML_TYPE_F16;
        params.type_v = GGML_TYPE_F16;
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        execution_observer observer;
        if (execute) {
            params.cb_eval = observe_rounding;
            params.cb_eval_user_data = &observer;
        }
        context_ptr context(llama_init_from_model(model.get(), params), llama_free);
        {
            if (!context) {
                throw std::runtime_error("tiny context creation failed");
            }
            if (kind == "cvec") {
                std::vector<float> direction(n_layer * n_embd, 0.03125f);
                check.test(llama_set_adapter_cvec(context.get(), direction.data(), direction.size(), n_embd, 0, n_layer - 1) == 0,
                        "real control-vector adapter installed");
            }
            for (const int tokens : {4, 1}) {
                auto * graph = llama_graph_reserve(context.get(), tokens, 1, tokens);
                if (!graph) {
                    throw std::runtime_error("real llama graph reserve failed");
                }
                std::printf("OBSERVE case=%s query_tokens=%d expected=%s graph_capacity=%d\n",
                        kind.c_str(), tokens, expect.c_str(), ggml_graph_size(graph));
                check.test(ggml_graph_n_nodes(graph) < ggml_graph_size(graph), "actual graph nodes fit selected capacity");
                graph_boundaries(check, graph, expect == "enabled", kind != "glm-no-bias" && kind != "moe", kind == "moe");
                if (kind == "glm-no-bias" || kind == "moe") {
                    for (int layer = 0; layer < n_layer; ++layer) {
                        check.test(is_roundtrip(named(graph, "attn_out", layer)) == (expect == "enabled"),
                                "no-bias attention output matches selected direct Linear boundary");
                    }
                }
                if (kind == "cvec") {
                    int observed = 0;
                    for (int layer = 0; layer < n_layer; ++layer) {
                        const auto * marker = named(graph, "reex_glmasr_bf16_cvec", layer);
                        if (marker) {
                            ++observed;
                            check.test(is_store_boundary(graph, marker), "real cvec output boundary");
                        }
                    }
                    check.test(expect == "enabled" ? observed > 0 : observed == 0,
                            "actual cvec apply matches the compiled pipeline");
                }
                const char * sage = std::getenv("LLAMA_REEX_SAGE_A8W8");
                if (kind == "sage" || (n_layer >= 28 && sage && std::strcmp(sage, "1") == 0)) {
                    sage_types(check, graph);
                }
            }
            if (execute) {
                execute_rounding(check, context.get(), observer, expect == "enabled");
            }
#ifdef GGML_REEX_BF16_PIPELINE
            capacity_budget(check);
#endif
        }
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FAIL unexpected exception: %s\n", error.what());
        ++check.failed;
    }
    std::printf("SUMMARY passed=%d failed=%d gpu_execution=%d\n", check.passed, check.failed, int(gpu && execute));
    return check.failed ? 1 : 0;
}
