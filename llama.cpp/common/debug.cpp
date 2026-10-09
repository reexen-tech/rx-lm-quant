#include "debug.h"

#include "common.h"
#include "log.h"

#ifdef GGML_USE_REEX_Q64
#include "reex/ggml-reex-q64-hw-dump.h"
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <set>
#include <string>
#include <vector>

// === REEX BEGIN: MoE golden-reference dump ===
static bool g_layer_dump_suppress = false;

void common_reex_set_dump_suppress(bool suppress) {
    g_layer_dump_suppress = suppress;
}
namespace {

struct moe_dump_cfg {
    bool          active = false;
    std::string   dir;
    std::set<int> layers;
};

moe_dump_cfg g_moe_dump_cfg;

bool moe_env_truthy(const char * value) {
    return value && value[0] && strcmp(value, "0") != 0;
}

bool moe_parse_name(const char * name, std::string & base, int & layer) {
    const char * dash = strrchr(name, '-');
    if (!dash || dash == name || dash[1] == '\0') {
        return false;
    }
    for (const char * p = dash + 1; *p; ++p) {
        if (*p < '0' || *p > '9') {
            return false;
        }
    }
    layer = atoi(dash + 1);
    base.assign(name, (size_t) (dash - name));
    return true;
}

bool moe_is_target_base(const std::string & base) {
    return base == "ffn_moe_topk"         ||
           base == "ffn_moe_weights"      ||
           base == "ffn_moe_weights_softmax" ||
           base == "ffn_moe_weights_norm" ||
           base == "ffn_moe_weights_scaled" ||
           base == "ffn_moe_hidden_states" ||
           base == "ffn_moe_down"         ||
           base == "ffn_moe_weighted"     ||
           base == "ffn_moe_out";
}

void moe_dump_tensor(
        const char * dir, const ggml_tensor * t, const uint8_t * data,
        int layer, const std::string & base) {
    const size_t  ts  = ggml_type_size(t->type);
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const int64_t ne2 = t->ne[2];
    const int64_t ne3 = t->ne[3];
    const int64_t n   = ne0 * ne1 * ne2 * ne3;

    std::vector<uint8_t> buf((size_t) n * ts);
    size_t out = 0;
    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                    const size_t off = (size_t) i0 * t->nb[0] + (size_t) i1 * t->nb[1]
                                     + (size_t) i2 * t->nb[2] + (size_t) i3 * t->nb[3];
                    memcpy(buf.data() + out, data + off, ts);
                    out += ts;
                }
            }
        }
    }

    char path[1200];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, t->name);
    if (FILE * file = fopen(path, "wb")) {
        if (!buf.empty()) {
            fwrite(buf.data(), 1, buf.size(), file);
        }
        fclose(file);
    } else {
        LOG_ERR("[moe-dump] failed to open %s for writing\n", path);
        return;
    }

    snprintf(path, sizeof(path), "%s/%s.json", dir, t->name);
    if (FILE * file = fopen(path, "w")) {
        fprintf(file, "{\n");
        fprintf(file, "  \"name\": \"%s\",\n", t->name);
        fprintf(file, "  \"base\": \"%s\",\n", base.c_str());
        fprintf(file, "  \"layer\": %d,\n", layer);
        fprintf(file, "  \"ggml_type\": \"%s\",\n", ggml_type_name(t->type));
        fprintf(file, "  \"ggml_type_enum\": %d,\n", (int) t->type);
        fprintf(file, "  \"type_size\": %zu,\n", ts);
        fprintf(file, "  \"ne\": [%lld, %lld, %lld, %lld],\n",
                (long long) ne0, (long long) ne1, (long long) ne2, (long long) ne3);
        fprintf(file, "  \"nb\": [%zu, %zu, %zu, %zu],\n",
                t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
        fprintf(file, "  \"layout\": \"logical_contiguous\"\n");
        fprintf(file, "}\n");
        fclose(file);
    }
}

} // namespace

void common_debug_moe_dump_set(const char * dir, const int * layers, int n_layers) {
    g_moe_dump_cfg.active = dir && dir[0];
    g_moe_dump_cfg.dir = dir ? dir : "";
    g_moe_dump_cfg.layers.clear();
    if (layers && n_layers > 0) {
        for (int i = 0; i < n_layers; ++i) {
            g_moe_dump_cfg.layers.insert(layers[i]);
        }
    }
}

void common_debug_moe_dump_clear() {
    g_moe_dump_cfg.active = false;
    g_moe_dump_cfg.dir.clear();
    g_moe_dump_cfg.layers.clear();
}
// === REEX END: MoE golden-reference dump ===

struct common_debug_cb_user_data::impl {
    std::vector<uint8_t>    data;
    std::vector<std::regex> tensor_filters;
    bool                    abort_on_nan{false};
};

common_debug_cb_user_data::common_debug_cb_user_data() : pimpl(std::make_unique<impl>()) {}
common_debug_cb_user_data::~common_debug_cb_user_data() = default;

common_debug_cb_user_data::common_debug_cb_user_data(
        const std::vector<std::string> & filter_patterns, bool abort_on_nan)
    : pimpl(std::make_unique<impl>())
{
    for (const auto & pattern : filter_patterns) {
        try {
            std::string anchored_pattern = "^" + pattern;
            pimpl->tensor_filters.emplace_back(anchored_pattern, std::regex::optimize);
        } catch (const std::regex_error & e) {
            throw std::runtime_error("Invalid regex pattern '" + pattern + "': " + e.what());
        }
    }
    pimpl->abort_on_nan = abort_on_nan;
}

common_debug_cb_user_data::common_debug_cb_user_data(
        common_params & params, const std::vector<std::string> & filter_patterns, bool abort_on_nan)
    : common_debug_cb_user_data(filter_patterns, abort_on_nan) {
    params.cb_eval           = common_debug_cb_eval;
    params.cb_eval_user_data = this;
}

static std::string common_ggml_ne_string(const ggml_tensor * t) {
    std::string str;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        str += std::to_string(t->ne[i]);
        if (i + 1 < GGML_MAX_DIMS) {
            str += ", ";
        }
    }
    return str;
}

static float common_ggml_get_float_value(const uint8_t * data,
                           ggml_type       type,
                           const size_t *  nb,
                           size_t          i0,
                           size_t          i1,
                           size_t          i2,
                           size_t          i3) {
    size_t i = i3 * nb[3] + i2 * nb[2] + i1 * nb[1] + i0 * nb[0];
    float  v;
    if (type == GGML_TYPE_F16) {
        v = ggml_fp16_to_fp32(*(const ggml_fp16_t *) &data[i]);
    } else if (type == GGML_TYPE_F32) {
        v = *(const float *) &data[i];
    } else if (type == GGML_TYPE_I64) {
        v = (float) *(const int64_t *) &data[i];
    } else if (type == GGML_TYPE_I32) {
        v = (float) *(const int32_t *) &data[i];
    } else if (type == GGML_TYPE_I16) {
        v = (float) *(const int16_t *) &data[i];
    } else if (type == GGML_TYPE_I8) {
        v = (float) *(const int8_t *) &data[i];
    } else if (type == GGML_TYPE_BF16) {
        v = ggml_bf16_to_fp32(*(const ggml_bf16_t *) &data[i]);
    } else {
        GGML_ABORT("fatal error");
    }
    return v;
}

#define INDENT "    "

static void common_debug_print_tensor(uint8_t * data, ggml_type type, const int64_t * ne, const size_t * nb, int64_t n, bool abort_on_nan) {
    GGML_ASSERT(n > 0);
    float sum = 0;
    for (int64_t i3 = 0; i3 < ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < ne[0]; i0++) {
                    const float v = common_ggml_get_float_value(data, type, nb, i0, i1, i2, i3);
                    sum += v;
                }
            }
        }
    }
    for (int64_t i3 = 0; i3 < ne[3]; i3++) {
        LOG(INDENT "[\n");
        for (int64_t i2 = 0; i2 < ne[2]; i2++) {
            if (i2 == n && ne[2] > 2 * n) {
                LOG(INDENT INDENT "..., \n");
                i2 = ne[2] - n;
            }
            LOG(INDENT INDENT "[\n");
            for (int64_t i1 = 0; i1 < ne[1]; i1++) {
                if (i1 == n && ne[1] > 2 * n) {
                    LOG(INDENT INDENT INDENT "..., \n");
                    i1 = ne[1] - n;
                }
                LOG(INDENT INDENT INDENT "[");
                for (int64_t i0 = 0; i0 < ne[0]; i0++) {
                    if (i0 == n && ne[0] > 2 * n) {
                        LOG("   ..., ");
                        i0 = ne[0] - n;
                    }
                    const float v = common_ggml_get_float_value(data, type, nb, i0, i1, i2, i3);
                    LOG("%12.4f", v);
                    if (i0 < ne[0] - 1) {
                        LOG(", ");
                    }
                }
                LOG("  ],\n");
            }
            LOG(INDENT INDENT "],\n");
        }
        LOG(INDENT "]\n");
        LOG(INDENT "sum = %f\n", sum);
    }

    if (abort_on_nan) {
        if (std::isnan(sum)) {
            LOG("encountered NaN - aborting\n");
            exit(0);
        }
    }
}

/**
 * GGML operations callback during the graph execution.
 *
 * @param t current tensor
 * @param ask when ask is true, the scheduler wants to know if we are interested in data from this tensor
 *            if we return true, a follow-up call will be made with ask=false in which we can do the actual collection.
 *            see ggml_backend_sched_eval_callback
 * @param user_data user data to pass at each call back
 * @return true to receive data or continue the graph, false otherwise
 */
bool common_debug_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cb_data = (common_debug_cb_user_data *) user_data;
    auto * pimpl = cb_data->pimpl.get();

    const struct ggml_tensor * src0 = t->src[0];
    const struct ggml_tensor * src1 = t->src[1];

    if (ask) {
        // === REEX BEGIN: Q64 HW dump operation boundary ===
#ifdef GGML_USE_REEX_Q64
        const reex_q64_hw_dump_cfg * hw = reex_q64_hw_dump_get_cfg();
        if (hw->active && t->name[0] &&
                (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID)) {
            const char * dash = strrchr(t->name, '-');
            const int layer = dash && dash[1] ? atoi(dash + 1) : -1;
            if (reex_q64_hw_dump_should_record(t->name, layer, hw->token)) {
                reex_q64_hw_dump_matmul_begin(t->name, layer);
            }
        }
#endif
        // === REEX END: Q64 HW dump operation boundary ===
        return true;  // Always retrieve data
    }

    bool matches_filter = pimpl->tensor_filters.empty();

    if (!matches_filter) {
        for (const auto & filter : pimpl->tensor_filters) {
            if (std::regex_search(t->name, filter)) {
                matches_filter = true;
                break;
            }
        }
    }

    char src1_str[128] = { 0 };
    if (src1) {
        snprintf(src1_str, sizeof(src1_str), "%s{%s}", src1->name, common_ggml_ne_string(src1).c_str());
    }

    if (matches_filter) {
        LOG("%s: %24s = (%s) %10s(%s{%s}, %s}) = {%s}\n", __func__, t->name, ggml_type_name(t->type),
            ggml_op_desc(t), src0->name, common_ggml_ne_string(src0).c_str(), src1 ? src1_str : "",
            common_ggml_ne_string(t).c_str());
    }

    const bool is_host = ggml_backend_buffer_is_host(t->buffer);

    if (!is_host) {
        auto n_bytes = ggml_nbytes(t);
        pimpl->data.resize(n_bytes);
        ggml_backend_tensor_get(t, pimpl->data.data(), 0, n_bytes);
    }

    // === REEX BEGIN: Q64 HW dump payload ===
#ifdef GGML_USE_REEX_Q64
    {
        const reex_q64_hw_dump_cfg * hw = reex_q64_hw_dump_get_cfg();
        if (hw->active && t->name[0] &&
                (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID)) {
            const char * dash = strrchr(t->name, '-');
            const int layer = dash && dash[1] ? atoi(dash + 1) : -1;
            if (reex_q64_hw_dump_should_record(t->name, layer, hw->token)) {
                std::vector<uint8_t> weight;
                std::vector<uint8_t> activation;
                std::vector<float> output;
                const void * weight_ptr = nullptr;
                const void * activation_ptr = nullptr;
                const float * output_ptr = nullptr;
                int64_t weight_bytes = 0;
                int64_t activation_bytes = 0;
                const int64_t output_count = ggml_nelements(t);

                if (src0) {
                    weight_bytes = (int64_t) ggml_nbytes(src0);
                    weight.resize((size_t) weight_bytes);
                    ggml_backend_tensor_get(src0, weight.data(), 0, (size_t) weight_bytes);
                    weight_ptr = weight.data();
                }
                if (src1) {
                    activation_bytes = (int64_t) ggml_nbytes(src1);
                    activation.resize((size_t) activation_bytes);
                    ggml_backend_tensor_get(src1, activation.data(), 0, (size_t) activation_bytes);
                    activation_ptr = activation.data();
                }
                if (t->type == GGML_TYPE_F32 && output_count > 0) {
                    output.resize((size_t) output_count);
                    const uint8_t * data = is_host ? (const uint8_t *) t->data : pimpl->data.data();
                    memcpy(output.data(), data, (size_t) output_count * sizeof(float));
                    output_ptr = output.data();
                }
                reex_q64_hw_dump_matmul_end(
                    t->name, layer,
                    weight_ptr, weight_bytes,
                    activation_ptr, activation_bytes,
                    output_ptr, output_count);
            }
        }
    }
#endif
    // === REEX END: Q64 HW dump payload ===

    // === REEX BEGIN: MoE golden-reference dump callback ===
    {
        bool active = g_moe_dump_cfg.active;
        const char * dir = active ? g_moe_dump_cfg.dir.c_str() : nullptr;
        const bool use_config_layers = active && !g_moe_dump_cfg.layers.empty();

        if (!active) {
            const char * env_only = getenv("REEX_DUMP_MOE_ONLY");
            const char * env_dir = getenv("REEX_DUMP_DIR");
            if (moe_env_truthy(env_only) && env_dir && env_dir[0]) {
                active = true;
                dir = env_dir;
            }
        }

        if (active && dir && dir[0] && t->name[0] && !ggml_is_quantized(t->type)) {
            std::string base;
            int layer = -1;
            if (moe_parse_name(t->name, base, layer) && moe_is_target_base(base)) {
                bool layer_ok = true;
                if (use_config_layers) {
                    layer_ok = g_moe_dump_cfg.layers.count(layer) > 0;
                } else if (const char * value = getenv("REEX_DUMP_LAYER")) {
                    const int requested = atoi(value);
                    if (requested >= 0) {
                        layer_ok = requested == layer;
                    }
                }
                if (layer_ok) {
                    const uint8_t * data = is_host ? (const uint8_t *) t->data : pimpl->data.data();
                    moe_dump_tensor(dir, t, data, layer, base);
                }
            }
        }
    }
    // === REEX END: MoE golden-reference dump callback ===

    // === REEX BEGIN: generic per-layer tensor dump ===
    // Runtime-gated via REEX_DUMP_DIR; not tied to GGML_REEX_LUT (LUT).
    // REEX_DUMP_LAYER=-1 dumps ALL layers; >=0 dumps only that layer (default 0).
    {
    static const char * dump_dir = getenv("REEX_DUMP_DIR");
    static const int dump_layer = [] {
        const char * value = getenv("REEX_DUMP_LAYER");
        return value ? atoi(value) : 0;
    }();
    if (dump_dir && dump_dir[0] && !ggml_is_quantized(t->type) &&
            !g_layer_dump_suppress &&
            !moe_env_truthy(getenv("REEX_DUMP_MOE_ONLY"))) {
        const char * name = t->name[0] ? t->name : nullptr;
        if (name) {
            bool should_dump = false;
            if (dump_layer < 0) {
                const char * p = name + strlen(name) - 1;
                while (p > name && *p >= '0' && *p <= '9') {
                    --p;
                }
                should_dump = (*p == '-' && p > name && p[1] != '\0')
                    || strncmp(name, "inp_embd", 8) == 0
                    || strncmp(name, "result_", 7) == 0
                    || strcmp(name, "output") == 0;
            } else {
                char suffix[32];
                snprintf(suffix, sizeof(suffix), "-%d", dump_layer);
                const size_t suffix_len = strlen(suffix);
                const size_t name_len = strlen(name);
                should_dump = (strcmp(name, "inp_embd") == 0 && dump_layer == 0)
                    || (name_len > suffix_len && strcmp(name + name_len - suffix_len, suffix) == 0);
            }

            if (should_dump) {
                const int64_t count = ggml_nelements(t);
                std::vector<float> values((size_t) count);
                const uint8_t * data = is_host ? (const uint8_t *) t->data : pimpl->data.data();
                for (int64_t index = 0; index < count; ++index) {
                    const int64_t i0 = index % t->ne[0];
                    const int64_t i1 = (index / t->ne[0]) % t->ne[1];
                    const int64_t i2 = (index / (t->ne[0] * t->ne[1])) % t->ne[2];
                    const int64_t i3 = index / (t->ne[0] * t->ne[1] * t->ne[2]);
                    values[(size_t) index] = common_ggml_get_float_value(data, t->type, t->nb, i0, i1, i2, i3);
                }
                char path[512];
                snprintf(path, sizeof(path), "%s/%s.bin", dump_dir, name);
                if (FILE * file = fopen(path, "wb")) {
                    fwrite(values.data(), sizeof(float), (size_t) count, file);
                    fclose(file);
                    LOG_ERR("[reex-dump] saved %s (%lld floats) -> %s\n",
                            name, (long long) count, path);
                }
            }
        }
    }
    }
    // === REEX END: generic per-layer tensor dump ===

    if (!ggml_is_quantized(t->type) && matches_filter) {
        uint8_t * data = is_host ? (uint8_t *) t->data : pimpl->data.data();
        common_debug_print_tensor(data, t->type, t->ne, t->nb, 3, pimpl->abort_on_nan);
    }

    return true;
}
