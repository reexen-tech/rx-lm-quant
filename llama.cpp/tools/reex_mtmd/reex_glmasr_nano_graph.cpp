#include "reex_glmasr_nano_graph.h"

#ifdef REEX_AUDIO_ADAPTERS

#include <stdexcept>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include "../../src/reex/reex_sage_attention.h"
#include "ggml-backend.h"
#include "reex_audio_q64_linear.h"
#include "reex/ggml-reex-precise-trig.h"
#include "reex/ggml-reex-softmax-f32.h"
#include "reex/ggml-reex-layer-norm-f32.h"

static bool glmasr_sage_audio_enabled() {
    const char * value = std::getenv("LLAMA_REEX_SAGE_AUDIO");
    if (!value || !*value || !std::strcmp(value, "0") || !std::strcmp(value, "off") || !std::strcmp(value, "false")) {
        return false;
    }
    if (std::strcmp(value, "1") && std::strcmp(value, "on") && std::strcmp(value, "true")) {
        throw std::runtime_error("invalid LLAMA_REEX_SAGE_AUDIO value");
    }
#ifdef REEX_SAGE_A8W8
    return true;
#else
    throw std::runtime_error("LLAMA_REEX_SAGE_AUDIO requires REEX_SAGE_A8W8");
#endif
}

static void glmasr_check_sage_placement(ggml_cgraph * graph, int n_layer) {
    int qk = 0, pv = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto * node = ggml_graph_node(graph, i);
        if (node->op != GGML_OP_MUL_MAT) {
            continue;
        }
        const int tag = node->op_params[1];
        if (tag != REEX_SAGE_MM_QK && tag != REEX_SAGE_MM_PV) {
            continue;
        }
        if (!node->buffer || std::strncmp(ggml_backend_buffer_name(node->buffer), "CUDA", 4) != 0) {
            throw std::runtime_error("GLM-ASR-Nano Sage audio requires CUDA QK and PV");
        }
        qk += tag == REEX_SAGE_MM_QK;
        pv += tag == REEX_SAGE_MM_PV;
    }
    if (qk != n_layer || pv != n_layer) {
        throw std::runtime_error("GLM-ASR-Nano Sage audio QK/PV coverage incomplete");
    }
}

void reex_glmasr_nano_set_inputs(ggml_cgraph * graph, const mtmd_hparams & hparams) {
    if (glmasr_sage_audio_enabled()) {
        glmasr_check_sage_placement(graph, hparams.n_layer);
    }
    ggml_tensor * input = ggml_graph_get_tensor(graph, "glmasr_inv_freq");
    const int rotary_dimensions = hparams.n_embd_head / 2;
    if (input == nullptr || input->type != GGML_TYPE_F32 || !(input->flags & GGML_TENSOR_FLAG_INPUT) ||
            ggml_nelements(input) != rotary_dimensions / 2) {
        throw std::runtime_error("GLM-ASR-Nano inverse-frequency input shape mismatch");
    }
    std::vector<float> values(rotary_dimensions / 2);
    for (size_t index = 0; index < values.size(); ++index) {
        // Preserve the source's separate F32 power and reciprocal rounding.
        const float exponent = static_cast<float>(2 * index) / static_cast<float>(rotary_dimensions);
        const float power = std::pow(hparams.rope_theta, exponent);
        values[index] = 1.0f / power;
    }
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
}

ggml_tensor * reex_glmasr_nano_graph::f32(ggml_tensor * tensor) const {
    return tensor->type == GGML_TYPE_F32 ? tensor : ggml_cast(ctx0, tensor, GGML_TYPE_F32);
}

ggml_tensor * reex_glmasr_nano_graph::round_bf16(ggml_tensor * tensor) const {
    return ggml_cast(ctx0, ggml_cast(ctx0, tensor, GGML_TYPE_BF16), GGML_TYPE_F32);
}

ggml_tensor * reex_glmasr_nano_graph::linear(
        ggml_tensor * input, ggml_tensor * weight, ggml_tensor * bias) const {
    ggml_tensor * result = reex_audio_q64_mul_mat(ctx0, weight, input);
    if (bias != nullptr) {
        result = ggml_add(ctx0, result, f32(bias));
    }
    return round_bf16(result);
}

ggml_tensor * reex_glmasr_nano_graph::layer_norm(
        ggml_tensor * input, ggml_tensor * weight, ggml_tensor * bias, int trace_layer) const {
    ggml_tensor * result = ggml_norm(ctx0, input, eps);
    if (trace_layer >= 0) {
        cb(result, "glmasr_ffn_norm_baseline_raw", trace_layer);
    }
    result = ggml_mul(ctx0, result, f32(weight));
    if (trace_layer >= 0) {
        cb(result, "glmasr_ffn_norm_baseline_weighted", trace_layer);
    }
    result = ggml_add(ctx0, result, f32(bias));
#ifdef GGML_REEX_LUT
    result = ggml_reex_mark_layer_norm_f32_lut(result);
#else
    result = ggml_reex_mark_layer_norm_f32(result);
#endif
    if (trace_layer >= 0) {
        cb(result, "glmasr_ffn_norm_affine", trace_layer);
    }
    return round_bf16(result);
}

ggml_tensor * reex_glmasr_nano_graph::conv1d(
        ggml_tensor * input, ggml_tensor * weight, ggml_tensor * bias, int stride) const {
    // BF16 is the left weight operand; F32 im2col avoids the CPU's unsupported BF16 right operand.
    ggml_tensor * columns = ggml_im2col(
        ctx0, weight, input, stride, 0, 1, 0, 1, 0, false, GGML_TYPE_F32);
    const int64_t channels_kernel = weight->ne[0] * weight->ne[1];
    const int64_t frames = columns->ne[1];
    columns = ggml_reshape_2d(ctx0, columns, channels_kernel, frames);
    ggml_tensor * kernel = ggml_reshape_2d(ctx0, weight, channels_kernel, weight->ne[2]);
    ggml_tensor * result = ggml_mul_mat(ctx0, kernel, columns);
    // HF cuDNN materializes BF16 convolution output before its separate BF16 bias addition.
    result = round_bf16(result);
    result = ggml_add(ctx0, result, f32(bias));
    return round_bf16(result);
}

ggml_tensor * reex_glmasr_nano_graph::rotary(
        ggml_tensor * input, ggml_tensor * cosine, ggml_tensor * sine) const {
    const int64_t rotary_dimensions = d_head / 2;
    const int64_t half = rotary_dimensions / 2;
    auto slice = [&](int64_t offset, int64_t width) {
        return ggml_cont(ctx0, ggml_view_3d(ctx0, input, width, input->ne[1], input->ne[2],
                                          input->nb[1], input->nb[2], offset * input->nb[0]));
    };
    ggml_tensor * first = slice(0, half);
    ggml_tensor * second = slice(half, half);
    ggml_tensor * tail = slice(rotary_dimensions, d_head - rotary_dimensions);
    // HF rounds cos/sin and both products before the split-half addition.
    ggml_tensor * rotated_first = round_bf16(ggml_sub(
        ctx0, round_bf16(ggml_mul(ctx0, first, cosine)), round_bf16(ggml_mul(ctx0, second, sine))));
    ggml_tensor * rotated_second = round_bf16(ggml_add(
        ctx0, round_bf16(ggml_mul(ctx0, second, cosine)), round_bf16(ggml_mul(ctx0, first, sine))));
    ggml_tensor * rotated = ggml_concat(ctx0, rotated_first, rotated_second, 0);
    return ggml_concat(ctx0, rotated, tail, 0);
}

ggml_tensor * reex_glmasr_nano_graph::attention(
        ggml_tensor * input, const mtmd_layer & layer,
        ggml_tensor * cosine, ggml_tensor * sine, int index) const {
    const int64_t frames = input->ne[1];
    ggml_tensor * query = linear(input, layer.q_w, layer.q_b);
    ggml_tensor * key = linear(input, layer.k_w, nullptr);
    ggml_tensor * value = linear(input, layer.v_w, layer.v_b);
    cb(query, "glmasr_q_linear", index);
    cb(key, "glmasr_k_linear", index);
    cb(value, "glmasr_v_linear", index);

    query = ggml_reshape_3d(ctx0, query, d_head, n_head, frames);
    key = ggml_reshape_3d(ctx0, key, d_head, n_head_kv, frames);
    value = ggml_reshape_3d(ctx0, value, d_head, n_head_kv, frames);
    query = rotary(query, cosine, sine);
    key = rotary(key, cosine, sine);
    cb(query, "glmasr_q_rope", index);
    cb(key, "glmasr_k_rope", index);

    query = ggml_permute(ctx0, query, 0, 2, 1, 3);
    key = ggml_permute(ctx0, key, 0, 2, 1, 3);
    key = ggml_cast(ctx0, key, GGML_TYPE_BF16);
    ggml_tensor * scores = ggml_mul_mat(ctx0, key, query);
    const bool sage = glmasr_sage_audio_enabled();
    if (sage) {
        // Keep the HF scale after the BF16 QK round. No cache epoch for independent windows.
        reex_sage_write_mm_tag(scores, REEX_SAGE_MM_QK, 1.0f);
        reex_sage_stamp_meta(scores, REEX_SAGE_V_UNSET, index, false);
    }
    scores = round_bf16(scores);
    cb(scores, "glmasr_attn_qk", index);
    scores = round_bf16(ggml_scale(ctx0, scores, kq_scale));
    cb(scores, "glmasr_attn_scores", index);
    // HF attends to the full padded window; input_features_mask only selects final projector rows.
#ifdef GGML_REEX_LUT
    ggml_tensor * probabilities = ggml_reex_soft_max_f32_lut(ctx0, scores);
#else
    ggml_tensor * probabilities = ggml_reex_soft_max_f32(ctx0, scores);
#endif
    cb(probabilities, "glmasr_attn_probs_f32", index);
    probabilities = round_bf16(probabilities);
    cb(probabilities, "glmasr_attn_probs", index);

    value = ggml_cont(ctx0, ggml_permute(ctx0, value, 1, 2, 0, 3));
    value = ggml_cast(ctx0, value, GGML_TYPE_BF16);
    ggml_tensor * result = ggml_mul_mat(ctx0, value, probabilities);
    if (sage) {
        reex_sage_write_mm_tag(result, REEX_SAGE_MM_PV, 1.0f);
        reex_sage_stamp_meta(result, REEX_SAGE_V_TRANS, index, false);
    }
    result = round_bf16(result);
    result = ggml_permute(ctx0, result, 0, 2, 1, 3);
    result = ggml_cont_2d(ctx0, result, n_embd, frames);
    cb(result, "glmasr_attn_values", index);
    result = linear(result, layer.o_w, layer.o_b);
    cb(result, "glmasr_attn_o", index);
    return result;
}

ggml_cgraph * reex_glmasr_nano_graph::build() {
    const int64_t frames = img.nx();
    const int64_t encoder_frames = (frames + 1) / 2;
    if (n_batch != 1 || img.ny() != hparams.n_mel_bins || frames <= 0 ||
            encoder_frames > hparams.audio_max_pos_emb || hparams.proj_stack_factor <= 0 ||
            encoder_frames % hparams.proj_stack_factor != 0) {
        throw std::runtime_error("GLM-ASR-Nano graph requires one full mel window with stack-aligned encoder frames");
    }
    if (flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED) {
        throw std::runtime_error("GLM-ASR-Nano M2 graph requires FlashAttention disabled");
    }

    ggml_tensor * input = round_bf16(build_inp_raw(1));
    cb(input, "glmasr_input_mel", -1);
    ggml_tensor * current = conv1d(input, model.conv1d_1_w, model.conv1d_1_b, 1);
    cb(current, "glmasr_conv1", -1);
    current = round_bf16(ggml_gelu_erf(ctx0, current));
    cb(current, "glmasr_conv1_gelu", -1);
    current = ggml_cont(ctx0, ggml_transpose(ctx0, current));
    current = conv1d(current, model.conv1d_2_w, model.conv1d_2_b, 2);
    cb(current, "glmasr_conv2", -1);
    current = round_bf16(ggml_gelu_erf(ctx0, current));
    cb(current, "glmasr_conv2_gelu", -1);

    const int64_t rotary_half = d_head / 4;
    ggml_tensor * inverse_frequency = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, rotary_half);
    ggml_set_name(inverse_frequency, "glmasr_inv_freq");
    ggml_set_input(inverse_frequency);
    inverse_frequency = ggml_reshape_2d(ctx0, inverse_frequency, 1, rotary_half);
    ggml_tensor * positions = ggml_arange(ctx0, 0.0f, static_cast<float>(encoder_frames), 1.0f);
    positions = ggml_reshape_2d(ctx0, positions, 1, encoder_frames);
    ggml_tensor * frequencies = ggml_mul_mat(ctx0, inverse_frequency, positions);
    ggml_prec_set_acc(frequencies, GGML_PREC_F32);
#ifdef GGML_REEX_LUT
    ggml_tensor * cosine = round_bf16(ggml_cos(ctx0, frequencies));
    ggml_tensor * sine = round_bf16(ggml_sin(ctx0, frequencies));
#else
    ggml_tensor * cosine = round_bf16(ggml_reex_cos_precise(ctx0, frequencies));
    ggml_tensor * sine = round_bf16(ggml_reex_sin_precise(ctx0, frequencies));
#endif
    cosine = ggml_reshape_3d(ctx0, cosine, rotary_half, 1, encoder_frames);
    sine = ggml_reshape_3d(ctx0, sine, rotary_half, 1, encoder_frames);
    cb(cosine, "glmasr_rope_cos", -1);
    cb(sine, "glmasr_rope_sin", -1);
    for (int index = 0; index < n_layer; ++index) {
        const auto & layer = model.layers[index];
        ggml_tensor * normalized = layer_norm(current, layer.ln_1_w, layer.ln_1_b);
        cb(normalized, "glmasr_attn_norm", index);
        ggml_tensor * attended = attention(normalized, layer, cosine, sine, index);
        current = round_bf16(ggml_add(ctx0, current, attended));
        cb(current, "glmasr_attn_residual", index);
        normalized = layer_norm(current, layer.ln_2_w, layer.ln_2_b, index);
        cb(normalized, "glmasr_ffn_norm", index);
        ggml_tensor * feedforward = linear(normalized, layer.ff_up_w, layer.ff_up_b);
        cb(feedforward, "glmasr_ffn_up", index);
        feedforward = round_bf16(ggml_gelu_erf(ctx0, feedforward));
        cb(feedforward, "glmasr_ffn_gelu", index);
        feedforward = linear(feedforward, layer.ff_down_w, layer.ff_down_b);
        cb(feedforward, "glmasr_ffn_down", index);
        current = round_bf16(ggml_add(ctx0, current, feedforward));
        cb(current, "glmasr_encoder_layer", index);
    }

    current = layer_norm(current, model.post_ln_w, model.post_ln_b);
    cb(current, "glmasr_encoder_norm", -1);
    current = ggml_reshape_2d(ctx0, current, n_embd * hparams.proj_stack_factor,
                            encoder_frames / hparams.proj_stack_factor);
    cb(current, "glmasr_stacked", -1);
    current = linear(current, model.mm_1_w, model.mm_1_b);
    cb(current, "glmasr_projector_linear1", -1);
    current = round_bf16(ggml_gelu_erf(ctx0, current));
    cb(current, "glmasr_projector_gelu", -1);
    current = linear(current, model.mm_2_w, model.mm_2_b);
    cb(current, "projected", -1);
    ggml_build_forward_expand(gf, current);
    return gf;
}

#endif
