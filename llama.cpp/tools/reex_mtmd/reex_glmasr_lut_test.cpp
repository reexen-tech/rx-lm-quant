#include "ggml.h"
#include "ggml-backend.h"
#include "reex/ggml-reex-layer-norm-f32.h"
#include "reex/ggml-reex-precise-trig.h"
#include "reex/ggml-reex-softmax-f32.h"
#include "../../vendor/nlohmann/json.hpp"

#ifdef GGML_CUDA
#include "ggml-cuda.h"
#endif
#ifdef GGML_REEX_LUT
#include "reex/reex_div.h"
#include "reex/reex_lut.h"
#include "reex/reex_lut_direct.h"
#include "reex/reex_lut_normalized.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::ordered_json;

namespace {

constexpr int32_t lut_policy = 0x4c555431;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

uint32_t bits(float value) {
    uint32_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

float f32(uint32_t value) {
    float result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

float add(float left, float right) {
    volatile float result = left + right;
    return result;
}

float subtract(float left, float right) {
    volatile float result = left - right;
    return result;
}

float bf16_roundtrip(float value) {
    const uint32_t raw = bits(value);
    if ((raw & 0x7f800000U) == 0x7f800000U && (raw & 0x007fffffU)) {
        return f32((raw | 0x00400000U) & 0xffff0000U);
    }
    return f32((raw + 0x7fffU + ((raw >> 16) & 1U)) & 0xffff0000U);
}

bool same(float left, float right) {
    return (std::isnan(left) && std::isnan(right)) || bits(left) == bits(right);
}

void save(const fs::path & path, const std::vector<float> & values) {
    require(!fs::exists(path), "refusing to overwrite " + path.string());
    std::ofstream stream(path, std::ios::binary);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
}

json compare(const std::vector<float> & actual, const std::vector<float> & reference) {
    require(actual.size() == reference.size(), "comparison shape differs");
    uint64_t different = 0;
    uint64_t finite = 0;
    uint64_t nan = 0;
    uint64_t class_mismatch = 0;
    double maximum = 0.0;
    long double error2 = 0.0;
    long double reference2 = 0.0;
    json first = nullptr;
    for (size_t index = 0; index < actual.size(); ++index) {
        if (!same(actual[index], reference[index])) {
            ++different;
            if (first.is_null()) {
                first = {{"index", index}, {"actual_bits", bits(actual[index])},
                    {"reference_bits", bits(reference[index])}};
            }
        }
        if (std::isnan(actual[index])) {
            ++nan;
        }
        if (std::isfinite(actual[index]) && std::isfinite(reference[index])) {
            ++finite;
            const long double delta = static_cast<long double>(actual[index]) - reference[index];
            maximum = std::max(maximum, static_cast<double>(std::fabs(delta)));
            error2 += delta * delta;
            reference2 += static_cast<long double>(reference[index]) * reference[index];
        } else if (std::fpclassify(actual[index]) != std::fpclassify(reference[index])) {
            ++class_mismatch;
        }
    }
    return {{"values", actual.size()}, {"different_bits_or_nan_class", different},
        {"finite_pairs", finite}, {"actual_nan", nan}, {"class_mismatches", class_mismatch},
        {"max_absolute", maximum}, {"relative_l2", reference2 > 0.0L ?
            json(static_cast<double>(std::sqrt(error2 / reference2))) : json(nullptr)}, {"first_difference", first},
        {"nan_payloads_not_compared", true}, {"numeric_threshold_applied", false}};
}

float selected_exp(float value) {
#ifdef GGML_REEX_LUT
    return ggml_exp_lut_mixed_fp16_f32_REEX(value);
#else
    return std::exp(value);
#endif
}

float selected_div(float numerator, float denominator) {
#ifdef GGML_REEX_LUT
    return ggml_div_lut_f32_REEX(numerator, denominator);
#else
    return numerator / denominator;
#endif
}

float selected_rsqrt(float value) {
#ifdef GGML_REEX_LUT
    return ggml_rsqrt_lut_mixed_fp16_f32_REEX(value);
#else
    return 1.0f / std::sqrt(value);
#endif
}

std::vector<float> softmax_arithmetic_model(const std::vector<float> & input, int width) {
    int padded = 1;
    while (padded < width) {
        padded *= 2;
    }
    const int lanes = std::min(32, padded);
    const int iterations = padded / lanes;
    std::vector<float> result(input.size());
    // This models the public per-lane/XOR order; SFU primitives are shared CPU
    // production interfaces, so this is cross-backend parity, not an independent SFU oracle.
    for (size_t row = 0; row < input.size() / width; ++row) {
        std::vector<float> maxima(lanes, -INFINITY);
        for (int lane = 0; lane < lanes; ++lane) {
            for (int iteration = 0; iteration < iterations; ++iteration) {
                const int column = lane + iteration * lanes;
                const float value = column < width ? input[row * width + column] : -INFINITY;
                maxima[lane] = maxima[lane] > value ? maxima[lane] : value;
            }
        }
        for (int offset = lanes / 2; offset > 0; offset /= 2) {
            const auto previous = maxima;
            for (int lane = 0; lane < lanes; ++lane) {
                const float other = previous[lane ^ offset];
                maxima[lane] = previous[lane] < other ? other : previous[lane];
            }
        }
        std::vector<float> exponentials(padded);
        std::vector<float> totals(lanes, 0.0f);
        for (int lane = 0; lane < lanes; ++lane) {
            for (int iteration = 0; iteration < iterations; ++iteration) {
                const int column = lane + iteration * lanes;
                const float value = column < width ? input[row * width + column] : -INFINITY;
                exponentials[column] = selected_exp(subtract(value, maxima[lane]));
                totals[lane] = add(totals[lane], exponentials[column]);
            }
        }
        for (int offset = lanes / 2; offset > 0; offset /= 2) {
            const auto previous = totals;
            for (int lane = 0; lane < lanes; ++lane) {
                totals[lane] = add(previous[lane], previous[lane ^ offset]);
            }
        }
        for (int column = 0; column < width; ++column) {
            result[row * width + column] = totals[column % lanes] == 0.0f ? NAN :
                selected_div(exponentials[column], totals[column % lanes]);
        }
    }
    return result;
}

std::vector<float> softmax_high_precision(const std::vector<float> & input, int width) {
    std::vector<float> result(input.size());
    for (size_t row = 0; row < input.size() / width; ++row) {
        long double maximum = -INFINITY;
        for (int column = 0; column < width; ++column) {
            maximum = std::max(maximum, static_cast<long double>(input[row * width + column]));
        }
        long double total = 0.0L;
        for (int column = 0; column < width; ++column) {
            total += std::exp(static_cast<long double>(input[row * width + column]) - maximum);
        }
        for (int column = 0; column < width; ++column) {
            result[row * width + column] = static_cast<float>(
                std::exp(static_cast<long double>(input[row * width + column]) - maximum) / total);
        }
    }
    return result;
}

struct fixture {
    ggml_context * context = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_backend_t backend;
    explicit fixture(ggml_backend_t selected) : backend(selected) {
        context = ggml_init({8 * 1024 * 1024, nullptr, true});
        require(context != nullptr, "test graph context unavailable");
    }
    ~fixture() {
        if (buffer) { ggml_backend_buffer_free(buffer); }
        ggml_free(context);
    }
    void allocate(const std::vector<ggml_tensor *> & outputs) {
        auto * graph = ggml_new_graph(context);
        for (auto * tensor : outputs) {
            ggml_set_output(tensor);
            ggml_build_forward_expand(graph, tensor);
        }
        for (int index = 0; index < ggml_graph_n_nodes(graph); ++index) {
            require(ggml_backend_supports_op(backend, ggml_graph_node(graph, index)), "CUDA does not support a test node");
        }
        buffer = ggml_backend_alloc_ctx_tensors(context, backend);
        require(buffer != nullptr, "CUDA tensor allocation failed");
    }
    void compute(const std::vector<ggml_tensor *> & outputs) {
        auto * graph = ggml_new_graph(context);
        for (auto * tensor : outputs) { ggml_build_forward_expand(graph, tensor); }
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "CUDA graph execution failed");
        ggml_backend_synchronize(backend);
    }
};

std::vector<float> read(ggml_tensor * tensor) {
    std::vector<float> result(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, result.data(), 0, result.size() * sizeof(float));
    return result;
}

ggml_tensor * roundtrip(ggml_context * context, ggml_tensor * tensor) {
    return ggml_cast(context, ggml_cast(context, tensor, GGML_TYPE_BF16), GGML_TYPE_F32);
}

json roundtrip_check(const std::vector<float> & original, const std::vector<float> & actual) {
    std::vector<float> reference;
    for (float value : original) { reference.push_back(bf16_roundtrip(value)); }
    return compare(actual, reference);
}

json softmax_case(ggml_backend_t backend, const fs::path & output, int width) {
    fixture test(backend);
    constexpr int rows = 5;
    std::vector<float> values(rows * width);
    for (int column = 0; column < width; ++column) {
        values[column] = 0.0f;
        values[width + column] = float((column * 17 + 3) % 53 - 26) * 0.125f;
        values[2 * width + column] = column % 3 == 0 && column + 1 < width ? -INFINITY : float(column % 9) * 0.25f;
        values[3 * width + column] = -INFINITY;
        values[4 * width + column] = column % 2 ? -1000.0f : 1000.0f;
    }
    auto * input = ggml_new_tensor_2d(test.context, GGML_TYPE_F32, width, rows);
    auto * precise = ggml_reex_soft_max_f32(test.context, input);
    auto * product = ggml_reex_soft_max_f32(test.context, input);
#ifdef GGML_REEX_LUT
    product->op_params[4] = lut_policy;
#endif
    auto * stored = roundtrip(test.context, product);
    auto * precise_stored = roundtrip(test.context, precise);
    bool guards = ggml_reex_is_softmax_f32(product) && ggml_reex_is_softmax_f32(precise);
    ggml_tensor changed = *product;
    changed.src[1] = input;
    guards = guards && !ggml_reex_is_softmax_f32(&changed);
    changed = *product; changed.src[2] = input;
    guards = guards && !ggml_reex_is_softmax_f32(&changed);
    changed = *product; changed.type = GGML_TYPE_F16;
    guards = guards && !ggml_reex_is_softmax_f32(&changed);
    changed = *product; changed.op_params[4] = 123456;
    const bool unknown_policy_classifier_excluded = !ggml_reex_is_softmax_f32(&changed);
    guards = guards && ggml_reex_has_softmax_f32_marker(&changed);
    const std::vector<ggml_tensor *> outputs {precise, product, stored, precise_stored};
    test.allocate(outputs);
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    test.compute(outputs);
    const auto actual = read(product);
    const auto retained = read(precise);
    const auto model = softmax_arithmetic_model(values, width);
    const auto model_comparison = compare(actual, model);
    const auto retained_comparison = compare(actual, retained);
    const auto stored_comparison = roundtrip_check(actual, read(stored));
    const auto precise_stored_comparison = roundtrip_check(retained, read(precise_stored));
    bool exact_model_required = false;
#if defined(GGML_REEX_LUT) && !defined(GGML_REEX_LUT_NATIVE_EXP)
    exact_model_required = true;
#endif
    bool passed = guards && unknown_policy_classifier_excluded &&
        stored_comparison.at("different_bits_or_nan_class") == 0 &&
        precise_stored_comparison.at("different_bits_or_nan_class") == 0;
    if (exact_model_required) { passed = passed && model_comparison.at("different_bits_or_nan_class") == 0; }
#ifndef GGML_REEX_LUT
    passed = passed && retained_comparison.at("different_bits_or_nan_class") == 0;
#endif
    const auto directory = output / ("softmax-" + std::to_string(width));
    fs::create_directory(directory);
    save(directory / "input.f32", values); save(directory / "product.f32", actual);
    save(directory / "retained-precise.f32", retained); save(directory / "product-bf16.f32", read(stored));
    save(directory / "retained-precise-bf16.f32", read(precise_stored)); save(directory / "cpu-arithmetic.f32", model);
    save(directory / "high-precision.f32", softmax_high_precision(values, width));
    return {{"operator", "audio_softmax"}, {"columns", width}, {"rows", rows}, {"passed", passed},
        {"marker_mask_sinks_type_guards", guards},
        {"unknown_policy_classifier_excluded", unknown_policy_classifier_excluded},
        {"classification_is_not_runtime_rejection", true},
        {"cross_backend_model_exact_required", exact_model_required}, {"cross_backend_model", model_comparison},
        {"versus_retained_precise", retained_comparison}, {"bf16_store", stored_comparison},
        {"retained_precise_bf16_store", precise_stored_comparison},
        {"versus_high_precision", compare(actual, softmax_high_precision(values, width))},
        {"product_marker_requested", product->op_params[4] == lut_policy},
        {"independent_SFU_algorithm_oracle", false}, {"all_negative_infinity_row_retained", true}};
}

json layer_norm_case(ggml_backend_t backend, const fs::path & output, int width, float epsilon) {
    fixture test(backend);
    constexpr int rows = 3;
    std::vector<float> values(rows * width);
    std::vector<float> gamma(width, 1.0f), beta(width, 0.0f);
    for (int row = 0; row < rows; ++row) {
        const float amplitude = std::ldexp(1.0f, row - 1);
        for (int column = 0; column < width; ++column) { values[row * width + column] = column % 4 < 2 ? -amplitude : amplitude; }
    }
    auto * input = ggml_new_tensor_2d(test.context, GGML_TYPE_F32, width, rows);
    auto * scale = ggml_new_tensor_1d(test.context, GGML_TYPE_F32, width);
    auto * bias = ggml_new_tensor_1d(test.context, GGML_TYPE_F32, width);
    auto * precise = ggml_reex_layer_norm_f32(test.context, input, scale, bias, epsilon);
    auto * product = ggml_reex_layer_norm_f32(test.context, input, scale, bias, epsilon);
#ifdef GGML_REEX_LUT
    product->op_params[4] = lut_policy;
#endif
    auto * stored = roundtrip(test.context, product);
    auto * precise_stored = roundtrip(test.context, precise);
    bool guards = ggml_reex_is_layer_norm_f32(product) && ggml_reex_is_layer_norm_f32(precise);
    ggml_tensor changed = *product; changed.src[2] = nullptr;
    guards = guards && !ggml_reex_is_layer_norm_f32(&changed);
    changed = *product; changed.type = GGML_TYPE_F16;
    guards = guards && !ggml_reex_is_layer_norm_f32(&changed);
    changed = *product; changed.op_params[4] = 123456;
    const bool unknown_policy_classifier_excluded = !ggml_reex_is_layer_norm_f32(&changed);
    guards = guards && ggml_reex_has_layer_norm_f32_marker(&changed);
    const std::vector<ggml_tensor *> outputs {precise, product, stored, precise_stored};
    test.allocate(outputs);
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    ggml_backend_tensor_set(scale, gamma.data(), 0, gamma.size() * sizeof(float));
    ggml_backend_tensor_set(bias, beta.data(), 0, beta.size() * sizeof(float));
    test.compute(outputs);
    const auto actual = read(product);
    const auto retained = read(precise);
    std::vector<float> analytic(values.size()), high_precision(values.size());
    for (int row = 0; row < rows; ++row) {
        const float amplitude = std::ldexp(1.0f, row - 1);
        const float inverse = selected_rsqrt(add(amplitude * amplitude, epsilon));
        const long double reference_inverse = 1.0L / std::sqrt(static_cast<long double>(amplitude) * amplitude + epsilon);
        for (int column = 0; column < width; ++column) {
            analytic[row * width + column] = inverse * values[row * width + column];
            high_precision[row * width + column] = static_cast<float>(reference_inverse * values[row * width + column]);
        }
    }
    const auto analytic_comparison = compare(actual, analytic);
    const auto retained_comparison = compare(actual, retained);
    const auto stored_comparison = roundtrip_check(actual, read(stored));
    const auto precise_stored_comparison = roundtrip_check(retained, read(precise_stored));
    bool exact_analytic_required = false;
#if defined(GGML_REEX_LUT) && !defined(GGML_REEX_LUT_NATIVE_RSQRT) && defined(GGML_REEX_LUT_DIV_HIGH_PRECISION)
    exact_analytic_required = width <= 8;
#endif
    bool passed = guards && unknown_policy_classifier_excluded &&
        stored_comparison.at("different_bits_or_nan_class") == 0 &&
        precise_stored_comparison.at("different_bits_or_nan_class") == 0;
    if (exact_analytic_required) { passed = passed && analytic_comparison.at("different_bits_or_nan_class") == 0; }
#ifndef GGML_REEX_LUT
    passed = passed && retained_comparison.at("different_bits_or_nan_class") == 0;
#endif
    const auto directory = output / ("layer-norm-" + std::to_string(width));
    fs::create_directory(directory);
    save(directory / "input.f32", values); save(directory / "gamma.f32", gamma); save(directory / "beta.f32", beta);
    save(directory / "product.f32", actual); save(directory / "retained-precise.f32", retained);
    save(directory / "product-bf16.f32", read(stored)); save(directory / "retained-precise-bf16.f32", read(precise_stored));
    save(directory / "analytic-shared-rsqrt.f32", analytic); save(directory / "high-precision.f32", high_precision);
    return {{"operator", "audio_layer_norm"}, {"columns", width}, {"rows", rows}, {"epsilon", epsilon},
        {"passed", passed}, {"marker_type_dependency_guards", guards},
        {"unknown_policy_classifier_excluded", unknown_policy_classifier_excluded},
        {"classification_is_not_runtime_rejection", true},
        {"analytic_exact_required", exact_analytic_required}, {"analytic_mean", 0.0f},
        {"analytic_variances", {0.25f, 1.0f, 4.0f}}, {"analytic_shared_rsqrt", analytic_comparison},
        {"versus_retained_precise", retained_comparison}, {"bf16_store", stored_comparison},
        {"retained_precise_bf16_store", precise_stored_comparison},
        {"versus_high_precision", compare(actual, high_precision)}, {"wide_statistics_exact_oracle", false},
        {"product_marker_requested", product->op_params[4] == lut_policy},
        {"independent_SFU_algorithm_oracle", false}};
}

json existing_text_case(ggml_backend_t backend, const fs::path & output, const std::string & kind) {
    fixture test(backend);
    const bool rope = kind == "rope";
    const bool rms = kind == "rmsnorm";
    const bool gated = kind == "swiglu";
    const bool trig = kind == "sin" || kind == "cos";
    const int width = rope ? 8 : rms ? 1280 : 65;
    const int rows = rope || rms ? 3 : 1;
    std::vector<float> values(width * rows), up_values(width * rows, 0.0f);
    const std::vector<int32_t> positions {0, 1, 17};
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < width; ++column) {
            values[row * width + column] = rope ? (column % 2 ? 0.0f : 1.0f) :
                rms ? (column % 2 ? -std::ldexp(1.0f, row - 1) : std::ldexp(1.0f, row - 1)) :
                static_cast<float>(column - 32) * 0.25f;
            up_values[row * width + column] = static_cast<float>((column % 9) - 4) * 0.125f;
        }
    }
    auto * input = rope ? ggml_new_tensor_3d(test.context, GGML_TYPE_F32, width, 1, rows) :
        ggml_new_tensor_2d(test.context, GGML_TYPE_F32, width, rows);
    ggml_tensor * secondary = nullptr;
    ggml_tensor * position_input = nullptr;
    ggml_tensor * actual_node = nullptr;
    ggml_tensor * precise = nullptr;
    if (kind == "sin") {
        actual_node = ggml_sin(test.context, input);
        precise = ggml_reex_sin_precise(test.context, input);
    } else if (kind == "cos") {
        actual_node = ggml_cos(test.context, input);
        precise = ggml_reex_cos_precise(test.context, input);
    } else if (kind == "silu") {
        actual_node = ggml_silu(test.context, input);
    } else if (gated) {
        secondary = ggml_new_tensor_2d(test.context, GGML_TYPE_F32, width, rows);
        actual_node = ggml_swiglu_split(test.context, input, secondary);
    } else if (rms) {
        actual_node = ggml_rms_norm(test.context, input, 0.125f);
    } else if (rope) {
        position_input = ggml_new_tensor_1d(test.context, GGML_TYPE_I32, rows);
        actual_node = ggml_rope_ext(test.context, input, position_input, nullptr,
            width, GGML_ROPE_TYPE_NORMAL, 32, 16.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    } else {
        require(false, "unsupported existing text test");
    }
    auto * stored = roundtrip(test.context, actual_node);
    std::vector<ggml_tensor *> outputs {actual_node, stored};
    if (precise) { outputs.push_back(precise); }
    test.allocate(outputs);
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    if (secondary) { ggml_backend_tensor_set(secondary, up_values.data(), 0, up_values.size() * sizeof(float)); }
    if (position_input) { ggml_backend_tensor_set(position_input, positions.data(), 0, positions.size() * sizeof(int32_t)); }
    test.compute(outputs);
    const auto actual = read(actual_node);
    std::vector<float> model(values.size()), high_precision(values.size());
    bool exact_model_required = false;
#ifdef GGML_REEX_LUT
    exact_model_required = true;
#endif
#ifdef GGML_REEX_LUT_NATIVE_SIN_COS
    if (trig || rope) { exact_model_required = false; }
#endif
#ifdef GGML_REEX_LUT_NATIVE_LOG
    if (rope) { exact_model_required = false; }
#endif
#ifdef GGML_REEX_LUT_NATIVE_EXP
    if (rope) { exact_model_required = false; }
#ifndef GGML_REEX_LUT_SFU_TANH
    if (kind == "silu" || gated) { exact_model_required = false; }
#endif
#endif
#ifdef GGML_REEX_LUT_NATIVE_RSQRT
    if (rms) { exact_model_required = false; }
#endif
    for (size_t index = 0; index < values.size(); ++index) {
        const float value = values[index];
        if (kind == "sin" || kind == "cos") {
#ifdef GGML_REEX_LUT
            model[index] = kind == "sin" ? ggml_sin_lut_mixed_fp16_f32_REEX(value) : ggml_cos_lut_mixed_fp16_f32_REEX(value);
#else
            model[index] = kind == "sin" ? std::sin(value) : std::cos(value);
#endif
            high_precision[index] = static_cast<float>(kind == "sin" ? std::sin(static_cast<long double>(value)) : std::cos(static_cast<long double>(value)));
        } else if (kind == "silu" || gated) {
#ifdef GGML_REEX_LUT
            model[index] = ggml_silu_lut_mixed_fp16_f32_REEX(value);
#else
            model[index] = value / (1.0f + std::exp(-value));
#endif
            long double reference = static_cast<long double>(value) / (1.0L + std::exp(-static_cast<long double>(value)));
            if (gated) {
                model[index] *= up_values[index];
                reference *= up_values[index];
            }
            high_precision[index] = static_cast<float>(reference);
        } else if (rms) {
            const float mean = selected_div(static_cast<float>(width) * value * value, static_cast<float>(width));
            model[index] = value * selected_rsqrt(add(mean, 0.125f));
            high_precision[index] = static_cast<float>(static_cast<long double>(value) /
                std::sqrt(static_cast<long double>(value) * value + 0.125L));
        } else {
            const int pair = static_cast<int>(index % width) / 2;
            const int row = static_cast<int>(index / width);
            const float theta_scale = std::pow(16.0f, -2.0f / width);
            float frequency;
#ifdef GGML_REEX_LUT
            frequency = ggml_exp_lut_mixed_fp16_f32_REEX(static_cast<float>(pair) * ggml_log_lut_mixed_fp16_f32_REEX(theta_scale));
#else
            frequency = std::pow(theta_scale, static_cast<float>(pair));
#endif
            const float angle = static_cast<float>(positions[row]) * frequency;
#ifdef GGML_REEX_LUT
            model[index] = index % 2 ? ggml_sin_lut_mixed_fp16_f32_REEX(angle) : ggml_cos_lut_mixed_fp16_f32_REEX(angle);
#else
            model[index] = index % 2 ? std::sin(angle) : std::cos(angle);
#endif
            const long double reference_angle = static_cast<long double>(positions[row]) * std::pow(16.0L, -2.0L * pair / width);
            high_precision[index] = static_cast<float>(index % 2 ? std::sin(reference_angle) : std::cos(reference_angle));
        }
    }
    const auto model_comparison = compare(actual, model);
    const auto stored_comparison = roundtrip_check(actual, read(stored));
    const bool passed = stored_comparison.at("different_bits_or_nan_class") == 0 &&
        (!exact_model_required || model_comparison.at("different_bits_or_nan_class") == 0);
    const auto directory = output / ("existing-text-" + kind);
    fs::create_directory(directory);
    save(directory / "input.f32", values); save(directory / "product.f32", actual);
    save(directory / "product-bf16.f32", read(stored)); save(directory / "cpu-arithmetic.f32", model);
    save(directory / "high-precision.f32", high_precision);
    if (secondary) { save(directory / "up.f32", up_values); }
    if (position_input) {
        std::ofstream stream(directory / "positions.i32", std::ios::binary);
        stream.write(reinterpret_cast<const char *>(positions.data()), positions.size() * sizeof(int32_t));
    }
    json report {{"operator", "existing_text_" + kind}, {"columns", width}, {"rows", rows}, {"passed", passed},
        {"cross_backend_model_exact_required", exact_model_required}, {"cross_backend_model", model_comparison},
        {"bf16_store", stored_comparison}, {"versus_high_precision", compare(actual, high_precision)},
        {"new_text_runtime_math_added", false}, {"independent_SFU_algorithm_oracle", false}};
    if (precise) {
        const auto retained = read(precise);
        save(directory / "retained-precise.f32", retained);
        report["versus_retained_precise"] = compare(actual, retained);
    }
    return report;
}

void policy_graph(ggml_backend_t backend, const fs::path & output, const std::string & kind,
        int32_t policy, bool marked, bool warmup) {
    fixture test(backend);
    constexpr int width = 32;
    constexpr int rows = 2;
    auto * input = ggml_new_tensor_2d(test.context, GGML_TYPE_F32, width, rows);
    auto * gamma = ggml_new_tensor_1d(test.context, GGML_TYPE_F32, width);
    auto * beta = ggml_new_tensor_1d(test.context, GGML_TYPE_F32, width);
    ggml_tensor * result;
    if (kind == "softmax") {
        result = marked ? ggml_reex_soft_max_f32_lut(test.context, input) : ggml_soft_max(test.context, input);
    } else {
        result = marked ? ggml_reex_layer_norm_f32_lut(test.context, input, gamma, beta, 0.125f) :
            ggml_add(test.context, input, beta);
    }
    result->op_params[4] = warmup ? 0 : policy;
    auto * graph = ggml_new_graph(test.context);
    ggml_set_output(result);
    ggml_build_forward_expand(graph, result);
    test.buffer = ggml_backend_alloc_ctx_tensors(test.context, backend);
    require(test.buffer != nullptr, "CUDA policy graph tensor allocation failed");
    std::vector<float> values(width * rows), scales(width, 1.0f), biases(width, 0.25f);
    for (size_t index = 0; index < values.size(); ++index) { values[index] = float(int(index % 19) - 9) * 0.125f; }
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    ggml_backend_tensor_set(gamma, scales.data(), 0, scales.size() * sizeof(float));
    ggml_backend_tensor_set(beta, biases.data(), 0, biases.size() * sizeof(float));
    save(output / "input.f32", values);
    save(output / "gamma.f32", scales);
    save(output / "beta.f32", biases);
    if (warmup) {
        for (int iteration = 0; iteration < 4; ++iteration) {
            require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "CUDA policy warmup failed");
            ggml_backend_synchronize(backend);
        }
        std::cout << "WARMUP " << json({{"same_graph_object", true}, {"policy", 0}, {"completed", 4}}).dump() << std::endl;
        result->op_params[4] = policy;
    }
    bool supported = true;
    for (int index = 0; index < ggml_graph_n_nodes(graph); ++index) {
        supported = supported && ggml_backend_supports_op(backend, ggml_graph_node(graph, index));
    }
    const bool private_magic = kind == "softmax" ? ggml_reex_has_softmax_f32_marker(result) :
        ggml_reex_has_layer_norm_f32_marker(result);
    const bool private_admitted = kind == "softmax" ? ggml_reex_is_softmax_f32(result) :
        ggml_reex_is_layer_norm_f32(result);
    const json request {{"operator", kind}, {"actual_cuda", true}, {"cpu_fallback", false},
        {"backend", ggml_backend_name(backend)}, {"private_magic", private_magic},
        {"private_magic_value", result->op_params[3]}, {"policy", policy},
        {"private_admitted", private_admitted}, {"graph_supported", supported}, {"warmup", warmup}};
    std::ofstream request_stream(output / "request.json");
    request_stream << request.dump(2) << '\n';
    request_stream.close();
    std::cout << "READY " << request.dump() << std::endl;
    std::cout << "SUBMIT compute_called=1" << std::endl;
    const auto status = ggml_backend_graph_compute(backend, graph);
    require(status == GGML_STATUS_SUCCESS, "CUDA policy graph compute failed");
    ggml_backend_synchronize(backend);
    const auto actual = read(result);
    const bool finite = std::all_of(actual.begin(), actual.end(), [](float value) { return std::isfinite(value); });
    require(finite, "CUDA policy graph output is not finite");
    save(output / "result.f32", actual);
    const json report {{"request", request}, {"compute_status", static_cast<int>(status)},
        {"finite", finite}, {"execution_completed", true}, {"values", actual.size()}};
    std::ofstream stream(output / "summary.json");
    stream << report.dump(2) << '\n';
    std::cout << "RESULT " << report.dump() << std::endl;
}

json compile_policy() {
    json result = json::object();
#ifdef GGML_REEX_LUT
    result["lut"] = true;
#else
    result["lut"] = false;
#endif
#ifdef GGML_REEX_LUT_SFU
    result["sfu"] = true;
#else
    result["sfu"] = false;
#endif
#ifdef GGML_REEX_LUT_SFU_TANH
    result["sfu_tanh"] = true;
#else
    result["sfu_tanh"] = false;
#endif
#ifdef GGML_REEX_LUT_DIV_HIGH_PRECISION
    result["div_high_precision"] = true;
#else
    result["div_high_precision"] = false;
#endif
#ifdef GGML_REEX_LUT_NATIVE_EXP
    result["native_exp"] = true;
#else
    result["native_exp"] = false;
#endif
#ifdef GGML_REEX_LUT_NATIVE_RSQRT
    result["native_rsqrt"] = true;
#else
    result["native_rsqrt"] = false;
#endif
#ifdef GGML_REEX_LUT_NATIVE_SIN_COS
    result["native_sin_cos"] = true;
#else
    result["native_sin_cos"] = false;
#endif
#ifdef GGML_REEX_LUT_NATIVE_LOG
    result["native_log"] = true;
#else
    result["native_log"] = false;
#endif
    return result;
}

} // namespace

int main(int argc, char ** argv) {
    ggml_backend_t backend = nullptr;
    try {
        const bool policy_mode = argc > 1 && std::string(argv[1]) == "policy-graph";
        int32_t requested_policy = 0;
        bool marked = false;
        bool warmup = false;
        if (policy_mode) {
            require(argc == 6 || argc == 7, "usage: reex-glmasr-lut-test policy-graph softmax|layernorm POLICY private|unmarked NEW_OUTPUT_DIR [warmup]");
            require(std::string(argv[2]) == "softmax" || std::string(argv[2]) == "layernorm", "unknown policy graph operator");
            size_t consumed;
            const auto parsed = std::stoll(argv[3], &consumed, 0);
            require(consumed == std::strlen(argv[3]) && parsed >= std::numeric_limits<int32_t>::min() &&
                parsed <= std::numeric_limits<int32_t>::max(), "policy must fit int32");
            requested_policy = static_cast<int32_t>(parsed);
            require(std::string(argv[4]) == "private" || std::string(argv[4]) == "unmarked", "unknown policy graph selection");
            marked = std::string(argv[4]) == "private";
            warmup = argc == 7;
            require(!warmup || std::string(argv[6]) == "warmup", "unknown policy graph suffix");
        } else {
            require(argc == 3 && std::string(argv[1]) == "gpu", "usage: reex-glmasr-lut-test gpu NEW_OUTPUT_DIR");
        }
        const fs::path output = fs::absolute(argv[policy_mode ? 5 : 2]);
        require(!fs::exists(output) && fs::create_directory(output), "output directory must be new");
#ifdef GGML_REEX_LUT
        ggml_init_trigonometric_lut_REEX();
#endif
#ifdef GGML_CUDA
        backend = ggml_backend_cuda_init(0);
        require(backend != nullptr && ggml_backend_is_cuda(backend), "actual CUDA backend is required; no CPU fallback");
#else
        require(false, "CUDA build is required; no CPU fallback");
#endif
        if (policy_mode) {
            policy_graph(backend, output, argv[2], requested_policy, marked, warmup);
            ggml_backend_free(backend);
            return 0;
        }
        json cases = json::array();
        for (int width : {1, 31, 32, 33, 129, 1500, 2048}) { cases.push_back(softmax_case(backend, output, width)); }
        for (int width : {4, 8, 1280}) { cases.push_back(layer_norm_case(backend, output, width, 0.125f)); }
        for (const char * kind : {"sin", "cos", "silu", "swiglu", "rmsnorm", "rope"}) {
            cases.push_back(existing_text_case(backend, output, kind));
        }
        size_t failed = 0;
        uint64_t product_precise_differences = 0;
        for (const auto & entry : cases) {
            if (!entry.at("passed").get<bool>()) { ++failed; }
            if (entry.contains("versus_retained_precise")) {
                product_precise_differences += entry.at("versus_retained_precise").at("different_bits_or_nan_class").get<uint64_t>();
            }
        }
        const auto policy = compile_policy();
        bool selected_route_difference_required = false;
#if defined(GGML_REEX_LUT) && !defined(GGML_REEX_LUT_NATIVE_EXP)
        selected_route_difference_required = true;
        if (product_precise_differences == 0) { ++failed; }
#endif
        const json report {{"schema", "reex.glmasr.lut-composite-regression.v1"},
            {"status", failed == 0 ? "PASS_ENGINEERING_CONTROL_NOT_QUALITY_ACCEPTANCE" : "FAIL"},
            {"backend", ggml_backend_name(backend)}, {"actual_cuda_backend", true},
            {"cpu_fallback", false}, {"policy", policy}, {"planned_cases", 16}, {"executed_cases", cases.size()},
            {"failed_checks", failed}, {"selected_route_difference_required", selected_route_difference_required},
            {"product_precise_different_values", product_precise_differences}, {"cases", cases},
            {"cross_backend_SFU_core_shared", true}, {"independent_SFU_algorithm_oracle", "UNVERIFIED"},
            {"physical_chip_parity", "UNVERIFIED"}, {"quality_threshold_approved", false},
            {"formal_holdout_executed", false}, {"M8_started", false}};
        std::ofstream stream(output / "summary.json");
        stream << report.dump(2) << '\n';
        std::cout << report.dump() << '\n';
        ggml_backend_free(backend);
        return failed == 0 ? 0 : 1;
    } catch (const std::exception & error) {
        if (backend != nullptr) { ggml_backend_free(backend); }
        std::cerr << error.what() << '\n';
        return 1;
    }
}
