#include "llama-impl.h"
#include "reex/llama-reex-glmasr-spin.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static void check_metadata() {
    using namespace reex_glmasr_spin;
    gguf_context_ptr ctx { gguf_init_empty() };
    auto expect = [&](bool valid, bool r3, bool r4) {
        rotations active;
        try {
            active = read(ctx.get());
        } catch (const std::runtime_error &) {
            if (!valid) {
                return;
            }
            throw;
        }
        if (!valid || active.r3 != r3 || active.r4 != r4) {
            throw std::runtime_error("incorrect GLM-ASR rotation metadata handling");
        }
    };
    expect(true, false, false);
    gguf_set_val_str(ctx.get(), r3_key, "hadamard-128-v1");
    expect(false, false, false);
    gguf_set_val_str(ctx.get(), "general.architecture", "llama");
    gguf_set_val_str(ctx.get(), "reex.glmasr.architecture", "GlmAsrForConditionalGeneration");
    gguf_set_val_str(ctx.get(), "reex.glmasr.role", "text");
    expect(true, true, false);
    gguf_set_val_u32(ctx.get(), r4_key, 64);
    expect(false, false, false);
    gguf_set_val_str(ctx.get(), r4_key, "hadamard-128-v1");
    expect(false, false, false);
    gguf_set_val_str(ctx.get(), r4_key, "hadamard-64-v1");
    expect(true, true, true);
    gguf_remove_key(ctx.get(), r3_key);
    expect(true, false, true);
    gguf_set_val_u32(ctx.get(), "prism.hadamard.version", 1);
    expect(false, false, false);
}

static void check_transform(ggml_backend_t backend, int block, int width, int rows) {
    ggml_context_ptr ctx { ggml_init({2*1024*1024, nullptr, true}) };
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, rows);
    auto * h = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, block, block);
    auto * y = llama_mul_mat_hadamard(ctx.get(), x, h);
    auto * z = llama_mul_mat_hadamard(ctx.get(), y, h);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, z);
    ggml_backend_buffer_ptr buffer { ggml_backend_alloc_ctx_tensors(ctx.get(), backend) };
    if (!buffer) {
        throw std::runtime_error("backend allocation failed");
    }
    std::vector<float> input(width*rows), matrix(block*block), actual(width*rows);
    for (int i = 0; i < width*rows; ++i) {
        input[i] = std::sin(0.23*i) + std::cos(0.007*i*i);
    }
    for (int i = 0; i < block; ++i) {
        for (int j = 0; j < block; ++j) {
            int sign = 1;
            for (int bits = i & j; bits; bits &= bits - 1) {
                sign = -sign;
            }
            matrix[i*block+j] = sign / std::sqrt(float(block));
        }
    }
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(h, matrix.data(), 0, ggml_nbytes(h));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("backend graph compute failed");
    }
    std::vector<double> expected(input.begin(), input.end());
    for (int base = 0; base < width*rows; base += block) {
        for (int n = 1; n < block; n *= 2) {
            for (int j = 0; j < block; j += 2*n) {
                for (int i = base+j; i < base+j+n; ++i) {
                    const double a = expected[i], b = expected[i+n];
                    expected[i] = a + b;
                    expected[i+n] = a - b;
                }
            }
        }
    }
    double error = 0;
    for (auto * out : {y, z}) {
        ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
        for (int i = 0; i < width*rows; ++i) {
            const double target = out == y ? expected[i] / std::sqrt(double(block)) : input[i];
            if (!std::isfinite(actual[i])) {
                throw std::runtime_error("non-finite transform result");
            }
            error = std::max(error, std::abs(target - actual[i]));
        }
    }
    std::printf("%s H%d width=%d rows=%d max_abs_error=%g\n", ggml_backend_name(backend), block, width, rows, error);
    if (error > 2e-5) {
        throw std::runtime_error("rotation or inverse differs from the block reference");
    }
}

int main(int argc, char ** argv) {
    try {
        check_metadata();
        ggml_backend_load_all();
        ggml_backend_ptr backend { ggml_backend_init_by_name(argc > 1 ? argv[1] : "CPU", nullptr) };
        if (!backend) {
            throw std::runtime_error("backend unavailable");
        }
        for (int rows : {1, 7}) {
            check_transform(backend.get(), 128, 2048, rows);
            check_transform(backend.get(), 128, 512, rows);
            check_transform(backend.get(), 64, 6144, rows);
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
