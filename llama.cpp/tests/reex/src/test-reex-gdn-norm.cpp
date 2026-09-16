#include "models/models.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

// Exercise the actual model helper against an independent double-precision
// reference. Small vectors distinguish eps-inside-root from normalize's clamp.
static bool check(ggml_backend_t backend, int n, float eps, bool strided, bool bf16) {
    const int rows = 4, heads = 2, sequences = 2;
    const size_t stride = strided ? 2*n : n;
    const size_t offset = strided ? 5 : 0;
    std::vector<float> data(offset + stride*rows*heads*sequences, 123.0f);
    const double energies[] = {0.0, eps*1e-4, eps, 1.0};
    for (int r = 0; r < rows*heads*sequences; ++r) {
        double sum = 0;
        for (int i = 0; i < n; ++i) {
            const double v = (i%7 - 3) + 0.25;
            sum += v*v;
        }
        for (int i = 0; i < n; ++i) {
            data[offset + r*stride + i] = float(((i%7 - 3) + 0.25)*std::sqrt(energies[r%rows]/sum));
        }
    }

    ggml_context * ctx = ggml_init({2*1024*1024, nullptr, true});
    if (!ctx) { throw std::runtime_error("ggml_init failed"); }
    ggml_tensor * storage = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, data.size());
    ggml_tensor * x = ggml_view_4d(ctx, storage, n, rows, heads, sequences,
            stride*sizeof(float), stride*rows*sizeof(float), stride*rows*heads*sizeof(float), offset*sizeof(float));
    ggml_tensor * corrected = build_gdn_l2_norm(ctx, x, eps);
    ggml_tensor * generic = ggml_l2_norm(ctx, x, eps);
    if (bf16) {
        corrected = ggml_cast(ctx, ggml_cast(ctx, corrected, GGML_TYPE_BF16), GGML_TYPE_F32);
        generic = ggml_cast(ctx, ggml_cast(ctx, generic, GGML_TYPE_BF16), GGML_TYPE_F32);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, corrected);
    ggml_build_forward_expand(graph, generic);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { ggml_free(ctx); throw std::runtime_error("allocation failed"); }
    ggml_backend_tensor_set(storage, data.data(), 0, data.size()*sizeof(float));
    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    double max_error = 0;
    if (ok) {
        std::vector<float> output(n*rows*heads*sequences);
        for (int mode = 0; mode < 2; ++mode) {
            ggml_backend_tensor_get(mode == 0 ? corrected : generic, output.data(), 0, output.size()*sizeof(float));
            for (int r = 0; r < rows*heads*sequences; ++r) {
                double sum = 0;
                for (int i = 0; i < n; ++i) {
                    const double v = data[offset + r*stride + i]; sum += v*v;
                }
                const double denominator = mode == 0 ? std::sqrt(sum + eps) : std::max(std::sqrt(sum), double(eps));
                double error2 = 0, reference2 = 0;
                for (int i = 0; i < n; ++i) {
                    const double expected = data[offset + r*stride + i]/denominator;
                    const double actual = output[r*n + i];
                    ok = ok && std::isfinite(actual);
                    error2 += (actual - expected)*(actual - expected);
                    reference2 += expected*expected;
                }
                const double error = std::sqrt(error2/std::max(reference2, 1e-30));
                max_error = std::max(max_error, error);
                // Covers supported LUT approximations and one BF16 rounding;
                // the old GDN clamp is ~41% wrong for sum(x*x) == eps.
                ok = ok && error <= (bf16 ? 0.01 : 0.003);
            }
        }
    }
    std::printf("%s n=%d eps=%g strided=%d bf16=%d relative_l2_error=%g %s\n",
            ggml_backend_name(backend), n, eps, strided, bf16, max_error, ok ? "PASS" : "FAIL");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    const char * name = argc == 2 ? argv[1] : "CPU";
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_name(name, nullptr);
    if (!backend) { std::fprintf(stderr, "Backend unavailable: %s\n", name); return 1; }
    bool ok = true;
    try {
        for (int n : {1, 3, 64, 128, 256}) {
            for (float eps : {1e-6f, 1e-3f}) {
                for (bool strided : {false, true}) {
                    for (bool bf16 : {false, true}) {
                        ok = check(backend, n, eps, strided, bf16) && ok;
                    }
                }
            }
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what()); ok = false;
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
