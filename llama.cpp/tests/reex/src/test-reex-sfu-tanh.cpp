// Host smoke for GGML_REEX_LUT_SFU_TANH. Built only when that CMake option is on.
#include "reex/ggml-reex-sfu-lut.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

static uint32_t f2u(float x) {
    uint32_t b;
    memcpy(&b, &x, sizeof(b));
    return b;
}

static int fail = 0;

static void expect_bits(const char * name, float got, uint32_t want) {
    const uint32_t g = f2u(got);
    if (g != want) {
        printf("FAIL %s got=0x%08x want=0x%08x (%g)\n", name, g, want, got);
        fail++;
    }
}

int main() {
    expect_bits("tanh(0)", ggml_reex_sfu_tanhf(0.0f), 0x00000000u);
    expect_bits("tanh(-0)", ggml_reex_sfu_tanhf(-0.0f), 0x80000000u);
    expect_bits("tanh(+inf)", ggml_reex_sfu_tanhf(INFINITY), 0x3f800000u);
    expect_bits("tanh(-inf)", ggml_reex_sfu_tanhf(-INFINITY), 0xbf800000u);
    expect_bits("tanh(8)", ggml_reex_sfu_tanhf(8.0f), 0x3f800000u);
    expect_bits("tanh(-8)", ggml_reex_sfu_tanhf(-8.0f), 0xbf800000u);
    expect_bits("sigmoid(0)", ggml_reex_sfu_sigmoidf(0.0f), 0x3f000000u);
    expect_bits("sigmoid(+inf)", ggml_reex_sfu_sigmoidf(INFINITY), 0x3f800000u);
    expect_bits("sigmoid(-inf)", ggml_reex_sfu_sigmoidf(-INFINITY), 0x00000000u);
    expect_bits("sigmoid(16)", ggml_reex_sfu_sigmoidf(16.0f), 0x3f800000u);
    expect_bits("sigmoid(-16)", ggml_reex_sfu_sigmoidf(-16.0f), 0x00000000u);

    double max_abs_t = 0.0;
    double max_abs_s = 0.0;
    for (int e = -2; e <= 3; ++e) {
        const float lo = ldexpf(1.0f, e);
        const float hi = ldexpf(1.0f, e + 1);
        for (int i = 0; i < 4096; ++i) {
            const float x = lo + (hi - lo) * (float) i / 4096.0f;
            const float t = ggml_reex_sfu_tanhf(x);
            const float s = ggml_reex_sfu_sigmoidf(x);
            max_abs_t = fmax(max_abs_t, fabs((double) t - (double) tanhf(x)));
            const double sref = 0.5 * ((double) tanhf(x * 0.5f) + 1.0);
            max_abs_s = fmax(max_abs_s, fabs((double) s - sref));
            const float nt = ggml_reex_sfu_tanhf(-x);
            if (f2u(nt) != (f2u(t) ^ 0x80000000u) && t != 0.0f) {
                printf("FAIL odd tanh x=%g +=%g -=%g\n", x, t, nt);
                fail++;
                break;
            }
        }
    }
    printf("max |tanh-libm|=%.3e  max |sigmoid-formula|=%.3e\n", max_abs_t, max_abs_s);
    if (max_abs_t > 1.0e-6 || max_abs_s > 1.0e-6) {
        printf("FAIL abs error too large\n");
        fail++;
    }
    if (fail) {
        printf("%d failures\n", fail);
        return 1;
    }
    printf("ok\n");
    return 0;
}
