// Standalone Q64 scale precision experiment.
//
// This models the Legacy Q64 dot shape without changing the production code:
//   dot = sum(qw[i] * qa[i]) * dw * da
// and the asymmetric correction used by Q4_1/Q5_1:
//   dot = psum * dw * da + mw * sa
//
// q is always generated/accumulated in the integer domain.  Only the stored
// scale representation and the subsequent multiply path are varied.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef union {
    uint32_t u;
    float    f;
} f32_bits;

static uint16_t f32_to_f16(float x) {
    // This is sufficient for the finite scale range used by this experiment.
    // Use the production ggml conversion when linking this into a ggml test.
    f32_bits v;
    v.f = x;
    uint32_t sign = (v.u >> 16) & 0x8000u;
    int exp = (int)((v.u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = v.u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t rounded = (mant + (1u << (shift - 1)) + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | rounded);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t rounded = mant + 0x1000u + ((mant >> 13) & 1u);
    if (rounded & 0x800000u) { rounded = 0; ++exp; }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t) exp << 10) | (rounded >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = ((uint32_t)h >> 10) & 0x1fu;
    uint32_t mant = (uint32_t)h & 0x3ffu;
    f32_bits v;
    if (exp == 0) {
        if (mant == 0) { v.u = sign; return v.f; }
        int e = -14;
        while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
        mant &= 0x3ffu;
        v.u = sign | (uint32_t)(e + 127) << 23 | mant << 13;
    } else if (exp == 31) {
        v.u = sign | 0x7f800000u | mant << 13;
    } else {
        v.u = sign | (exp + 112u) << 23 | mant << 13;
    }
    return v.f;
}

static uint16_t f32_to_bf16(float x) {
    f32_bits v;
    v.f = x;
    if ((v.u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((v.u >> 16) | 0x40u);
    return (uint16_t)((v.u + 0x7fffu + ((v.u >> 16) & 1u)) >> 16);
}

static float bf16_to_f32(uint16_t h) {
    f32_bits v;
    v.u = (uint32_t)h << 16;
    return v.f;
}

int main(void) {
    enum { NCASE = 200000, QK = 64 };
    uint32_t state = 0x12345678u;
    double max_prod_f16 = 0, max_prod_bf16 = 0, max_dot_f16 = 0, max_dot_bf16 = 0;
    double sum_prod_f16 = 0, sum_prod_bf16 = 0, sum_dot_f16 = 0, sum_dot_bf16 = 0;
    double max_native_bf16_mul = 0, sum_native_bf16_mul = 0;
    double max_rel_prod_f16 = 0, max_rel_prod_bf16 = 0;
    double max_rel_dot_f16 = 0, max_rel_dot_bf16 = 0, max_rel_native_bf16 = 0;
    double sum_rel_prod_f16 = 0, sum_rel_prod_bf16 = 0;
    double sum_rel_dot_f16 = 0, sum_rel_dot_bf16 = 0, sum_rel_native_bf16 = 0;

    for (int c = 0; c < NCASE; ++c) {
        // Log-uniform-ish positive scales with deterministic signs.  This spans
        // the range seen by Q64 without relying on libc random distributions.
        state = state * 1664525u + 1013904223u;
        float u0 = (float)(state & 0xffffu) / 65535.0f;
        state = state * 1664525u + 1013904223u;
        float u1 = (float)(state & 0xffffu) / 65535.0f;
        float dw = expf(-8.0f + 12.0f*u0);
        float da = expf(-8.0f + 12.0f*u1);
        if (c & 1) dw = -dw;
        if (c & 2) da = -da;

        int32_t psum = 0;
        for (int i = 0; i < QK; ++i) {
            state = state * 1664525u + 1013904223u;
            int qw = (int)((state >> 28) & 0xfu) - 8; // signed Q4 range
            state = state * 1664525u + 1013904223u;
            int qa = (int)((state >> 24) & 0xffu) - 128; // signed Q8 range
            psum += qw * qa;
        }

        uint16_t dw16 = f32_to_f16(dw), da16 = f32_to_f16(da);
        uint16_t dwb  = f32_to_bf16(dw), dab  = f32_to_bf16(da);
        float dw_f16 = f16_to_f32(dw16), da_f16 = f16_to_f32(da16);
        float dw_bf16 = bf16_to_f32(dwb), da_bf16 = bf16_to_f32(dab);

        float prod_ref = dw * da;
        float prod_f16 = dw_f16 * da_f16;
        float prod_bf16 = dw_bf16 * da_bf16;
        // Software emulation of a BF16 product: BF16 operands and BF16 result.
        float prod_native_bf16 = bf16_to_f32(f32_to_bf16(prod_bf16));

        float dot_ref = (float)psum * prod_ref;
        float dot_f16 = (float)psum * prod_f16;
        float dot_bf16 = (float)psum * prod_bf16;
        float dot_native_bf16 = (float)psum * prod_native_bf16;

        double e;
        e = fabs((double)prod_f16 - prod_ref); max_prod_f16 = fmax(max_prod_f16, e); sum_prod_f16 += e;
        e = fabs((double)prod_bf16 - prod_ref); max_prod_bf16 = fmax(max_prod_bf16, e); sum_prod_bf16 += e;
        e = fabs((double)dot_f16 - dot_ref); max_dot_f16 = fmax(max_dot_f16, e); sum_dot_f16 += e;
        e = fabs((double)dot_bf16 - dot_ref); max_dot_bf16 = fmax(max_dot_bf16, e); sum_dot_bf16 += e;
        e = fabs((double)dot_native_bf16 - dot_ref); max_native_bf16_mul = fmax(max_native_bf16_mul, e); sum_native_bf16_mul += e;

        const double prod_den = fmax(fabs((double)prod_ref), 1e-30);
        const double dot_den  = fmax(fabs((double)dot_ref),  1e-30);
        const double rel_prod_f16 = fabs((double)prod_f16 - prod_ref) / prod_den;
        const double rel_prod_bf16 = fabs((double)prod_bf16 - prod_ref) / prod_den;
        const double rel_dot_f16 = fabs((double)dot_f16 - dot_ref) / dot_den;
        const double rel_dot_bf16 = fabs((double)dot_bf16 - dot_ref) / dot_den;
        const double rel_dot_native_bf16 = fabs((double)dot_native_bf16 - dot_ref) / dot_den;
        max_rel_prod_f16 = fmax(max_rel_prod_f16, rel_prod_f16);
        max_rel_prod_bf16 = fmax(max_rel_prod_bf16, rel_prod_bf16);
        max_rel_dot_f16 = fmax(max_rel_dot_f16, rel_dot_f16);
        max_rel_dot_bf16 = fmax(max_rel_dot_bf16, rel_dot_bf16);
        max_rel_native_bf16 = fmax(max_rel_native_bf16, rel_dot_native_bf16);
        sum_rel_prod_f16 += rel_prod_f16;
        sum_rel_prod_bf16 += rel_prod_bf16;
        sum_rel_dot_f16 += rel_dot_f16;
        sum_rel_dot_bf16 += rel_dot_bf16;
        sum_rel_native_bf16 += rel_dot_native_bf16;
    }

    printf("cases=%d qk=%d\n", NCASE, QK);
    printf("product FP16-carrier: max_abs=%.9e mean_abs=%.9e max_rel=%.9e mean_rel=%.9e\n",
           max_prod_f16, sum_prod_f16/NCASE, max_rel_prod_f16, sum_rel_prod_f16/NCASE);
    printf("product BF16-carrier: max_abs=%.9e mean_abs=%.9e max_rel=%.9e mean_rel=%.9e\n",
           max_prod_bf16, sum_prod_bf16/NCASE, max_rel_prod_bf16, sum_rel_prod_bf16/NCASE);
    printf("dot FP16-carrier:     max_abs=%.9e mean_abs=%.9e max_rel=%.9e mean_rel=%.9e\n",
           max_dot_f16, sum_dot_f16/NCASE, max_rel_dot_f16, sum_rel_dot_f16/NCASE);
    printf("dot BF16-carrier:     max_abs=%.9e mean_abs=%.9e max_rel=%.9e mean_rel=%.9e\n",
           max_dot_bf16, sum_dot_bf16/NCASE, max_rel_dot_bf16, sum_rel_dot_bf16/NCASE);
    printf("dot BF16-product:     max_abs=%.9e mean_abs=%.9e max_rel=%.9e mean_rel=%.9e\n",
           max_native_bf16_mul, sum_native_bf16_mul/NCASE, max_rel_native_bf16, sum_rel_native_bf16/NCASE);
    return 0;
}
