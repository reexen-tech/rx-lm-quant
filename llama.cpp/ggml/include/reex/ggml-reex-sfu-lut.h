#pragma once

// Fixed-point quadratic SFU LUT from Program/sfu (Oberman/Siu interpolator).
// Enabled by GGML_REEX_LUT_SFU. Does not replace the existing REEX polynomial
// LUT sources; those stay behind the default GGML_REEX_LUT path.

#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#ifdef GGML_REEX_SFU_LUT_DEFINE
#define GGML_REEX_SFU_LUT_DECL __device__ __constant__
#else
#define GGML_REEX_SFU_LUT_DECL extern __device__ __constant__
#endif
GGML_REEX_SFU_LUT_DECL uint32_t ggml_reex_sfu_exp2_lut[64][3];
GGML_REEX_SFU_LUT_DECL uint32_t ggml_reex_sfu_log2_lut[64][3];
GGML_REEX_SFU_LUT_DECL uint32_t ggml_reex_sfu_rcp_lut[128][3];
GGML_REEX_SFU_LUT_DECL uint32_t ggml_reex_sfu_sqrt_even_lut[64][3];
GGML_REEX_SFU_LUT_DECL uint32_t ggml_reex_sfu_sqrt_odd_lut[64][3];
GGML_REEX_SFU_LUT_DECL uint32_t ggml_reex_sfu_rsqrt_even_lut[64][3];
GGML_REEX_SFU_LUT_DECL uint32_t ggml_reex_sfu_rsqrt_odd_lut[64][3];
GGML_REEX_SFU_LUT_DECL uint32_t ggml_reex_sfu_sin_lut[64][3];
#ifdef GGML_REEX_LUT_SFU_TANH
GGML_REEX_SFU_LUT_DECL uint32_t ggml_reex_sfu_tanh_near_lut[64][3];
GGML_REEX_SFU_LUT_DECL uint32_t ggml_reex_sfu_tanh_far_lut[128][3];
#endif
#undef GGML_REEX_SFU_LUT_DECL
#else
#include "ggml-reex-sfu-lut-data.h"
#endif

#if defined(__CUDACC__)
#define GGML_REEX_SFU_FN static __device__ __forceinline__
#else
#define GGML_REEX_SFU_FN static inline
#endif

enum ggml_reex_sfu_op {
    GGML_REEX_SFU_EXP2  = 0,
    GGML_REEX_SFU_LOG2  = 1,
    GGML_REEX_SFU_RCP   = 2,
    GGML_REEX_SFU_SQRT  = 3,
    GGML_REEX_SFU_RSQRT = 4,
    GGML_REEX_SFU_SIN   = 5,
    GGML_REEX_SFU_COS   = 6,
#ifdef GGML_REEX_LUT_SFU_TANH
    GGML_REEX_SFU_TANH    = 7,
    GGML_REEX_SFU_SIGMOID = 8,
#endif
};

struct ggml_reex_sfu_params {
    int m;
    int c0_sign, c1_sign, c2_sign;
    int c0_exp, c1_exp, c2_exp;
};

GGML_REEX_SFU_FN ggml_reex_sfu_params ggml_reex_sfu_function_params(ggml_reex_sfu_op op) {
    // Matches Program/sfu/cmodel/src/sfu_types.cpp
    switch (op) {
        case GGML_REEX_SFU_EXP2:  return { 6,  1,  1,  1,  1,  1, -1 };
        case GGML_REEX_SFU_LOG2:  return { 6,  1,  1, -1,  0,  1,  0 };
        case GGML_REEX_SFU_RCP:   return { 7,  1, -1,  1,  0,  0,  0 };
        case GGML_REEX_SFU_SQRT:  return { 6,  1,  1, -1,  0, -1, -3 };
        case GGML_REEX_SFU_RSQRT: return { 6,  1, -1,  1,  0, -1, -1 };
        case GGML_REEX_SFU_SIN:
        case GGML_REEX_SFU_COS:   return { 6,  1,  1, -1,  0,  1,  1 };
#ifdef GGML_REEX_LUT_SFU_TANH
        case GGML_REEX_SFU_TANH:
        case GGML_REEX_SFU_SIGMOID: return { 6,  1,  1, -1,  0,  1,  1 };
#endif
    }
    return { 6, 1, 1, 1, 1, 1, -1 };
}

GGML_REEX_SFU_FN int ggml_reex_sfu_shift0(const ggml_reex_sfu_params & p) {
    return (23 - p.m) * 2 - 15;
}

GGML_REEX_SFU_FN int ggml_reex_sfu_shift1(const ggml_reex_sfu_params & p) {
    const int c0_real_exp = p.c0_exp - 26 + 1;
    const int c1_real_exp = p.c1_exp - 16 + 1;
    const int c1_xl_real_exp = c1_real_exp - 23;
    return c0_real_exp - c1_xl_real_exp;
}

GGML_REEX_SFU_FN int ggml_reex_sfu_shift2(const ggml_reex_sfu_params & p) {
    const int c0_real_exp = p.c0_exp - 26 + 1;
    const int c2_real_exp = p.c2_exp - 12 + 1;
    const int c2_xl2_real_exp = c2_real_exp - 2 * p.m - 15;
    return c0_real_exp - c2_xl2_real_exp;
}

GGML_REEX_SFU_FN uint32_t ggml_reex_sfu_f32_to_bits(float x) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#else
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
#endif
}

GGML_REEX_SFU_FN float ggml_reex_sfu_bits_to_f32(uint32_t bits) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
#endif
}

GGML_REEX_SFU_FN int ggml_reex_sfu_clz64(uint64_t x) {
    if (x == 0) {
        return 64;
    }
#if defined(__CUDA_ARCH__)
    return __clzll(x);
#else
    return __builtin_clzll(x);
#endif
}

#ifdef GGML_REEX_LUT_SFU_TANH
GGML_REEX_SFU_FN uint32_t ggml_reex_sfu_compose_unit_interval(uint32_t poly_result, uint8_t sign) {
    if (poly_result == 0u) {
        return (uint32_t) sign << 31;
    }
    if ((poly_result >> 26) & 1u) {
        return ((uint32_t) sign << 31) | (0x7fu << 23);
    }
    const int      lzd = ggml_reex_sfu_clz64((uint64_t) poly_result << 38);
    const uint8_t  exp_out = (uint8_t) ((126 - lzd) & 0xff);
    const uint32_t mant_out = ((poly_result << lzd) >> 2) & 0x7fffffu;
    return ((uint32_t) sign << 31) | ((uint32_t) exp_out << 23) | mant_out;
}
#endif

GGML_REEX_SFU_FN uint32_t ggml_reex_sfu_eval_bits(uint32_t input_bits, ggml_reex_sfu_op op) {
    const uint8_t  sign = (uint8_t) ((input_bits >> 31) & 1u);
    const uint8_t  exp  = (uint8_t) ((input_bits >> 23) & 0xffu);
    const uint32_t mant = input_bits & 0x7fffffu;
    const bool is_nan  = (exp == 0xffu) && (mant != 0u);
    const bool is_inf  = (exp == 0xffu) && (mant == 0u);
    const bool is_zero = (exp == 0u) && (mant == 0u);

    if (is_nan) {
        return 0x7fffffffu;
    }

    bool     bypass = false;
    uint32_t bypass_val = 0u;
    switch (op) {
        case GGML_REEX_SFU_EXP2:
            if (is_inf) {
                bypass = true;
                bypass_val = sign ? 0x00000000u : 0x7f800000u;
            } else if (is_zero) {
                bypass = true;
                bypass_val = 0x3f800000u;
            } else {
                const int8_t exp_signed = (int8_t) (exp - 127);
                if (exp_signed >= 7) {
                    bypass = true;
                    bypass_val = sign ? 0x00000000u : 0x7f800000u;
                }
            }
            break;
        case GGML_REEX_SFU_LOG2:
            if (sign && !is_zero) {
                bypass = true;
                bypass_val = 0x7fffffffu;
            } else if (is_zero) {
                bypass = true;
                bypass_val = 0xff800000u;
            } else if (is_inf) {
                bypass = true;
                bypass_val = 0x7f800000u;
            }
            break;
        case GGML_REEX_SFU_RCP:
            if (is_zero) {
                bypass = true;
                bypass_val = sign ? 0xff800000u : 0x7f800000u;
            } else if (is_inf) {
                bypass = true;
                bypass_val = sign ? 0x80000000u : 0x00000000u;
            }
            break;
        case GGML_REEX_SFU_SQRT:
            if (sign && !is_zero) {
                bypass = true;
                bypass_val = 0x7fffffffu;
            } else if (is_zero || is_inf) {
                bypass = true;
                bypass_val = input_bits;
            }
            break;
        case GGML_REEX_SFU_RSQRT:
            if (sign && !is_zero) {
                bypass = true;
                bypass_val = 0x7fffffffu;
            } else if (is_zero) {
                bypass = true;
                bypass_val = 0x7f800000u;
            } else if (is_inf) {
                bypass = true;
                bypass_val = 0x00000000u;
            }
            break;
        case GGML_REEX_SFU_SIN:
            if (is_inf) {
                bypass = true;
                bypass_val = 0x7fffffffu;
            } else if (is_zero) {
                bypass = true;
                bypass_val = input_bits;
            }
            break;
        case GGML_REEX_SFU_COS:
            if (is_inf) {
                bypass = true;
                bypass_val = 0x7fffffffu;
            } else if (is_zero) {
                bypass = true;
                bypass_val = 0x3f800000u;
            }
            break;
#ifdef GGML_REEX_LUT_SFU_TANH
        case GGML_REEX_SFU_TANH:
            if (is_inf || exp >= 130u) {
                bypass = true;
                bypass_val = sign ? 0xbf800000u : 0x3f800000u;
            } else if (exp == 0u) {
                bypass = true;
                bypass_val = sign ? 0x80000000u : 0x00000000u;
            }
            break;
        case GGML_REEX_SFU_SIGMOID:
            if (is_inf || exp >= 131u) {
                bypass = true;
                bypass_val = sign ? 0x00000000u : 0x3f800000u;
            } else if (exp == 0u) {
                bypass = true;
                bypass_val = 0x3f000000u;
            }
            break;
#endif
    }
    if (bypass) {
        return bypass_val;
    }

#ifdef GGML_REEX_LUT_SFU_TANH
    uint8_t rr_exp = exp;
    if (op == GGML_REEX_SFU_SIGMOID && rr_exp >= 1u) {
        rr_exp = (uint8_t) (rr_exp - 1u);
    }
#endif

    const uint32_t sig = (1u << 23) | mant;
    const int8_t exp_signed = (int8_t) (exp - 127);
    uint64_t sig_shifted;
    if (exp_signed >= 30) {
        sig_shifted = 1ull << 30;
    } else if (exp_signed >= 0) {
        sig_shifted = ((uint64_t) sig) << exp_signed;
    } else if (exp_signed >= -23) {
        sig_shifted = ((uint64_t) sig) >> (-exp_signed);
    } else {
        sig_shifted = 0;
    }

    const uint32_t int_part = (uint32_t) ((sig_shifted >> 23) & 0xffu);
    const uint32_t frac_part = (uint32_t) (sig_shifted & 0x7fffffu);
    const uint32_t frac_part_inv = (~frac_part) & 0x7fffffu;
    const uint8_t  int_part_floor =
        (sign && frac_part != 0u) ? (uint8_t) (int_part + 1u) : (uint8_t) int_part;
    const uint32_t frac_part_floor =
        (sign && frac_part != 0u) ? ((frac_part_inv + 1u) & 0x7fffffu) : frac_part;
    const uint8_t  quadrant = (uint8_t) (int_part & 0x3u);

    uint8_t  index = 0;
    uint32_t xl = 0;
    uint8_t  out_sign = sign;
    int8_t   out_exp = 0;

    switch (op) {
        case GGML_REEX_SFU_EXP2:
            out_exp = sign ? (int8_t) (-int_part_floor) : (int8_t) int_part_floor;
            index = (uint8_t) ((frac_part_floor >> 17) & 0x3fu);
            xl = frac_part_floor & 0x1ffffu;
            break;
        case GGML_REEX_SFU_LOG2:
            out_exp = exp_signed;
            index = (uint8_t) ((mant >> 17) & 0x3fu);
            xl = mant & 0x1ffffu;
            break;
        case GGML_REEX_SFU_RCP:
            out_exp = exp_signed;
            index = (uint8_t) ((mant >> 16) & 0x7fu);
            xl = mant & 0xffffu;
            break;
        case GGML_REEX_SFU_SQRT:
        case GGML_REEX_SFU_RSQRT:
            out_exp = (int8_t) (exp_signed >> 1);
            index = (uint8_t) (((exp_signed & 1) << 6) | ((mant >> 17) & 0x3fu));
            xl = mant & 0x1ffffu;
            break;
        case GGML_REEX_SFU_SIN:
            out_exp = 0;
            switch (quadrant) {
                case 0:
                    out_sign = sign;
                    index = (uint8_t) ((frac_part >> 17) & 0x3fu);
                    xl = frac_part & 0x1ffffu;
                    break;
                case 1:
                    out_sign = sign;
                    index = (uint8_t) ((frac_part_inv >> 17) & 0x3fu);
                    xl = frac_part_inv & 0x1ffffu;
                    break;
                case 2:
                    out_sign = (uint8_t) !sign;
                    index = (uint8_t) ((frac_part >> 17) & 0x3fu);
                    xl = frac_part & 0x1ffffu;
                    break;
                default:
                    out_sign = (uint8_t) !sign;
                    index = (uint8_t) ((frac_part_inv >> 17) & 0x3fu);
                    xl = frac_part_inv & 0x1ffffu;
                    break;
            }
            break;
        case GGML_REEX_SFU_COS:
            out_exp = 0;
            switch (quadrant) {
                case 0:
                    out_sign = 0;
                    index = (uint8_t) ((frac_part_inv >> 17) & 0x3fu);
                    xl = frac_part_inv & 0x1ffffu;
                    break;
                case 1:
                    out_sign = 1;
                    index = (uint8_t) ((frac_part >> 17) & 0x3fu);
                    xl = frac_part & 0x1ffffu;
                    break;
                case 2:
                    out_sign = 1;
                    index = (uint8_t) ((frac_part_inv >> 17) & 0x3fu);
                    xl = frac_part_inv & 0x1ffffu;
                    break;
                default:
                    out_sign = 0;
                    index = (uint8_t) ((frac_part >> 17) & 0x3fu);
                    xl = frac_part & 0x1ffffu;
                    break;
            }
            break;
#ifdef GGML_REEX_LUT_SFU_TANH
        case GGML_REEX_SFU_TANH:
        case GGML_REEX_SFU_SIGMOID:
            out_sign = sign;
            out_exp = 0;
            if (rr_exp < 126u) {
                const int shift_2z = (int) rr_exp - 126;
                uint32_t u = 0;
                if (shift_2z >= -23) {
                    u = sig >> (-shift_2z);
                }
                index = (uint8_t) ((u >> 17) & 0x3fu);
                xl = u & 0x1ffffu;
            } else {
                const uint8_t oct = (uint8_t) (rr_exp - 126u);
                const uint8_t seg = (uint8_t) ((mant >> 18) & 0x1fu);
                index = (uint8_t) (0x80u | ((oct << 5) | seg));
                xl = (mant >> 1) & 0x1ffffu;
            }
            break;
#endif
    }

    // Index __constant__ tables directly. Taking a pointer into constant
    // memory is not a reliable access path under CUDA separable compilation.
    uint32_t c0u = 0;
    uint32_t c1u = 0;
    uint32_t c2u = 0;
    const uint8_t lut_index = (uint8_t) (index & 0x3fu);
    switch (op) {
        case GGML_REEX_SFU_EXP2:
            c0u = ggml_reex_sfu_exp2_lut[lut_index][0];
            c1u = ggml_reex_sfu_exp2_lut[lut_index][1];
            c2u = ggml_reex_sfu_exp2_lut[lut_index][2];
            break;
        case GGML_REEX_SFU_LOG2:
            c0u = ggml_reex_sfu_log2_lut[lut_index][0];
            c1u = ggml_reex_sfu_log2_lut[lut_index][1];
            c2u = ggml_reex_sfu_log2_lut[lut_index][2];
            break;
        case GGML_REEX_SFU_RCP: {
            const uint8_t rcp_index = (uint8_t) (index & 0x7fu);
            c0u = ggml_reex_sfu_rcp_lut[rcp_index][0];
            c1u = ggml_reex_sfu_rcp_lut[rcp_index][1];
            c2u = ggml_reex_sfu_rcp_lut[rcp_index][2];
            break;
        }
        case GGML_REEX_SFU_SQRT:
            if (index & 0x40u) {
                c0u = ggml_reex_sfu_sqrt_odd_lut[lut_index][0];
                c1u = ggml_reex_sfu_sqrt_odd_lut[lut_index][1];
                c2u = ggml_reex_sfu_sqrt_odd_lut[lut_index][2];
            } else {
                c0u = ggml_reex_sfu_sqrt_even_lut[lut_index][0];
                c1u = ggml_reex_sfu_sqrt_even_lut[lut_index][1];
                c2u = ggml_reex_sfu_sqrt_even_lut[lut_index][2];
            }
            break;
        case GGML_REEX_SFU_RSQRT:
            if (index & 0x40u) {
                c0u = ggml_reex_sfu_rsqrt_odd_lut[lut_index][0];
                c1u = ggml_reex_sfu_rsqrt_odd_lut[lut_index][1];
                c2u = ggml_reex_sfu_rsqrt_odd_lut[lut_index][2];
            } else {
                c0u = ggml_reex_sfu_rsqrt_even_lut[lut_index][0];
                c1u = ggml_reex_sfu_rsqrt_even_lut[lut_index][1];
                c2u = ggml_reex_sfu_rsqrt_even_lut[lut_index][2];
            }
            break;
        case GGML_REEX_SFU_SIN:
        case GGML_REEX_SFU_COS:
            c0u = ggml_reex_sfu_sin_lut[lut_index][0];
            c1u = ggml_reex_sfu_sin_lut[lut_index][1];
            c2u = ggml_reex_sfu_sin_lut[lut_index][2];
            break;
#ifdef GGML_REEX_LUT_SFU_TANH
        case GGML_REEX_SFU_TANH:
        case GGML_REEX_SFU_SIGMOID:
            if (index & 0x80u) {
                const uint8_t far_index = (uint8_t) (index & 0x7fu);
                c0u = ggml_reex_sfu_tanh_far_lut[far_index][0];
                c1u = ggml_reex_sfu_tanh_far_lut[far_index][1];
                c2u = ggml_reex_sfu_tanh_far_lut[far_index][2];
            } else {
                c0u = ggml_reex_sfu_tanh_near_lut[lut_index][0];
                c1u = ggml_reex_sfu_tanh_near_lut[lut_index][1];
                c2u = ggml_reex_sfu_tanh_near_lut[lut_index][2];
            }
            break;
#endif
    }

    const ggml_reex_sfu_params params = ggml_reex_sfu_function_params(op);
    const int32_t c0 = params.c0_sign * (int32_t) c0u;
    const int32_t c1 = params.c1_sign * (int32_t) c1u;
    const int32_t c2 = params.c2_sign * (int32_t) c2u;

    const uint64_t xl2_full = (uint64_t) xl * (uint64_t) xl;
    const uint32_t xl2 = (uint32_t) ((xl2_full >> ggml_reex_sfu_shift0(params)) & 0x7fffu);
    const int64_t aligned1 = ((int64_t) c1 * (int64_t) xl) >> ggml_reex_sfu_shift1(params);
    const int64_t aligned2 = ((int64_t) c2 * (int64_t) xl2) >> ggml_reex_sfu_shift2(params);
    const uint32_t poly_result = (uint32_t) (((int64_t) c0 + aligned1 + aligned2) & 0x7ffffffll);

    switch (op) {
        case GGML_REEX_SFU_EXP2: {
            // int_part_floor can be 128 for negative inputs in (-128, -127],
            // so 127+out_exp is -1. The hardware C-model wraps that to exponent
            // 255 (NaN). llama.cpp must flush: exp2 underflow -> 0, overflow -> Inf.
            const int32_t exp_out_i = 127 + (int32_t) out_exp;
            if (exp_out_i <= 0) {
                return 0u;
            }
            if (exp_out_i >= 255) {
                return 0x7f800000u;
            }
            const uint32_t mant_out = (poly_result >> 2) & 0x7fffffu;
            return ((uint32_t) exp_out_i << 23) | mant_out;
        }
        case GGML_REEX_SFU_LOG2: {
            const bool     log_sign = (out_exp < 0);
            const uint64_t sum = ((uint64_t) (out_exp & 0xff) << 26) | poly_result;
            const uint64_t sum_abs = log_sign ? ((~sum + 1ull) & 0x3ffffffffull) : sum;
            const int      lzd = ggml_reex_sfu_clz64(sum_abs << 30);
            const uint8_t  exp_out = (uint8_t) ((134 - lzd) & 0xff);
            const uint32_t mant_out = (uint32_t) (((sum_abs << lzd) >> 10) & 0x7fffffu);
            return ((uint32_t) log_sign << 31) | ((uint32_t) exp_out << 23) | mant_out;
        }
        case GGML_REEX_SFU_RCP: {
            const int32_t exp_out_i = 126 - (int32_t) out_exp;
            if (exp_out_i <= 0) {
                return (uint32_t) out_sign << 31;
            }
            if (exp_out_i >= 255) {
                return ((uint32_t) out_sign << 31) | 0x7f800000u;
            }
            const uint32_t mant_out = (poly_result >> 2) & 0x7fffffu;
            return ((uint32_t) out_sign << 31) | ((uint32_t) exp_out_i << 23) | mant_out;
        }
        case GGML_REEX_SFU_SQRT: {
            const uint8_t  exp_out  = (uint8_t) ((127 + out_exp) & 0xff);
            const uint32_t mant_out = (poly_result >> 2) & 0x7fffffu;
            return ((uint32_t) exp_out << 23) | mant_out;
        }
        case GGML_REEX_SFU_RSQRT: {
            const uint8_t  exp_out  = (uint8_t) ((126 - out_exp) & 0xff);
            const uint32_t mant_out = (poly_result >> 2) & 0x7fffffu;
            return ((uint32_t) exp_out << 23) | mant_out;
        }
        case GGML_REEX_SFU_SIN:
        case GGML_REEX_SFU_COS:
            if ((poly_result >> 26) & 1u) {
                return ((uint32_t) out_sign << 31) | (0x7fu << 23);
            } else {
                const int      lzd = ggml_reex_sfu_clz64((uint64_t) poly_result << 38);
                const uint8_t  exp_out = (uint8_t) ((126 - lzd) & 0xff);
                const uint32_t mant_out = ((poly_result << lzd) >> 2) & 0x7fffffu;
                return ((uint32_t) out_sign << 31) | ((uint32_t) exp_out << 23) | mant_out;
            }
#ifdef GGML_REEX_LUT_SFU_TANH
        case GGML_REEX_SFU_TANH:
            return ggml_reex_sfu_compose_unit_interval(poly_result, out_sign);
        case GGML_REEX_SFU_SIGMOID: {
            const uint32_t one = 1u << 26;
            uint32_t p = ((poly_result >> 26) & 1u) ? one : poly_result;
            if (p > one) {
                p = one;
            }
            const uint32_t y = out_sign ? ((one - p) >> 1) : ((one + p) >> 1);
            return ggml_reex_sfu_compose_unit_interval(y, 0);
        }
#endif
    }
    return 0x7fffffffu;
}

GGML_REEX_SFU_FN float ggml_reex_sfu_eval(float x, ggml_reex_sfu_op op) {
    return ggml_reex_sfu_bits_to_f32(ggml_reex_sfu_eval_bits(ggml_reex_sfu_f32_to_bits(x), op));
}

// llama.cpp primitives. SFU hardware ops are exp2/log2/rcp/sqrt/rsqrt and
// sin(pi/2 * x)/cos(pi/2 * x); compose natural exp/log and radian sin/cos here.
GGML_REEX_SFU_FN float ggml_reex_sfu_expf(float x) {
    const float log2e = ggml_reex_sfu_bits_to_f32(0x3FB8AA3Bu);
#if defined(__CUDA_ARCH__)
    float y;
    asm("mul.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(x), "f"(log2e));
    return ggml_reex_sfu_eval(y, GGML_REEX_SFU_EXP2);
#else
    return ggml_reex_sfu_eval(x * log2e, GGML_REEX_SFU_EXP2);
#endif
}

GGML_REEX_SFU_FN float ggml_reex_sfu_logf(float x) {
    const float ln2 = ggml_reex_sfu_bits_to_f32(0x3F317218u);
    return ggml_reex_sfu_eval(x, GGML_REEX_SFU_LOG2) * ln2;
}

GGML_REEX_SFU_FN float ggml_reex_sfu_rcpf(float x) {
    return ggml_reex_sfu_eval(x, GGML_REEX_SFU_RCP);
}

GGML_REEX_SFU_FN float ggml_reex_sfu_sqrtf(float x) {
    return ggml_reex_sfu_eval(x, GGML_REEX_SFU_SQRT);
}

GGML_REEX_SFU_FN float ggml_reex_sfu_rsqrtf(float x) {
    return ggml_reex_sfu_eval(x, GGML_REEX_SFU_RSQRT);
}

GGML_REEX_SFU_FN float ggml_reex_sfu_sinf(float x) {
    const float inv_pi_2 = 0.636619772367581382256f; // 2/pi, same as SFUCore
    return ggml_reex_sfu_eval(x * inv_pi_2, GGML_REEX_SFU_SIN);
}

GGML_REEX_SFU_FN float ggml_reex_sfu_cosf(float x) {
    const float inv_pi_2 = 0.636619772367581382256f;
    return ggml_reex_sfu_eval(x * inv_pi_2, GGML_REEX_SFU_COS);
}

#ifdef GGML_REEX_LUT_SFU_TANH
GGML_REEX_SFU_FN float ggml_reex_sfu_tanhf(float x) {
    return ggml_reex_sfu_eval(x, GGML_REEX_SFU_TANH);
}

GGML_REEX_SFU_FN float ggml_reex_sfu_sigmoidf(float x) {
    return ggml_reex_sfu_eval(x, GGML_REEX_SFU_SIGMOID);
}
#endif

#undef GGML_REEX_SFU_FN
