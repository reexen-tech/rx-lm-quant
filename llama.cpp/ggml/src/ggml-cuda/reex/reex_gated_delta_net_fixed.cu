#include "reex_gated_delta_net_fixed.cuh"

#ifdef GGML_REEX_LINEAR_ATTN_FIXED_SIM

#ifdef GGML_REEX_LUT
#include "reex_lut.cuh"
#endif

namespace {

__device__ __forceinline__ float bf16_roundtrip(float value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat162float(__float2bfloat16(value));
#else
    union {
        float    f;
        uint32_t u;
    } bits = { value };
    bits.u += 0x7fffu + ((bits.u >> 16) & 1u);
    bits.u &= 0xffff0000u;
    return bits.f;
#endif
}

__device__ __forceinline__ float step_roundtrip(float value) {
#if defined(GGML_REEX_BF16_PIPELINE) || defined(GGML_REEX_GDN_STEP_BF16)
    return bf16_roundtrip(value);
#else
    return value;
#endif
}

__device__ __forceinline__ float fixed_exp(float value) {
#ifdef GGML_REEX_LUT
    return step_roundtrip(ggml_cuda_exp_lut_mixed_fp16_reex(step_roundtrip(value)));
#else
    return step_roundtrip(expf(step_roundtrip(value)));
#endif
}

__device__ __forceinline__ int quant_code(float value, float scale, int qmax) {
    if (scale == 0.0f) {
        return 0;
    }
    return max(-qmax, min(qmax, __float2int_rn(value / scale)));
}

template<int N>
__device__ __forceinline__ void quantize_local(float (&values)[N], int (&codes)[N], float (&scales)[(N + 63) / 64], int qmax) {
#pragma unroll
    for (int begin = 0; begin < N; begin += 64) {
        float amax = 0.0f;
#pragma unroll
        for (int i = begin; i < min(begin + 64, N); ++i) {
            amax = fmaxf(amax, fabsf(values[i]));
        }
        const float scale = amax == 0.0f ? 0.0f : bf16_roundtrip(amax / (float) qmax);
        scales[begin / 64] = scale;
#pragma unroll
        for (int i = begin; i < min(begin + 64, N); ++i) {
            const int quant = quant_code(values[i], scale, qmax);
            codes[i]  = quant;
            values[i] = (float) quant * scale;
        }
    }
}

// Every caller supplies one real logical vector in shared memory. Thread zero performs
// the deliberately slow serial reduction so partial blocks and tie behavior are exact.
template<int N>
__device__ __forceinline__ void quantize_shared(float * values, int qmax) {
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int begin = 0; begin < N; begin += 64) {
            float amax = 0.0f;
#pragma unroll
            for (int i = begin; i < min(begin + 64, N); ++i) {
                amax = fmaxf(amax, fabsf(values[i]));
            }
            const float scale = amax == 0.0f ? 0.0f : bf16_roundtrip(amax / (float) qmax);
#pragma unroll
            for (int i = begin; i < min(begin + 64, N); ++i) {
                const int quant = quant_code(values[i], scale, qmax);
                values[i] = (float) quant * scale;
            }
        }
    }
    __syncthreads();
}

template<int N>
__device__ __forceinline__ void quantize_shared(
        float * values, int * codes, float * scales, int qmax) {
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int begin = 0; begin < N; begin += 64) {
            float amax = 0.0f;
#pragma unroll
            for (int i = begin; i < min(begin + 64, N); ++i) {
                amax = fmaxf(amax, fabsf(values[i]));
            }
            const float scale = amax == 0.0f ? 0.0f : bf16_roundtrip(amax / (float) qmax);
            scales[begin / 64] = scale;
#pragma unroll
            for (int i = begin; i < min(begin + 64, N); ++i) {
                const int quant = quant_code(values[i], scale, qmax);
                codes[i]  = quant;
                values[i] = (float) quant * scale;
            }
        }
    }
    __syncthreads();
}

template<int N>
__device__ __forceinline__ float integer_dot(
        const int * a, const float * scale_a,
        const int * b, const float * scale_b) {
    float sum = 0.0f;
#pragma unroll
    for (int begin = 0; begin < N; begin += 64) {
        int32_t acc = 0;
#pragma unroll
        for (int i = begin; i < min(begin + 64, N); ++i) {
            acc += a[i] * b[i];
        }
        sum += (float) acc * scale_a[begin / 64] * scale_b[begin / 64];
    }
    return sum;
}

template<int N>
__device__ __forceinline__ float gated_state_dot(
        const float (&state_col)[N],
        const float * gate, const int * key_codes, const float * key_scales, int qmax_s) {
    float sum = 0.0f;
#pragma unroll
    for (int begin = 0; begin < N; begin += 64) {
        float amax = 0.0f;
#pragma unroll
        for (int i = begin; i < min(begin + 64, N); ++i) {
            amax = fmaxf(amax, fabsf(gate[i] * state_col[i]));
        }
        const float gs_scale = amax == 0.0f ? 0.0f : bf16_roundtrip(amax / (float) qmax_s);
        int32_t acc = 0;
#pragma unroll
        for (int i = begin; i < min(begin + 64, N); ++i) {
            acc += quant_code(gate[i] * state_col[i], gs_scale, qmax_s) * key_codes[i];
        }
        sum += (float) acc * gs_scale * key_scales[begin / 64];
    }
    return sum;
}

template<int S_v, bool KDA, bool keep_rs>
__global__ void gated_delta_net_fixed_kernel(
        const float * q, const float * k, const float * v,
        const float * g, const float * beta, const float * curr_state,
        float * dst, float * state,
        int64_t H, int64_t n_tokens,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float output_scale, int64_t state_slot_stride, int K,
        int qmax_s, int qmax_v, int qmax_d) {
    const int col      = threadIdx.x;
    const int h_idx    = blockIdx.x;
    const int sequence = blockIdx.y;
    const int iq1      = h_idx % neqk1;
    const int iq3      = sequence / rq3;

    __shared__ float key[S_v];
    __shared__ float query[S_v];
    __shared__ float gate[S_v];
    __shared__ float beta_vec[S_v];
    __shared__ float main_activation[S_v];
    __shared__ float intermediate[S_v];
    __shared__ int   key_codes[S_v];
    __shared__ int   query_codes[S_v];
    __shared__ float key_scales[(S_v + 63) / 64];
    __shared__ float query_scales[(S_v + 63) / 64];

    float state_col[S_v];
    int   state_codes[S_v];
    float state_scales[(S_v + 63) / 64];
    const int64_t state_in_offset = (sequence * H + h_idx) * S_v * S_v + col * S_v;
#pragma unroll
    for (int row = 0; row < S_v; ++row) {
        state_col[row] = step_roundtrip(curr_state[state_in_offset + row]);
    }
    quantize_local(state_col, state_codes, state_scales, qmax_s);

    float * attn = dst + (sequence * n_tokens * H + h_idx) * S_v;
    state += (sequence * H + h_idx) * S_v * S_v;

    for (int t = 0; t < n_tokens; ++t) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;
        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;

        key[col]   = step_roundtrip(k_t[col]);
        query[col] = step_roundtrip(q_t[col]);
        quantize_shared<S_v>(key,   key_codes,   key_scales, 127);
        quantize_shared<S_v>(query, query_codes, query_scales, 127);

        beta_vec[col] = step_roundtrip(beta[gb_offset]);
        quantize_shared<S_v>(beta_vec, 127);

        if constexpr (KDA) {
            gate[col] = fixed_exp(g[gb_offset * S_v + col]);
        } else {
            gate[col] = fixed_exp(g[gb_offset]);
        }
        quantize_shared<S_v>(gate, 127);

        float kv = 0.0f;
        if constexpr (KDA) {
            kv = gated_state_dot(state_col, gate, key_codes, key_scales, qmax_s);
        } else {
            kv = integer_dot<S_v>(state_codes, state_scales, key_codes, key_scales);
        }
        intermediate[col] = step_roundtrip(kv);
        quantize_shared<S_v>(intermediate, qmax_s);
        kv = intermediate[col];

        main_activation[col] = step_roundtrip(v_t[col]);
        quantize_shared<S_v>(main_activation, qmax_v);

        if constexpr (!KDA) {
            intermediate[col] = step_roundtrip(gate[col] * kv);
            quantize_shared<S_v>(intermediate, qmax_d);
        }
        const float prediction = KDA ? kv : intermediate[col];

        intermediate[col] = step_roundtrip(main_activation[col] - prediction);
        quantize_shared<S_v>(intermediate, qmax_d);
        const float residual = intermediate[col];

        intermediate[col] = step_roundtrip(residual * beta_vec[col]);
        quantize_shared<S_v>(intermediate, qmax_d);
        const float delta = intermediate[col];

#pragma unroll
        for (int row = 0; row < S_v; ++row) {
            const float state_new = gate[KDA ? row : col] * state_col[row] + key[row] * delta;
            state_col[row] = step_roundtrip(state_new);
        }
        quantize_local(state_col, state_codes, state_scales, qmax_s);

        float attn_col = integer_dot<S_v>(state_codes, state_scales, query_codes, query_scales);
        attn[col] = step_roundtrip(step_roundtrip(attn_col) * step_roundtrip(output_scale));
        attn += S_v * H;

        if constexpr (keep_rs) {
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * snapshot = state + target_slot * state_slot_stride;
#pragma unroll
                for (int row = 0; row < S_v; ++row) {
                    snapshot[col * S_v + row] = state_col[row];
                }
            }
        }
    }

    if constexpr (!keep_rs) {
#pragma unroll
        for (int row = 0; row < S_v; ++row) {
            state[col * S_v + row] = state_col[row];
        }
    }
}

template<int S_v, bool KDA, bool keep_rs>
void launch_fixed(
        const float * q, const float * k, const float * v,
        const float * g, const float * beta, const float * curr_state,
        float * dst, float * state,
        int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float output_scale, int64_t state_slot_stride, int K,
        int qmax_s, int qmax_v, int qmax_d, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params params(dim3(H, n_seqs, 1), dim3(S_v, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(gated_delta_net_fixed_kernel<S_v, KDA, keep_rs>, params,
        q, k, v, g, beta, curr_state, dst, state, H, n_tokens,
        sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3,
        output_scale, state_slot_stride, K, qmax_s, qmax_v, qmax_d);
}

template<bool KDA, bool keep_rs>
void dispatch_size(
        int64_t S_v,
        const float * q, const float * k, const float * v,
        const float * g, const float * beta, const float * curr_state,
        float * dst, float * state,
        int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float output_scale, int64_t state_slot_stride, int K,
        int qmax_s, int qmax_v, int qmax_d, cudaStream_t stream) {
#define REEX_GDN_FIXED_CASE(N) \
    case N: launch_fixed<N, KDA, keep_rs>(q, k, v, g, beta, curr_state, dst, state, \
        H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3, \
        output_scale, state_slot_stride, K, qmax_s, qmax_v, qmax_d, stream); break
    switch (S_v) {
        REEX_GDN_FIXED_CASE(16);
        REEX_GDN_FIXED_CASE(32);
        REEX_GDN_FIXED_CASE(64);
        REEX_GDN_FIXED_CASE(128);
        default: GGML_ABORT("unsupported fixed GDN state width");
    }
#undef REEX_GDN_FIXED_CASE
}

} // namespace

void ggml_cuda_op_reex_gated_delta_net_fixed(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        float * state_cache,
        int64_t state_slot_stride) {
    const ggml_tensor * src_q     = dst->src[0];
    const ggml_tensor * src_k     = dst->src[1];
    const ggml_tensor * src_v     = dst->src[2];
    const ggml_tensor * src_g     = dst->src[3];
    const ggml_tensor * src_beta  = dst->src[4];
    const ggml_tensor * src_state = dst->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];
    const int64_t neqk1    = src_q->ne[1];
    const int64_t rq3      = src_v->ne[3] / src_q->ne[3];
    const int K            = ggml_get_op_params_i32(dst, 0);
    const bool kda         = src_g->ne[0] == S_v;
    auto qmax_from_bits = [](int bits) {
        if (bits == 0) {
            bits = 8;
        }
        GGML_ASSERT(bits == 8 || bits == 16);
        return bits == 16 ? 32767 : 127;
    };
    // mark() writes S/V=8, δ=16. Fused kernel follows those op params.
    const int qmax_s = qmax_from_bits(ggml_get_op_params_i32(dst, 9));
    const int qmax_v = qmax_from_bits(ggml_get_op_params_i32(dst, 10));
    const int qmax_d = qmax_from_bits(ggml_get_op_params_i32(dst, 11));

    float * dst_data = (float *) dst->data;
    float * state = state_cache != nullptr ?
        state_cache : dst_data + S_v * H * n_tokens * n_seqs;
    if (state_slot_stride == 0) {
        state_slot_stride = S_v * S_v * H * n_seqs;
    }

    const auto dispatch = [&](auto kda_tag, auto keep_tag) {
        dispatch_size<decltype(kda_tag)::value, decltype(keep_tag)::value>(
            S_v,
            (const float *) src_q->data, (const float *) src_k->data, (const float *) src_v->data,
            (const float *) src_g->data, (const float *) src_beta->data, (const float *) src_state->data,
            dst_data, state, H, n_tokens, n_seqs,
            src_q->nb[1] / sizeof(float), src_q->nb[2] / sizeof(float), src_q->nb[3] / sizeof(float),
            src_v->nb[1] / sizeof(float), src_v->nb[2] / sizeof(float), src_v->nb[3] / sizeof(float),
            src_beta->nb[1] / sizeof(float), src_beta->nb[2] / sizeof(float), src_beta->nb[3] / sizeof(float),
            neqk1, rq3, 1.0f / sqrtf((float) S_v), state_slot_stride, K, qmax_s, qmax_v, qmax_d, ctx.stream());
    };

    if (kda) {
        K > 1 ? dispatch(std::true_type{}, std::true_type{}) : dispatch(std::true_type{}, std::false_type{});
    } else {
        K > 1 ? dispatch(std::false_type{}, std::true_type{}) : dispatch(std::false_type{}, std::false_type{});
    }
}

#endif
