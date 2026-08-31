#include "reex_fixed_quant_roundtrip.h"

#include "ggml-impl.h"

#include <math.h>

#ifndef GGML_REEX_BF16_SCALE
#error "REEX fixed quant roundtrip requires GGML_REEX_BF16_SCALE"
#endif

static int32_t reex_round_to_nearest_even(float x) {
    const float ax = fabsf(x);
    int32_t rounded = (int32_t) floorf(ax);
    const float fraction = ax - (float) rounded;
    if (fraction > 0.5f || (fraction == 0.5f && (rounded & 1) != 0)) {
        ++rounded;
    }
    return signbit(x) ? -rounded : rounded;
}

static float reex_bf16_scale_roundtrip(float scale) {
    return GGML_BF16_TO_FP32(GGML_FP32_TO_BF16(scale));
}

void reex_fixed_quant_roundtrip_f32_rows(
        const float * src,
        float       * dst,
        int64_t       ne0,
        int64_t       row_begin,
        int64_t       row_end,
        int           quant_bits) {
    const int32_t qmax = quant_bits == 8 ? 127 : 32767;

    for (int64_t row = row_begin; row < row_end; ++row) {
        const int64_t row_offset = row * ne0;
        for (int64_t block = 0; block < ne0; block += 64) {
            const int64_t block_size = ne0 - block < 64 ? ne0 - block : 64;
            float amax = 0.0f;
            for (int64_t i = 0; i < block_size; ++i) {
                amax = fmaxf(amax, fabsf(src[row_offset + block + i]));
            }

            const float scale = amax == 0.0f
                ? 0.0f
                : reex_bf16_scale_roundtrip(amax / (float) qmax);
            for (int64_t i = 0; i < block_size; ++i) {
                int32_t quant = scale == 0.0f
                    ? 0
                    : reex_round_to_nearest_even(src[row_offset + block + i] / scale);
                quant = quant < -qmax ? -qmax : (quant > qmax ? qmax : quant);
                dst[row_offset + block + i] = (float) quant * scale;
            }
        }
    }
}
