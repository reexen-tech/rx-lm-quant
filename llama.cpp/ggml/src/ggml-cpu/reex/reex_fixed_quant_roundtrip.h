#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Fake-quantize contiguous F32 rows along dimension 0. Each row uses
// independent block-64 scales, including a partial final block.
void reex_fixed_quant_roundtrip_f32_rows(
        const float * src,
        float       * dst,
        int64_t       ne0,
        int64_t       row_begin,
        int64_t       row_end,
        int           quant_bits);

#ifdef __cplusplus
}
#endif
