#ifdef GGML_REEX_LUT

#include "reex_div.h"

#include "reex_lut_normalized.h"

#ifdef GGML_REEX_LUT_DIV_HIGH_PRECISION
#include "reex/ggml-reex-sfu-div.h"
#endif

float ggml_div_lut_f32_REEX(float numerator, float denominator) {
#ifdef GGML_REEX_LUT_DIV_HIGH_PRECISION
    // 高精度路径调用 CPU/CUDA 共用的硬件对齐算术核心。
    return ggml_reex_sfu_div_rn_f32(numerator, denominator);
#else
    // fast 路径保持原实现：查询选定的倒数 LUT 后与 numerator 相乘。
    return numerator *
           ggml_reciprocal_lut_mixed_fp16_f32_REEX(denominator);
#endif
}

#endif
