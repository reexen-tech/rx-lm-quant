#pragma once

#ifdef GGML_REEX_LUT

// CPU 模型浮点除法的统一入口。
//
// GGML_REEX_LUT_DIV_HIGH_PRECISION 关闭：保持原有 numerator * reciprocal_LUT 路径；
// GGML_REEX_LUT_DIV_HIGH_PRECISION 打开：执行 DSP SFU + NR1 + exact-select 的 RN 除法。
// 调用点必须同时传入 numerator 和 denominator；高精度模式不能只广播分母倒数，
// 因为最终正确舍入选择依赖具体 numerator。
float ggml_div_lut_f32_REEX(float numerator, float denominator);

#endif
