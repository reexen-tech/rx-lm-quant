#pragma once

#ifdef GGML_REEX_LUT

// 本文件必须在 reex_lut.cuh 定义完所选 LUT 后包含，fast 路径需要调用其中的倒数接口。
#ifdef GGML_REEX_LUT_DIV_HIGH_PRECISION
#include "reex/ggml-reex-sfu-div.h"
#endif

// CUDA kernel 内 FP32 模型除法的统一 device 入口。接口始终同时接收 numerator 和
// denominator；宏只切换内部实现，调用点不需要了解 fast/high 的算法细节。
static __device__ __forceinline__ float ggml_cuda_div_reex(
        float numerator, float denominator) {
#ifdef GGML_REEX_LUT_DIV_HIGH_PRECISION
    // 高精度路径与 CPU 数值模型共用同一份硬件对齐算术核心。
    return ggml_reex_sfu_div_rn_f32(numerator, denominator);
#else
    // fast 路径保持原实现：查询所选倒数 LUT 后与 numerator 相乘。
    return numerator *
           ggml_cuda_reciprocal_lut_mixed_fp16_reex(denominator);
#endif
}

#endif
