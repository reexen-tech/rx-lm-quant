"""PTQ4ViT 视觉 Transformer 训练后量化（核心算法）。

Phase 1：纯算法实现，可用 timm 标准 ViT 验证（复现论文 W8A8）。
Phase 2：适配 Qwen3VL 等多模态视觉塔（特征级 Hessian、merger 量化）。
"""

from .calibrator import Calibrator
from .metrics import compute_similarity
from .net_wrap import MatMul, default_config, insert_matmul_into_timm_attention, wrap_modules
from .quant_modules import (
    QuantConv2d,
    QuantLinear,
    QuantMatMul,
    SoSQuantMatMul,
    TwinQuantLinear,
)
from .quantizers import GELU_NEG_MAX, minmax_interval, sos_quantize, twin_quantize, uniform_quantize

__all__ = [
    "Calibrator",
    "GELU_NEG_MAX",
    "MatMul",
    "QuantConv2d",
    "QuantLinear",
    "QuantMatMul",
    "SoSQuantMatMul",
    "TwinQuantLinear",
    "compute_similarity",
    "default_config",
    "insert_matmul_into_timm_attention",
    "minmax_interval",
    "sos_quantize",
    "twin_quantize",
    "uniform_quantize",
    "wrap_modules",
]
