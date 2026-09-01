"""PTQ4ViT 量化原语（纯函数）。

三类量化器对应 ViT 中三种激活分布：

- ``uniform_quantize``：对称均匀量化，用于权重和常规激活。
- ``twin_quantize``：双区间量化，用于 post-GELU 等严重偏正态的激活；
  正半轴和负半轴各用独立 scale，避免负区间浪费精度。
- ``sos_quantize``：Split-of-Softmax，用于 post-Softmax 的 (0,1) 长尾分布；
  以 ``split`` 为界，高段直接映射到满量程，低段用均匀量化。

所有函数均为 fake-quant：``round(x/s)*s``，不修改输入。
"""

from __future__ import annotations

import torch

GELU_NEG_MAX = 0.16997124254703522


def uniform_quantize(x: torch.Tensor, interval: torch.Tensor, n_bits: int) -> torch.Tensor:
    r"""对称均匀 fake 量化。

    .. math::  \hat{x} = \operatorname{clip}(\lfloor x/s \rceil,\,-q,\,q-1)\cdot s

    其中 :math:`q = 2^{n\_bits-1}`，``interval`` 即 scale :math:`s`，可广播到 ``x``。
    """
    qmax = 2 ** (n_bits - 1)
    q = torch.round(x / interval).clamp(-qmax, qmax - 1)
    return q * interval


def twin_quantize(
    x: torch.Tensor,
    interval_pos: torch.Tensor,
    interval_neg: torch.Tensor,
    n_bits: int,
) -> torch.Tensor:
    r"""双区间 fake 量化（post-GELU）。

    正半轴用 ``interval_pos`` 量化到 :math:`[0, q-1]`，负半轴用 ``interval_neg``
    量化到 :math:`[-q, 0]`。两段非重叠，相加复原。

    ``interval_neg`` 通常固定为 ``GELU_NEG_MAX / q``（GELU 负侧渐近上界），
    只搜索 ``interval_pos``。
    """
    qmax = 2 ** (n_bits - 1)
    x_pos = torch.round(x / interval_pos).clamp(0, qmax - 1) * interval_pos
    x_neg = torch.round(x / interval_neg).clamp(-qmax, 0) * interval_neg
    return x_pos + x_neg


def sos_quantize(x: torch.Tensor, split: float, n_bits: int) -> torch.Tensor:
    r"""Split-of-Softmax fake 量化（post-Softmax）。

    输入 :math:`\in (0,1)`，以 ``split`` 为界分段：

    - 高段 :math:`[split, 1]`：线性映射到 :math:`[0, q-1]` 再还原，获得满分辨率。
    - 低段 :math:`[0, split]`：以 :math:`s_{low}=split/(q-1)` 做均匀量化。

    注意：与 PTQ4ViT 原实现一致，高/低段均用 ``clamp`` 而非掩码实现分段
    （越界值被钉到边界），二者相加在边界处会引入约 ``split`` 的偏置；
    该偏置由后续 scale 搜索在 matmul 输出上补偿。
    """
    qmax = 2 ** (n_bits - 1)
    x_high = torch.round(x.clamp(split, 1.0) * (qmax - 1)).clamp(0, qmax - 1) / (qmax - 1)
    s_low = split / (qmax - 1)
    x_low = torch.round(x.clamp(0.0, split) / s_low).clamp(0, qmax - 1) * s_low
    return x_high + x_low


def minmax_interval(x: torch.Tensor, n_bits: int, dim: int | None = None) -> torch.Tensor:
    r"""MinMax 初始 scale：:math:`\max|x| / (q-0.5)`。"""
    qmax = 2 ** (n_bits - 1)
    if dim is None:
        return x.abs().max() / (qmax - 0.5)
    return x.abs().amax(dim=dim, keepdim=True) / (qmax - 0.5)
