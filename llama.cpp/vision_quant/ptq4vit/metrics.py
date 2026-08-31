"""相似度指标，用于 PTQSL grid search 中评估候选 scale 的优劣。

所有函数返回的相似度已沿最后一维（feature 维）归约，值越大越好。
``raw`` 为浮点参考输出，``sim`` 为量化后输出。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_VALID = {"cosine", "mse", "mae", "hessian"}


def compute_similarity(
    raw: torch.Tensor,
    sim: torch.Tensor,
    metric: str = "mse",
    grad: torch.Tensor | None = None,
) -> torch.Tensor:
    """计算 ``raw`` 与 ``sim`` 的逐行相似度，沿最后一维归约。

    - ``cosine``  ：余弦相似度。
    - ``mse``     ：负均方误差。
    - ``mae``     ：负平均绝对误差。
    - ``hessian`` ：负的 ``((g * (raw - sim)) ** 2)`` 均值，需提供 ``grad``。

    输入 ``raw``/``sim`` 形状一致；返回形状为去掉最后一维后的形状。
    """
    if metric == "cosine":
        return F.cosine_similarity(raw, sim, dim=-1)
    if metric == "mse":
        return -((raw - sim) ** 2).mean(dim=-1)
    if metric == "mae":
        return -(raw - sim).abs().mean(dim=-1)
    if metric == "hessian":
        if grad is None:
            raise ValueError("hessian metric 需要提供输出梯度 grad")
        g = grad.reshape_as(raw)
        return -((g * (raw - sim)) ** 2).mean(dim=-1)
    raise ValueError(f"未知 metric {metric!r}，可选 {sorted(_VALID)}")
