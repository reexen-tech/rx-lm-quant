"""配置驱动的量化模块包装。

把模型中的 ``nn.Conv2d`` / ``nn.Linear`` / 自定义 ``MatMul`` 替换为对应的
量化模块。替换依据是模块的叶名（``name.rsplit('.', 1)[-1]``）到量化配置的映射，
因此不写死任何模型库——只要模型的层命名遵循 ViT 惯例（``qkv``/``proj``/
``fc1``/``fc2``/``head``/``matmul1``/``matmul2``）即可。

对 timm 的 ``Attention``，需先把 ``q @ k`` / ``attn @ v`` 替换为 ``MatMul`` 模块
（见 :func:`insert_matmul_into_timm_attention`），否则 attention 内部的矩阵乘
无法被包装。
"""

from __future__ import annotations

from types import MethodType

import torch
import torch.nn as nn

from .quant_modules import QuantConv2d, QuantLinear, QuantMatMul, SoSQuantMatMul, TwinQuantLinear

LEAF_TYPES = {
    "qkv": "linear_qkv",
    "proj": "linear_proj",
    "fc1": "linear_fc1",
    "fc2": "linear_fc2",
    "head": "linear_head",
    "reduction": "linear_reduction",
    "matmul1": "matmul_qk",
    "matmul2": "matmul_scorev",
}

_DEFAULT_KW = dict(
    metric="hessian", search_round=3, eq_alpha=0.01, eq_beta=1.2,
    eq_n=100, parallel_eq_n=10,
)


class MatMul(nn.Module):
    """可被包装的矩阵乘占位模块。"""

    def forward(self, A, B):
        return A @ B


def default_config(w_bit: int = 8, a_bit: int = 8, conv_a_bit: int = 32, sos: bool = True, **overrides) -> dict:
    """构造 PTQ4ViT 默认配置。

    - qkv/proj/fc1/head：均匀量化（qkv 用 n_V=3 适配 q/k/v 拼接）。
    - fc2（post-GELU）：TwinQuantLinear。
    - matmul1（Q@K）：均匀 MatMul。
    - matmul2（scores@V，post-Softmax）：``sos=True`` 时用 SoSQuantMatMul（适合
      峰值 attention）；``sos=False`` 时退化为均匀 MatMul（适合非峰值 attention
      或无真实数据的单元/集成测试）。
    - patch embed Conv2d：仅权重量化（``conv_a_bit=32`` 关闭激活量化）。
    """
    kw = {**_DEFAULT_KW, **overrides}
    mm2_cls = SoSQuantMatMul if sos else QuantMatMul
    return {
        "linear_qkv": dict(cls=QuantLinear, w_bit=w_bit, a_bit=a_bit, n_V=3, **kw),
        "linear_proj": dict(cls=QuantLinear, w_bit=w_bit, a_bit=a_bit, **kw),
        "linear_fc1": dict(cls=QuantLinear, w_bit=w_bit, a_bit=a_bit, **kw),
        "linear_fc2": dict(cls=TwinQuantLinear, w_bit=w_bit, a_bit=a_bit, **kw),
        "linear_head": dict(cls=QuantLinear, w_bit=w_bit, a_bit=a_bit, **kw),
        "linear_reduction": dict(cls=QuantLinear, w_bit=w_bit, a_bit=a_bit, **kw),
        "matmul_qk": dict(cls=QuantMatMul, A_bit=a_bit, B_bit=a_bit, **kw),
        "matmul_scorev": dict(cls=mm2_cls, A_bit=a_bit, B_bit=a_bit, **kw),
        "conv": dict(cls=QuantConv2d, w_bit=w_bit, a_bit=conv_a_bit, **kw),
    }


def insert_matmul_into_timm_attention(net):
    """把 timm ``Attention.forward`` 中的 ``@`` 替换为可包装的 ``MatMul`` 模块。

    需在 :func:`wrap_modules` 之前调用。仅影响 timm ``vision_transformer.Attention``
    和 ``swin_transformer.WindowAttention``。
    """
    from timm.models.vision_transformer import Attention

    def attn_forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = self.matmul1(q, k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = self.matmul2(attn, v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    for _, m in net.named_modules():
        if isinstance(m, Attention):
            setattr(m, "matmul1", MatMul())
            setattr(m, "matmul2", MatMul())
            m.forward = MethodType(attn_forward, m)
    return net


def wrap_modules(net, config: dict) -> dict:
    """遍历 ``net``，按叶名替换 Conv2d/Linear/MatMul 为量化模块。

    返回 ``{qualified_name: quant_module}``，按 ``named_modules`` 顺序排列。
    """
    wrapped = {}
    module_dict = {}
    for name, m in net.named_modules():
        module_dict[name] = m

    for name, m in list(net.named_modules()):
        leaf = name.rsplit(".", 1)[-1]
        parent_name = name[: name.rfind(".")] if "." in name else ""
        parent = module_dict.get(parent_name)
        if parent is None:
            continue

        new = None
        if isinstance(m, nn.Conv2d):
            spec = config["conv"]
            new = spec["cls"](m.in_channels, m.out_channels, m.kernel_size, m.stride,
                              m.padding, m.dilation, m.groups, m.bias is not None,
                              m.padding_mode, **{k: v for k, v in spec.items() if k != "cls"})
            new.weight.data = m.weight.data
            new.bias = m.bias
        elif isinstance(m, nn.Linear):
            key = LEAF_TYPES.get(leaf)
            if key is None or key not in config:
                continue
            spec = config[key]
            new = spec["cls"](m.in_features, m.out_features, m.bias is not None,
                              **{k: v for k, v in spec.items() if k != "cls"})
            new.weight.data = m.weight.data
            new.bias = m.bias
        elif isinstance(m, MatMul):
            key = LEAF_TYPES.get(leaf)
            if key is None or key not in config:
                continue
            spec = config[key]
            new = spec["cls"](**{k: v for k, v in spec.items() if k != "cls"})

        if new is not None:
            attr = name.rsplit(".", 1)[-1]
            setattr(parent, attr, new)
            wrapped[name] = new
    print(f"wrapped {len(wrapped)} modules")
    return wrapped
