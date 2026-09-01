"""Unit tests for PTQ4ViT core algorithm (no HF/timm/ImageNet dependency).

验证内容：
- 量化原语 round-trip 与相对优劣（twin < uniform on post-GELU）。
- PTQSL scale 搜索优于 MinMax 基线。
- Twin / SoS 变体在对应分布上优于均匀量化。
- 端到端：自建 mini-ViT 上 W8A8/W6A6/W4A4 fake-quant 的 logit 余弦与 argmax 一致性。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from vision_quant.ptq4vit import (
    Calibrator,
    GELU_NEG_MAX,
    MatMul,
    QuantLinear,
    QuantMatMul,
    SoSQuantMatMul,
    TwinQuantLinear,
    default_config,
    sos_quantize,
    twin_quantize,
    uniform_quantize,
    wrap_modules,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# 量化原语
# --------------------------------------------------------------------------- #


def test_uniform_roundtrip_small_error():
    torch.manual_seed(0)
    x = torch.randn(4, 128, device=DEV)
    s = x.abs().max() / 127
    xq = uniform_quantize(x, s, 8)
    assert (x - xq).abs().max() < s


def test_twin_beats_uniform_on_post_gelu():
    torch.manual_seed(0)
    gelu = F.gelu(torch.randn(8, 256, device=DEV) * 2)
    uni = uniform_quantize(gelu, gelu.abs().max() / 127, 8)
    tw = twin_quantize(gelu, gelu.max() / 127, GELU_NEG_MAX / 128, 8)
    assert (gelu - tw).pow(2).mean() < (gelu - uni).pow(2).mean()


def test_sos_search_beats_uniform_on_softmax_matmul():
    torch.manual_seed(0)
    scores = F.softmax(torch.randn(4, 8, 40, 40, device=DEV) * 4, dim=-1)
    V = torch.randn(4, 8, 40, 16, device=DEV)
    raw = scores @ V
    uni = (uniform_quantize(scores, scores.abs().max() / 127, 8)
           @ uniform_quantize(V, V.abs().max() / 127, 8))
    best = min(
        (scores @ V - sos_quantize(scores, 2.0 ** (-i), 8) @ V).pow(2).mean().item()
        for i in range(1, 12)
    )
    assert best < (raw - uni).pow(2).mean().item()


# --------------------------------------------------------------------------- #
# 模块级 PTQSL 搜索
# --------------------------------------------------------------------------- #


def _linear_cosine(module, x, raw_out):
    module.mode = "quant_forward"
    with torch.no_grad():
        q = module(x)
    return F.cosine_similarity(raw_out.flatten(), q.flatten(), dim=0).item()


def _minmax_linear_cos(weight, bias, x, raw_out, w_bit, a_bit):
    sw = weight.abs().max() / (2 ** (w_bit - 1) - 0.5)
    sa = x.abs().max() / (2 ** (a_bit - 1) - 0.5)
    wq = uniform_quantize(weight, sw, w_bit)
    xq = uniform_quantize(x, sa, a_bit)
    with torch.no_grad():
        out = F.linear(xq, wq, bias)
    return F.cosine_similarity(raw_out.flatten(), out.flatten(), dim=0).item()


def test_ptqsl_linear_beats_minmax():
    torch.manual_seed(42)
    dev = DEV
    lin = QuantLinear(192, 192, bias=True, metric="hessian", w_bit=8, a_bit=8).to(dev)
    x = torch.randn(16, 50, 192, device=dev)
    with torch.no_grad():
        raw = F.linear(x, lin.weight, lin.bias)
    lin.raw_input = x.cpu()
    lin.raw_out = raw.cpu()
    lin.raw_grad = (torch.randn_like(raw) * 0.01).cpu()
    lin.calibration_step2()
    assert _linear_cosine(lin, x, raw) > _minmax_linear_cos(lin.weight, lin.bias, x, raw, 8, 8)


def test_twin_linear_beats_uniform_on_gelu():
    torch.manual_seed(42)
    dev = DEV
    gelu = F.gelu(torch.randn(16, 50, 192, device=dev) * 2)
    tw = TwinQuantLinear(192, 192, bias=True, metric="hessian").to(dev)
    with torch.no_grad():
        raw = F.linear(gelu, tw.weight, tw.bias)
    tw.raw_input = gelu.cpu()
    tw.raw_out = raw.cpu()
    tw.raw_grad = (torch.randn_like(raw) * 0.01).cpu()
    tw.calibration_step2()

    uni = QuantLinear(192, 192, bias=True, metric="hessian").to(dev)
    uni.weight.data = tw.weight.data
    uni.bias.data = tw.bias.data
    uni.raw_input = gelu.cpu()
    uni.raw_out = raw.cpu()
    uni.raw_grad = (torch.randn_like(raw) * 0.01).cpu()
    uni.calibration_step2()
    assert _linear_cosine(tw, gelu, raw) > _linear_cosine(uni, gelu, raw)


def test_matmul_qk_search_runs():
    torch.manual_seed(0)
    dev = DEV
    Q = torch.randn(4, 8, 50, 24, device=dev)
    K = torch.randn(4, 8, 24, 50, device=dev)
    mm = QuantMatMul(metric="mse").to(dev)
    raw = Q @ K
    mm.raw_input = [Q.cpu(), K.cpu()]
    mm.raw_out = raw.cpu()
    mm.raw_grad = None
    mm.calibration_step2()
    assert F.cosine_similarity(raw.flatten(), mm(Q, K).flatten(), dim=0).item() > 0.999


# --------------------------------------------------------------------------- #
# 端到端 mini-ViT
# --------------------------------------------------------------------------- #


class _Attn(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.num_heads = heads
        self.scale = dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.matmul1 = MatMul()
        self.matmul2 = MatMul()

    def forward(self, x):
        B, N, C = x.shape
        q = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = q.unbind(0)
        a = self.matmul1(q, k.transpose(-2, -1)) * self.scale
        a = F.softmax(a, -1)
        x = self.matmul2(a, v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class _Block(nn.Module):
    def __init__(self, dim, heads, mlp):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _Attn(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp)
        self.fc2 = nn.Linear(mlp, dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class _MiniViT(nn.Module):
    def __init__(self, dim=192, heads=4, depth=2, mlp=384, ncls=10):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, 16, 16)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, 197, dim))
        self.blocks = nn.Sequential(*[_Block(dim, heads, mlp) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, ncls)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1) + self.pos
        return self.head(self.norm(self.blocks(x)[:, 0]))


def _train_brief(net, X, y, steps=30):
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(net(X), y).backward()
        opt.step()
    net.eval()


def _e2e(bits, metric):
    torch.manual_seed(0)
    net = _MiniViT().to(DEV)
    Xtr = torch.randn(128, 3, 224, 224, device=DEV)
    ytr = torch.randint(0, 10, (128,), device=DEV)
    _train_brief(net, Xtr, ytr)
    X = torch.randn(32, 3, 224, 224, device=DEV)
    with torch.no_grad():
        fp = net(X)

    torch.manual_seed(1)
    net2 = _MiniViT().to(DEV)
    net2.load_state_dict(net.state_dict())
    net2.eval()
    # sos=False: 随机训练的 mini-ViT attention 近似均匀（无峰值），SoS 不适用；
    # SoS 在 test_sos_search_beats_uniform_on_softmax_matmul 中用峰值分布单独验证。
    wrapped = wrap_modules(net2, default_config(bits, bits, metric=metric, sos=False))
    ds = TensorDataset(Xtr[:32].cpu(), ytr[:32].cpu())
    Calibrator(net2, wrapped, DataLoader(ds, batch_size=8), batch_size=2).calibrate()
    with torch.no_grad():
        qq = net2(X)
    cos = F.cosine_similarity(fp.flatten(), qq.flatten(), dim=0).item()
    agree = (fp.argmax(1) == qq.argmax(1)).float().mean().item()
    return cos, agree


def test_e2e_w8a8_near_lossless():
    cos, agree = _e2e(8, "hessian")
    assert cos > 0.999, cos
    assert agree > 0.95, agree


def test_e2e_w6a6_degrades_gracefully():
    cos, agree = _e2e(6, "hessian")
    assert cos > 0.99, cos


def test_e2e_w4a4_runs():
    cos, agree = _e2e(4, "hessian")
    assert cos > 0.95, cos
