"""PTQ4ViT 量化模块：Linear / MatMul / Conv2d 的 fake-quant 包装。

每个模块拥有三种行为，由 ``mode`` 控制：

- ``"raw"``          ：浮点直通（校准时收集参考 I/O，评估前的原始前向）。
- ``"quant_forward"``：用校准得到的 interval 执行 fake-quant 前向。

校准数据（``raw_input``/``raw_out``/``raw_grad``）由 ``calibrator`` 通过 hook
注入；``calibration_step2()`` 据此离线搜索最优 weight/activation interval
（PTQSL：在 ``[alpha, beta]`` 网格上交替搜索 W 与 A 的 scale）。

形状契约严格对齐 PTQ4ViT 原始实现：
- 权重搜索时 raw_out 拆成 n_V 段并插入候选维：``[..., 1, n_V, crb_rows]``；
- 候选输出经 ``_split_candidates_v`` 拆成 ``[..., n_cand, n_V, crb_rows]``。
两者按候选维广播后计算逐行相似度。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import compute_similarity
from .quantizers import GELU_NEG_MAX, sos_quantize, twin_quantize, uniform_quantize


def _grid(alpha, beta, n, device, dtype):
    return torch.linspace(alpha, beta, n + 1, device=device, dtype=dtype)


# =====================================================================================
# Linear
# =====================================================================================


class QuantLinear(nn.Linear):
    """均匀对称量化的 Linear，含 PTQSL scale 搜索。

    权重 per-(V,H) 分块对称量化；激活 per-``n_a`` 分块对称量化。
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        w_bit: int = 8,
        a_bit: int = 8,
        metric: str = "hessian",
        search_round: int = 3,
        eq_alpha: float = 0.01,
        eq_beta: float = 1.2,
        eq_n: int = 100,
        parallel_eq_n: int = 10,
        n_V: int = 1,
        n_H: int = 1,
        n_a: int = 1,
        bias_correction: bool = True,
        mode: str = "raw",
    ):
        super().__init__(in_features, out_features, bias=bias)
        self._setup_quant(
            w_bit, a_bit, metric, search_round, eq_alpha, eq_beta, eq_n,
            parallel_eq_n, n_V, n_H, n_a, bias_correction, mode,
        )

    def _setup_quant(self, w_bit, a_bit, metric, search_round, eq_alpha, eq_beta, eq_n,
                     parallel_eq_n, n_V, n_H, n_a, bias_correction, mode):
        self.w_bit = w_bit
        self.a_bit = a_bit
        self.metric = metric
        self.search_round = search_round
        self.eq_alpha = eq_alpha
        self.eq_beta = eq_beta
        self.eq_n = eq_n
        self.parallel_eq_n = parallel_eq_n
        self.n_V = n_V
        self.n_H = n_H
        self.n_a = n_a
        self.bias_correction = bias_correction
        self.mode = mode
        self.calibrated = False
        self.raw_input = None
        self.raw_out = None
        self.raw_grad = None
        self.crb_rows = self.out_features // n_V
        self.crb_cols = self.in_features // n_H
        self.crb_acts = self.in_features // n_a
        self.w_qmax = 2 ** (w_bit - 1)
        self.a_qmax = 2 ** (a_bit - 1)
        self.w_interval = None
        self.a_interval = None

    def forward(self, x):
        if self.mode == "raw":
            return F.linear(x, self.weight, self.bias)
        return self.quant_forward(x)

    def quant_forward(self, x):
        return F.linear(self.quant_input(x), self.quant_weight(), self.bias)

    def quant_weight(self):
        w = self.weight.view(self.n_V, self.crb_rows, self.n_H, self.crb_cols)
        return uniform_quantize(w, self.w_interval, self.w_bit).view(
            self.out_features, self.in_features
        )

    def quant_input(self, x):
        x_c = torch.cat(torch.chunk(x.unsqueeze(-2), self.n_a, dim=-1), dim=-2)
        return uniform_quantize(x_c, self.a_interval, self.a_bit).reshape_as(x)

    def _init_weight_interval(self):
        w = self.weight.view(self.n_V, self.crb_rows, self.n_H, self.crb_cols)
        self.w_interval = w.abs().amax(dim=[1, 3], keepdim=True) / (self.w_qmax - 0.5)

    def _init_activation_interval(self, raw_in):
        n_orig = raw_in.dim()
        x = raw_in.view(*raw_in.shape[:-1], self.n_a, self.crb_acts)
        dims = list(range(n_orig - 1)) + [-1]
        self.a_interval = (
            x.abs().amax(dim=dims, keepdim=False).unsqueeze(-1) / (self.a_qmax - 0.5)
        )

    def calibration_step2(self):
        dev = self.weight.device
        raw_in = self.raw_input.to(dev)
        raw_out = self.raw_out.to(dev)
        grad = self.raw_grad.to(dev) if self.raw_grad is not None else None

        self._init_weight_interval()
        self._init_activation_interval(raw_in)

        raw_out_w = self._shape_raw_out_for_weight(raw_out)
        raw_out_a = raw_out.unsqueeze(-2)

        w_cand = (_grid(self.eq_alpha, self.eq_beta, self.eq_n, dev, self.weight.dtype)
                  .view(-1, 1, 1, 1, 1) * self.w_interval.unsqueeze(0))
        a_cand = (_grid(self.eq_alpha, self.eq_beta, self.eq_n, dev, self.weight.dtype)
                  .view(1, 1, -1) * self.a_interval.unsqueeze(-1))

        for _ in range(self.search_round):
            self._search_weight(raw_in, w_cand, raw_out_w, grad)
            self._search_activation(raw_in, a_cand, raw_out_a, grad)

        self.calibrated = True
        self.raw_input = self.raw_out = self.raw_grad = None
        if self.bias_correction and self.bias is not None:
            self._bias_correction(raw_in)

    def _shape_raw_out_for_weight(self, raw_out):
        x = raw_out.unsqueeze(-2)
        x = torch.cat(torch.chunk(x.unsqueeze(-2), self.n_V, dim=-1), dim=-2)
        return x

    def _split_candidates_v(self, out_sim, n_cand):
        out_sim = torch.cat(torch.chunk(out_sim.unsqueeze(-2), n_cand, dim=-1), dim=-2)
        out_sim = torch.cat(torch.chunk(out_sim.unsqueeze(-2), self.n_V, dim=-1), dim=-2)
        return out_sim

    def _search_weight(self, x, candidates, raw_out_w, grad):
        tmp = self.w_interval.unsqueeze(0)
        x_sim = self.quant_input(x)
        for h in range(self.n_H):
            sims = []
            for p_st in range(0, self.eq_n + 1, self.parallel_eq_n):
                p_ed = min(self.eq_n + 1, p_st + self.parallel_eq_n)
                cur = tmp.repeat(p_ed - p_st, 1, 1, 1, 1)
                cur[:, :, :, h : h + 1, :] = candidates[p_st:p_ed, :, :, h : h + 1, :]
                w = self.weight.view(self.n_V, self.crb_rows, self.n_H, self.crb_cols).unsqueeze(0)
                w_sim = uniform_quantize(w, cur, self.w_bit).reshape(-1, self.in_features)
                bias_sim = self.bias.repeat(p_ed - p_st) if self.bias is not None else None
                out_sim = F.linear(x_sim, w_sim, bias_sim)
                out_sim = self._split_candidates_v(out_sim, p_ed - p_st)
                sim = compute_similarity(raw_out_w, out_sim, self.metric, grad)
                sim = sim.mean(dim=list(range(sim.dim() - 2)))
                sims.append(sim)
            sims = torch.cat(sims, dim=0)
            best = sims.argmax(dim=0).reshape(1, -1, 1, 1, 1)
            tmp[:, :, :, h : h + 1, :] = torch.gather(
                candidates[:, :, :, h : h + 1, :], 0,
                best.expand(-1, self.n_V, 1, 1, 1),
            )
        self.w_interval = tmp.squeeze(0)

    def _search_activation(self, x, candidates, raw_out_a, grad):
        tmp = self.a_interval.unsqueeze(-1)
        w_sim, bias_sim = self.quant_weight(), self.bias
        for a in range(self.n_a):
            sims = []
            for p_st in range(0, self.eq_n + 1, self.parallel_eq_n):
                p_ed = min(self.eq_n + 1, p_st + self.parallel_eq_n)
                cur = tmp.repeat(1, 1, p_ed - p_st)
                cur[a : a + 1, :, :] = candidates[a : a + 1, :, p_st:p_ed]
                x_c = torch.cat(torch.chunk(x.unsqueeze(-2), self.n_a, dim=-1), dim=-2).unsqueeze(-1)
                x_sim = uniform_quantize(x_c, cur, self.a_bit)
                x_sim = x_sim.permute(*list(range(x_sim.dim() - 3)), -1, -3, -2).reshape(
                    *x.shape[:-1], p_ed - p_st, self.in_features
                )
                out_sim = F.linear(x_sim, w_sim, bias_sim)
                sim = compute_similarity(raw_out_a, out_sim, self.metric, grad)
                sim = sim.mean(dim=list(range(sim.dim() - 1)))
                sims.append(sim)
            sims = torch.cat(sims, dim=0)
            best = sims.argmax(dim=0, keepdim=True).reshape(1, 1, -1)
            tmp[a : a + 1, :, :] = torch.gather(candidates[a : a + 1, :, :], 2, best)
        self.a_interval = tmp.squeeze(-1)

    def _bias_correction(self, raw_in):
        with torch.no_grad():
            x_sim = self.quant_input(raw_in)
            w_sim = self.quant_weight()
            eps = F.linear(x_sim, w_sim - self.weight.data, None)
            eps = eps.mean(dim=tuple(range(eps.dim() - 1)))
            self.bias.data -= eps
            self.bias_correction = False


class TwinQuantLinear(QuantLinear):
    """post-GELU 双区间量化的 Linear。

    正半轴 scale 搜索；负半轴 scale 固定为 ``GELU_NEG_MAX / q``。
    """

    def _init_activation_interval(self, raw_in):
        n_orig = raw_in.dim()
        x = raw_in.view(*raw_in.shape[:-1], self.n_a, self.crb_acts)
        dims = list(range(n_orig - 1)) + [-1]
        pos = x.amax(dim=dims, keepdim=False).unsqueeze(-1) / (self.a_qmax - 0.5)
        self.a_interval = pos
        self.a_neg_interval = torch.full_like(pos[:1, :], GELU_NEG_MAX / self.a_qmax)

    def quant_input(self, x):
        x_c = torch.cat(torch.chunk(x.unsqueeze(-2), self.n_a, dim=-1), dim=-2)
        return twin_quantize(x_c, self.a_interval, self.a_neg_interval, self.a_bit).reshape_as(x)

    def _search_activation(self, x, candidates, raw_out_a, grad):
        tmp = self.a_interval.unsqueeze(-1)
        w_sim, bias_sim = self.quant_weight(), self.bias
        neg = self.a_neg_interval
        for a in range(self.n_a):
            sims = []
            for p_st in range(0, self.eq_n + 1, self.parallel_eq_n):
                p_ed = min(self.eq_n + 1, p_st + self.parallel_eq_n)
                cur = tmp.repeat(1, 1, p_ed - p_st)
                cur[a : a + 1, :, :] = candidates[a : a + 1, :, p_st:p_ed]
                x_c = torch.cat(torch.chunk(x.unsqueeze(-2), self.n_a, dim=-1), dim=-2).unsqueeze(-1)
                x_pos = torch.round(x_c / cur).clamp(0, self.a_qmax - 1) * cur
                x_neg = torch.round(x_c / neg).clamp(-self.a_qmax, 0) * neg
                x_sim = (x_pos + x_neg)
                x_sim = x_sim.permute(*list(range(x_sim.dim() - 3)), -1, -3, -2).reshape(
                    *x.shape[:-1], p_ed - p_st, self.in_features
                )
                out_sim = F.linear(x_sim, w_sim, bias_sim)
                sim = compute_similarity(raw_out_a, out_sim, self.metric, grad)
                sim = sim.mean(dim=list(range(sim.dim() - 1)))
                sims.append(sim)
            sims = torch.cat(sims, dim=0)
            best = sims.argmax(dim=0, keepdim=True).reshape(1, 1, -1)
            tmp[a : a + 1, :, :] = torch.gather(candidates[a : a + 1, :, :], 2, best)
        self.a_interval = tmp.squeeze(-1)


# =====================================================================================
# MatMul (Q@K, scores@V)
# =====================================================================================


class QuantMatMul(nn.Module):
    """均匀量化的 MatMul。``forward(A, B)`` 计算 ``A @ B``。"""

    def __init__(
        self,
        A_bit: int = 8,
        B_bit: int = 8,
        metric: str = "hessian",
        search_round: int = 3,
        eq_alpha: float = 0.01,
        eq_beta: float = 1.2,
        eq_n: int = 100,
        parallel_eq_n: int = 10,
        mode: str = "raw",
    ):
        super().__init__()
        self.A_bit = A_bit
        self.B_bit = B_bit
        self.metric = metric
        self.search_round = search_round
        self.eq_alpha = eq_alpha
        self.eq_beta = eq_beta
        self.eq_n = eq_n
        self.parallel_eq_n = parallel_eq_n
        self.mode = mode
        self.calibrated = False
        self.raw_input = None
        self.raw_out = None
        self.raw_grad = None
        self.A_qmax = 2 ** (A_bit - 1)
        self.B_qmax = 2 ** (B_bit - 1)
        self.A_interval = None
        self.B_interval = None

    def forward(self, A, B):
        if self.mode == "raw":
            return A @ B
        return self.quant_forward(A, B)

    def quant_input_A(self, A):
        return uniform_quantize(A, self.A_interval, self.A_bit)

    def quant_input_B(self, B):
        return uniform_quantize(B, self.B_interval, self.B_bit)

    def quant_forward(self, A, B):
        return self.quant_input_A(A) @ self.quant_input_B(B)

    def calibration_step2(self):
        dev = self.raw_out.device
        A = self.raw_input[0].to(dev)
        B = self.raw_input[1].to(dev)
        raw_out = self.raw_out.to(dev)
        grad = self.raw_grad.to(dev) if self.raw_grad is not None else None

        self.A_interval = (A.abs().max() / (self.A_qmax - 0.5)).detach()
        self.B_interval = (B.abs().max() / (self.B_qmax - 0.5)).detach()

        a_cand = _grid(self.eq_alpha, self.eq_beta, self.eq_n, dev, A.dtype) * self.A_interval
        b_cand = _grid(self.eq_alpha, self.eq_beta, self.eq_n, dev, A.dtype) * self.B_interval

        for _ in range(self.search_round):
            self.A_interval = self._search_side(A, B, a_cand, raw_out, grad, True)
            self.B_interval = self._search_side(A, B, b_cand, raw_out, grad, False)

        self.calibrated = True
        self.raw_input = self.raw_out = self.raw_grad = None

    def _search_side(self, A, B, candidates, raw_out, grad, is_A):
        sims = []
        for p_st in range(0, self.eq_n + 1, self.parallel_eq_n):
            p_ed = min(self.eq_n + 1, p_st + self.parallel_eq_n)
            if is_A:
                c = candidates[p_st:p_ed].view(p_ed - p_st, *([1] * A.dim()))
                A_sim = uniform_quantize(A.unsqueeze(0), c, self.A_bit)
                out = torch.matmul(A_sim, B)
            else:
                c = candidates[p_st:p_ed].view(p_ed - p_st, *([1] * B.dim()))
                B_sim = uniform_quantize(B.unsqueeze(0), c, self.B_bit)
                out = torch.matmul(A, B_sim)
            sim = compute_similarity(raw_out.unsqueeze(0), out, self.metric,
                                     grad.unsqueeze(0) if grad is not None else None)
            sim = sim.mean(dim=list(range(1, sim.dim())))
            sims.append(sim)
        sims = torch.cat(sims, dim=0)
        return candidates[sims.argmax()]


class SoSQuantMatMul(QuantMatMul):
    """Split-of-Softmax 量化的 MatMul，用于 post-Softmax 的 scores@V。

    A（softmax 输出）用 SoS 分段量化（搜索 split 点）；B（V）用均匀量化。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.split = None

    def quant_input_A(self, A):
        return sos_quantize(A, self.split, self.A_bit)

    def calibration_step2(self):
        dev = self.raw_out.device
        A = self.raw_input[0].to(dev)
        B = self.raw_input[1].to(dev)
        raw_out = self.raw_out.to(dev)
        grad = self.raw_grad.to(dev) if self.raw_grad is not None else None

        self.B_interval = (B.abs().max() / (self.B_qmax - 0.5)).detach()
        self.split = 0.01
        split_cand = torch.tensor([2.0 ** (-i) for i in range(20)], device=dev, dtype=A.dtype)
        b_cand = _grid(self.eq_alpha, self.eq_beta, self.eq_n, dev, A.dtype) * self.B_interval

        for _ in range(self.search_round):
            self.split = self._search_split(A, B, split_cand, raw_out, grad)
            self.B_interval = self._search_B(A, B, b_cand, raw_out, grad)

        self.calibrated = True
        self.raw_input = self.raw_out = self.raw_grad = None

    def _search_split(self, A, B, candidates, raw_out, grad):
        sims = []
        for sp in candidates:
            A_sim = sos_quantize(A, sp.item(), self.A_bit)
            out = A_sim @ B
            sim = compute_similarity(raw_out, out, self.metric, grad)
            sims.append(sim.mean())
        return candidates[torch.stack(sims).argmax()].item()

    def _search_B(self, A, B, candidates, raw_out, grad):
        A_sim = self.quant_input_A(A)
        sims = []
        for p_st in range(0, self.eq_n + 1, self.parallel_eq_n):
            p_ed = min(self.eq_n + 1, p_st + self.parallel_eq_n)
            c = candidates[p_st:p_ed].view(p_ed - p_st, *([1] * B.dim()))
            B_sim = uniform_quantize(B.unsqueeze(0), c, self.B_bit)
            out = torch.matmul(A_sim.unsqueeze(0), B_sim)
            sim = compute_similarity(raw_out.unsqueeze(0), out, self.metric,
                                     grad.unsqueeze(0) if grad is not None else None)
            sim = sim.mean(dim=list(range(1, sim.dim())))
            sims.append(sim)
        sims = torch.cat(sims, dim=0)
        return candidates[sims.argmax()]


# =====================================================================================
# Conv2d (patch embedding, weight-only)
# =====================================================================================


class QuantConv2d(nn.Conv2d):
    """权重对称量化的 Conv2d。激活默认不量化（``a_bit>=32`` 关闭）。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        w_bit: int = 8,
        a_bit: int = 32,
        metric: str = "hessian",
        search_round: int = 3,
        eq_alpha: float = 0.01,
        eq_beta: float = 1.2,
        eq_n: int = 100,
        parallel_eq_n: int = 10,
        mode: str = "raw",
    ):
        super().__init__(
            in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode
        )
        self.w_bit = w_bit
        self.a_bit = a_bit
        self.metric = metric
        self.search_round = search_round
        self.eq_alpha = eq_alpha
        self.eq_beta = eq_beta
        self.eq_n = eq_n
        self.parallel_eq_n = parallel_eq_n
        self.mode = mode
        self.calibrated = False
        self.raw_input = None
        self.raw_out = None
        self.raw_grad = None
        self.w_qmax = 2 ** (w_bit - 1)
        self.a_qmax = 2 ** (a_bit - 1) if a_bit < 32 else None
        self.w_interval = None
        self.a_interval = None

    def forward(self, x):
        if self.mode == "raw":
            return self._conv_forward(x, self.weight, self.bias)
        return self.quant_forward(x)

    def quant_weight(self):
        return uniform_quantize(self.weight, self.w_interval, self.w_bit)

    def quant_input(self, x):
        return x if self.a_bit >= 32 else uniform_quantize(x, self.a_interval, self.a_bit)

    def quant_forward(self, x):
        return self._conv_forward(self.quant_input(x), self.quant_weight(), self.bias)

    def calibration_step2(self):
        dev = self.weight.device
        raw_in = self.raw_input.to(dev)
        raw_out = self.raw_out.to(dev)
        grad = self.raw_grad.to(dev) if self.raw_grad is not None else None

        self.w_interval = (self.weight.abs().max() / (self.w_qmax - 0.5)).detach()
        if self.a_bit < 32:
            self.a_interval = (raw_in.abs().max() / (self.a_qmax - 0.5)).detach()

        grid = _grid(self.eq_alpha, self.eq_beta, self.eq_n, dev, self.weight.dtype)
        w_cand = grid * self.w_interval

        for _ in range(self.search_round):
            self.w_interval = self._search_weight(raw_in, w_cand, raw_out, grad)
            if self.a_bit < 32:
                self.a_interval = self._search_activation(raw_in, grid * self.a_interval, raw_out, grad)

        self.calibrated = True
        self.raw_input = self.raw_out = self.raw_grad = None

    def _search_weight(self, x, candidates, raw_out, grad):
        sims = []
        x_sim = self.quant_input(x)
        for i in range(self.eq_n + 1):
            w_sim = uniform_quantize(self.weight, candidates[i], self.w_bit)
            out = self._conv_forward(x_sim, w_sim, self.bias)
            sim = compute_similarity(raw_out, out, self.metric, grad)
            sims.append(sim.mean())
        return candidates[torch.stack(sims).argmax()]

    def _search_activation(self, x, candidates, raw_out, grad):
        sims = []
        w_sim = self.quant_weight()
        for i in range(self.eq_n + 1):
            x_sim = uniform_quantize(x, candidates[i], self.a_bit)
            out = self._conv_forward(x_sim, w_sim, self.bias)
            sim = compute_similarity(raw_out, out, self.metric, grad)
            sims.append(sim.mean())
        return candidates[torch.stack(sims).argmax()]
