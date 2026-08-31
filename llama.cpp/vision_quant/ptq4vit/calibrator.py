"""PTQ4ViT 校准编排器。

采用 **parallel（逐层独立）校准**：校准每个模块时，其余模块全部处于 ``raw``
（浮点直通）。这样每个模块看到的输入是原始浮点激活，且反向梯度不被 ``round()``
阻断（quant_forward 的 round 梯度为 0，会切断链路）。

Hessian 度量需要输出梯度：以 ``KL(quant_pred || fp_teacher)`` 为损失反传。parallel
模式下 pred≈teacher，KL 为浮点噪声量级（~1e-8）但**非零**；由于度量对候选做
**相对比较**（``-(g·error)²``，g 对所有候选相同），非零梯度足以让 argmax 选出
误差最小的 interval。这正是 PTQ4ViT 原始实现的工作方式。

校准数据通过 forward hook 收集并缓存到 CPU，``calibration_step2`` 时搬回 GPU 搜索。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .quant_modules import QuantConv2d, QuantLinear, QuantMatMul


def _forward_hook(module, inp, out):
    module.raw_input = module.raw_input or []
    module.raw_out = module.raw_out or []
    if isinstance(module, QuantMatMul):
        module.raw_input.append([inp[0].detach(), inp[1].detach()])
    else:
        module.raw_input.append(inp[0].detach())
    module.raw_out.append(out.detach())


def _backward_hook(module, grad_input, grad_output):
    module.raw_grad = module.raw_grad or []
    module.raw_grad.append(grad_output[0].detach())


def _needs_grad(module) -> bool:
    return getattr(module, "metric", None) == "hessian"


class Calibrator:
    """逐模块 parallel PTQ 校准。

    参数
    ----
    net : 已包装量化模块的模型（eval 模式）。
    wrapped_modules : ``{name: quant_module}``。
    calib_loader : 校准数据 DataLoader。
    batch_size : 校准时前向/反传的微批次大小（控制显存）。
    teacher_fn : 可选，``(net, inp) -> teacher 目标``；默认为分类 softmax。
    loss_fn : 可选，``(prediction, teacher) -> scalar loss``；默认为分类 KL。
        多模态适配可同时替换 teacher 和 loss，而不改变分类默认行为。
    """

    def __init__(
        self,
        net,
        wrapped_modules,
        calib_loader,
        batch_size=1,
        teacher_fn=None,
        loss_fn=None,
    ):
        self.net = net
        self.wrapped_modules = wrapped_modules
        self.calib_loader = calib_loader
        self.batch_size = batch_size
        self.teacher_fn = teacher_fn or self._default_teacher
        self.loss_fn = loss_fn or self._default_loss
        self._use_grad = any(_needs_grad(m) for m in wrapped_modules.values())

    @staticmethod
    def _default_teacher(net, inp):
        with torch.no_grad():
            pred = net(inp)
        return F.softmax(pred, dim=-1).detach()

    @staticmethod
    def _default_loss(pred, teacher):
        return F.kl_div(
            F.log_softmax(pred, dim=-1), teacher, reduction="batchmean"
        )

    def _set_all_raw(self):
        for m in self.wrapped_modules.values():
            m.mode = "raw"

    def calibrate(self):
        self._set_all_raw()
        teacher = self._collect_teacher()

        for name, module in tqdm(self.wrapped_modules.items(), desc="PTQ4ViT calib"):
            tqdm.write(f"  calibrating {name}")
            self._set_all_raw()
            self._collect_module(module, teacher)
            with torch.no_grad():
                module.calibration_step2()
            module.mode = "raw"
            torch.cuda.empty_cache()

        for module in self.wrapped_modules.values():
            module.mode = "quant_forward"
        print("calibration finished")

    def _collect_teacher(self):
        self._set_all_raw()
        teacher = []
        with torch.no_grad():
            for inp, _ in self.calib_loader:
                inp = inp.to(self._device())
                teacher.append(self.teacher_fn(self.net, inp))
        return torch.cat(teacher, dim=0)

    def _collect_module(self, module, teacher):
        self._set_all_raw()
        module.raw_input = []
        module.raw_out = []
        module.raw_grad = []
        hooks = [module.register_forward_hook(_forward_hook)]
        if _needs_grad(module):
            hooks.append(module.register_full_backward_hook(_backward_hook))

        idx = 0
        for inp, _ in self.calib_loader:
            inp = inp.to(self._device())
            bs = inp.shape[0]
            for st in range(0, bs, self.batch_size):
                ed = min(bs, st + self.batch_size)
                inp_b = inp[st:ed]
                self.net.zero_grad(set_to_none=True)
                if self._use_grad:
                    pred = self.net(inp_b)
                    t = teacher[idx + st : idx + st + (ed - st)].to(pred.device)
                    loss = self.loss_fn(pred, t)
                    if loss.ndim != 0:
                        raise ValueError("PTQ4ViT loss_fn must return a scalar")
                    loss.backward()
                else:
                    with torch.no_grad():
                        self.net(inp_b)
            idx += bs

        for h in hooks:
            h.remove()
        self._concat_cache(module)

    @staticmethod
    def _concat_cache(module):
        if isinstance(module, QuantMatMul):
            a_list = [pair[0] for pair in module.raw_input]
            b_list = [pair[1] for pair in module.raw_input]
            module.raw_input = [torch.cat(a_list, dim=0).cpu(), torch.cat(b_list, dim=0).cpu()]
        elif isinstance(module, (QuantLinear, QuantConv2d)):
            module.raw_input = torch.cat(module.raw_input, dim=0).cpu()
        module.raw_out = torch.cat(module.raw_out, dim=0).cpu()
        if module.raw_grad:
            module.raw_grad = torch.cat(module.raw_grad, dim=0).cpu()
        else:
            module.raw_grad = None

    def _device(self):
        for p in self.net.parameters():
            return p.device
        return torch.device("cuda")
