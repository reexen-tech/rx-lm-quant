"""GLM-ASR Q64 matrix quantization. Only feed original floating point matrices."""

import math
import torch
from llm_quant.gptq.hessian import quantizer_class_for_bits


@torch.no_grad()
def quantize(weight: torch.Tensor, hessian: torch.Tensor | None,
             bits: int = 4, damp: float = 0.01) -> torch.Tensor:
    """Return packed rows with BF16 scales. H is the accumulated X.T @ X."""
    if bits not in (4, 8) or not math.isfinite(damp) or damp <= 0:
        raise ValueError("expected Q4/Q8 and positive relative damping")
    if weight.ndim != 2 or not weight.is_floating_point() or weight.shape[1] % 64:
        raise ValueError("expected floating point matrix with 64-aligned input")
    m, k = weight.shape
    if not m or not k or not torch.isfinite(weight).all():
        raise ValueError("empty or invalid weight")
    if hessian is None:
        from llm_quant.gptq.q4_0_64 import quantize_q4_0_64
        from llm_quant.gptq.q8_0_64 import quantize_q8_0_64
        fn = quantize_q4_0_64 if bits == 4 else quantize_q8_0_64
        return fn(weight, scale_dtype="bf16").packed
    if hessian.shape != (k, k) or not hessian.is_floating_point():
        raise ValueError("invalid input Gram matrix")
    gram = hessian.to(device=weight.device, dtype=torch.float32)
    if not torch.isfinite(gram).all() or gram.diagonal().max() <= 0 or (gram.diagonal() < 0).any():
        raise ValueError("invalid or missing calibration activations")
    # The generic solver writes the dequantized weight back into its Linear.
    layer = torch.nn.Linear(k, m, bias=False, device="meta")
    layer.weight = torch.nn.Parameter(weight.detach().clone(), requires_grad=False)
    solver = quantizer_class_for_bits(bits)(layer, scale_dtype="bf16")
    solver.H_sum = gram
    # The relative damping makes the solver invariant to a common positive
    # scaling of the Hessian. Use 2 so the supplied Gram is used as-is.
    solver.n_tokens = 2
    return solver.fasterquant(lazy_block_size=128, damp_percent=damp).packed
