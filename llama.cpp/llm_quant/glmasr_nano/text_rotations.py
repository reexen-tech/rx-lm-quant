"""GQA-aware local R2 training and paired R3/R4 transforms for GLM-ASR."""

import torch

from llm_quant.spinquant.hadamard import fixed_hadamard_matrix


def rotate_columns(weight, blocks):
    """Right-multiply by diag(blocks), without expanding the dense block matrix."""
    if (weight.ndim != 2 or blocks.ndim != 3 or blocks.size(1) != blocks.size(2)
            or weight.size(1) != blocks.size(0) * blocks.size(1)):
        raise ValueError("incompatible channel rotation")
    grouped = weight.reshape(weight.size(0), blocks.size(0), blocks.size(1))
    return torch.bmm(grouped.transpose(0, 1), blocks).transpose(0, 1).reshape_as(weight)


def rotate_gram(gram, blocks):
    # X' = X R, so H' = R^T H R. Accumulate both products in double.
    r = blocks.double()
    transformed = rotate_columns(rotate_columns(gram.double(), r).T, r)
    return ((transformed + transformed.T) * 0.5).to(gram.dtype)


def gqa_blocks(rotation, output_width):
    if output_width % (rotation.size(0) * rotation.size(1)):
        raise ValueError("each KV head must serve a whole number of query heads")
    groups = output_width // (rotation.size(0) * rotation.size(1))
    return rotation.repeat_interleave(groups, dim=0)


def rotate_vo(v, o, rotation):
    """Use one R2 per KV head and its matching copies in query-head order."""
    return (rotate_columns(v.T, rotation).T.contiguous(),
            rotate_columns(o, gqa_blocks(rotation, o.size(1))))


def r4_blocks(width, device, dtype):
    if width % 64:
        raise ValueError("R4 requires contiguous groups of 64")
    h = fixed_hadamard_matrix(64, dtype=dtype, device=device)
    return h.expand(width // 64, -1, -1)


@torch.no_grad()
def q4_proxy(weight):
    """Freeze each nearest-grid reconstruction between orthogonal updates."""
    rows = weight.reshape(-1, 64)
    scale = rows.gather(1, rows.abs().argmax(1, keepdim=True)) / -8
    inv = torch.where(scale != 0, scale.reciprocal(), 0)
    codes = torch.round(rows * inv).clamp(-8, 7)
    return (codes * scale.bfloat16().float()).reshape_as(weight)


def energy(w, gram):
    return ((w @ gram) * w).sum()


def train_r2(v, o, hv, ho, *, heads=4, steps=32, lr=0.001):
    """Minimize normalized V and O reconstruction errors on the calibration Grams.

    The Q4 values are held fixed for each backward pass. Map their reconstruction
    back into the original basis before measuring the error, differentiating
    through the inverse basis transform. GPTQ is applied after fitting.
    """
    if (heads < 1 or v.size(0) % heads or o.size(1) % v.size(0) or steps < 1 or lr <= 0
            or v.size(1) % 64 or o.size(1) % 64):
        raise ValueError("invalid R2 geometry or training parameters")
    d = v.size(0) // heads
    eye = torch.eye(d, device=v.device, dtype=v.dtype).expand(heads, d, d)
    param = torch.nn.Parameter(torch.zeros_like(eye))
    optimizer = torch.optim.Adam([param], lr=lr)
    denom_v, denom_o = energy(v, hv), energy(o, ho)
    if not (denom_v > 0 and denom_o > 0):
        raise ValueError("expected nonzero calibration energy")
    history = []
    best = None
    for i in range(steps + 1):
        # Cayley parameterization preserves orthogonality for each head.
        a = param - param.transpose(1, 2)
        r = torch.linalg.solve(eye - a, eye + a)
        with torch.no_grad():
            vr, ort = rotate_vo(v, o, r)
            qv, qo = q4_proxy(vr), q4_proxy(ort)
        dv, do = rotate_vo(qv, qo, r.transpose(1, 2))
        loss = energy(dv - v, hv) / denom_v + energy(do - o, ho) / denom_o
        value = loss.item()
        if not 0 <= value < float("inf"):
            raise ValueError("non-finite or negative Gram loss")
        history.append(value)
        if best is None or value < history[best[0]]:
            best = (i, r.detach().clone())
        if i == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    step, rotation = best
    if not torch.allclose(rotation.transpose(1, 2) @ rotation, eye, atol=3e-6, rtol=1e-6):
        raise RuntimeError("non-orthogonal R2")
    return rotation, {"step": step, "history": history}
