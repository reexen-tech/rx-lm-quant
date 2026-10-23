"""Learn SpinQuant residual-stream R1 via Cayley SGD (SGDG).

Port of Meta SpinQuant ``optimize_rotation.py`` (R1-only) onto the Qwen
adapter used by ``llm_quant``:

  1. Fuse residual RMSNorms
  2. Freeze model weights
  3. Optimize an online orthogonal R1 under CE + weight fake-quant
  4. Return R1 for subsequent ``absorb_r1``

R2 is not learned here (Qwen3.5 gated attention needs online R2; GGUF path
uses R1-only). Without fake-quant, CE is invariant to orthogonal R1.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterator

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR

from llm_quant.gptq.adapters import QwenGPTQAdapter, get_model_adapter

from .cayley import SGDG
from .fuse_norm import fuse_residual_norms
from .hadamard import orthogonality_error, random_hadamard_matrix
from .online_r1 import install_online_r1, uninstall_online_r1


@dataclass(frozen=True)
class LearnR1Result:
    r1: torch.Tensor
    steps: int
    final_loss: float
    orthogonality_error: float
    w_bits: int
    groupsize: int
    lr: float
    seq_len: int
    fused_norms: bool

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("r1")
        d["r1_shape"] = list(self.r1.shape)
        return d


def _iter_wikitext2_blocks(
    tokenizer,
    *,
    seq_len: int,
    seed: int,
    max_blocks: int | None = None,
) -> Iterator[torch.Tensor]:
    """Yield ``[1, seq_len]`` input_id blocks from WikiText-2 train (SpinQuant data)."""

    try:
        import datasets
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "learn_r1 requires the `datasets` package to load WikiText-2"
        ) from exc

    traindata = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")[
        "train"
    ]
    text = "\n\n".join(t for t in traindata["text"] if t)
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc["input_ids"]
    n_tokens = int(input_ids.shape[1])
    if n_tokens < seq_len + 1:
        raise ValueError(
            f"WikiText-2 train too short ({n_tokens} tokens) for seq_len={seq_len}"
        )

    g = torch.Generator()
    g.manual_seed(int(seed))
    produced = 0
    while max_blocks is None or produced < max_blocks:
        start = int(torch.randint(0, n_tokens - seq_len, (1,), generator=g).item())
        yield input_ids[:, start : start + seq_len].contiguous()
        produced += 1


def _move_model_for_train(model: nn.Module, device: torch.device) -> None:
    # Prefer keeping an already-sharded model in place.
    if getattr(model, "hf_device_map", None) is not None:
        return
    model.to(device)


def _causal_lm_loss(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    labels = input_ids.clone()
    outputs = model(input_ids=input_ids, labels=labels)
    loss = getattr(outputs, "loss", None)
    if loss is None:
        raise RuntimeError(
            f"{type(model).__name__} did not return `.loss`; need a CausalLM-style head"
        )
    return loss


def _primary_device(model: nn.Module, fallback: torch.device) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return fallback


def learn_r1(
    model: nn.Module,
    tokenizer,
    *,
    seed: int = 0,
    device: str | torch.device = "cuda",
    max_steps: int = 100,
    lr: float = 1.5,
    seq_len: int = 2048,
    w_bits: int = 4,
    groupsize: int = 64,
    fuse_norms: bool = True,
    r1_init: torch.Tensor | None = None,
    log_every: int = 1,
    batches: Iterator[torch.Tensor] | None = None,
) -> LearnR1Result:
    """Optimize residual-stream R1 in-place (model weights stay unabsorbed).

    After return, residual norms are fused (if ``fuse_norms``) and online R1
    hooks are removed. Call ``absorb_r1`` / ``run_spinquant(..., skip_fuse=True)``
    with the returned matrix to bake R1 into weights.

    ``batches`` (optional) yields ``input_ids`` tensors ``[B, T]``; when omitted,
    WikiText-2 train blocks are sampled (requires ``datasets``).
    """

    if w_bits >= 16:
        raise ValueError(
            "learn_r1 requires w_bits < 16; without weight fake-quant, CE is "
            "invariant to orthogonal R1 and learning has no signal"
        )

    adapter: QwenGPTQAdapter = get_model_adapter(model)
    if adapter.model_family == "qwen4exp":
        raise ValueError(
            "Qwen4Exp hyper-connection gates and PLE require an unsigned-permutation R1 "
            "with the current weight-only export; Cayley learning produces a dense R1"
        )
    hidden = int(adapter.text_config.hidden_size)
    device = torch.device(device)
    # With device_map sharding, put R1 / batches on the embed device.
    if getattr(model, "hf_device_map", None) is not None:
        device = adapter.text_model.embed_tokens.weight.device
    elif str(device).startswith("cuda") and device.index is None:
        device = _primary_device(model, device)

    if fuse_norms:
        fuse_residual_norms(adapter)

    for param in model.parameters():
        param.requires_grad = False

    if r1_init is None:
        r1_init = random_hadamard_matrix(hidden, seed=seed)
    else:
        r1_init = r1_init.detach().to(dtype=torch.float64)
        if tuple(r1_init.shape) != (hidden, hidden):
            raise ValueError(
                f"r1_init shape {tuple(r1_init.shape)} != ({hidden}, {hidden})"
            )

    # SpinQuant keeps R1 in fp32 on CUDA for Cayley SGDG.
    r1_param = nn.Parameter(r1_init.to(device=device, dtype=torch.float32))
    handle = install_online_r1(
        adapter, r1_param, w_bits=w_bits, groupsize=groupsize
    )
    print(
        f"* learn_r1: online wrappers "
        f"linears={handle.n_linears} embed={handle.n_embeddings} "
        f"routers={handle.n_routers} experts={handle.n_experts} "
        f"w_bits={w_bits} groupsize={groupsize}"
    )

    _move_model_for_train(model, device)
    was_training = model.training
    model.train(False)  # keep dropout off; R1 still receives grads via fake-quant
    cache_changes = adapter.set_use_cache(False)

    # Activation memory dominates 35B MoE backward-to-R1; checkpoint when available.
    gc_enabled = False
    for module in (model, adapter.text_model, getattr(model, "model", None)):
        if module is None:
            continue
        enable = getattr(module, "gradient_checkpointing_enable", None)
        if callable(enable):
            try:
                enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                gc_enabled = True
            except TypeError:
                enable()
                gc_enabled = True
            break
    if gc_enabled:
        print("* learn_r1: gradient checkpointing enabled")

    optimizer = SGDG([r1_param], lr=lr, stiefel=True)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(max_steps, 1))

    final_loss = float("nan")
    try:
        if batches is None:
            data_iter: Iterator[torch.Tensor] = _iter_wikitext2_blocks(
                tokenizer, seq_len=seq_len, seed=seed, max_blocks=max_steps
            )
        else:
            data_iter = batches
        for step, batch in enumerate(data_iter):
            if step >= max_steps:
                break
            input_ids = batch.to(device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = _causal_lm_loss(model, input_ids)
            loss.backward()
            optimizer.step()
            scheduler.step()
            final_loss = float(loss.detach().float().item())
            if log_every > 0 and (step % log_every == 0 or step + 1 == max_steps):
                orth = orthogonality_error(r1_param.detach().to(torch.float64))
                print(
                    f"  learn_r1 step {step + 1}/{max_steps} "
                    f"loss={final_loss:.4f} orth_err={orth:.2e} lr={scheduler.get_last_lr()[0]:.4g}"
                )
    finally:
        uninstall_online_r1(adapter)
        for config, prev in cache_changes:
            config.use_cache = prev
        model.train(was_training)

    r1_out = r1_param.detach().to(dtype=torch.float64).cpu().contiguous()
    # Cayley updates can drift slightly; re-orthonormalize via QR for absorb safety.
    q, r = torch.linalg.qr(r1_out)
    r1_out = (q * torch.diag(r).sign().view(1, -1)).contiguous()
    err = orthogonality_error(r1_out)
    return LearnR1Result(
        r1=r1_out,
        steps=max_steps,
        final_loss=final_loss,
        orthogonality_error=err,
        w_bits=w_bits,
        groupsize=groupsize,
        lr=lr,
        seq_len=seq_len,
        fused_norms=fuse_norms,
    )
