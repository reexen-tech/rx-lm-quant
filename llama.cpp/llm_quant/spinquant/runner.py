"""SpinQuant R1+R2+R4 preprocess: fuse residual norms + absorb Hadamard rotations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn

from llm_quant.gptq.adapters import QwenGPTQAdapter, get_model_adapter

from .fuse_norm import FuseNormStats, fuse_residual_norms
from .hadamard import (
    orthogonality_error,
    random_hadamard_matrix,
    random_permutation_matrix,
)
from .rotate import (
    RotateStats,
    _qwen4exp_r1_indices,
    absorb_r1,
    absorb_r2,
    absorb_r4,
)


@dataclass(frozen=True)
class SpinQuantResult:
    model_family: str
    hidden_size: int
    seed: int
    r1_orthogonality_error: float
    fuse: FuseNormStats
    rotate: RotateStats
    apply_r2: bool
    r2_layers: int
    online_r2: bool = True
    r2_online_layers: int = 0
    apply_r4: bool = False
    r4_linears: int = 0
    r4_expert_modules: int = 0
    r4_skipped: int = 0
    head_dim: int | None = None

    def to_dict(self) -> dict[str, Any]:
        r2_note = ""
        if self.apply_r2:
            r2_note = (
                " + R2 per-head V/O on full-attention"
                + (" (online gate sandwich)" if self.online_r2 else " (offline-only)")
            )
        note = (
            "SpinQuant offline rotations: R1 residual-stream"
            + (
                " permutation (Qwen4Exp hyper-connection and PLE safe)"
                if self.model_family == "qwen4exp"
                else ""
            )
            + r2_note
            + (
                " + R4 FFN intermediate (weight absorb + online Hadamard hooks)"
                if self.apply_r4
                else ""
            )
            + ". R3 not applied. Next: run_gptq or llama-quantize."
        )
        if self.apply_r2 and self.online_r2:
            note += (
                " WARNING: online R2 needs runtime support (HF forward buffer "
                "`_spinquant_r2`); plain GGUF export without online R2 will not match."
            )
        if self.apply_r4:
            note += (
                " WARNING: R4 needs online Hadamard at inference; HF/GGUF export "
                "without runtime R4 will not match in-process GPTQ forward."
            )
        result = {
            "model_family": self.model_family,
            "hidden_size": self.hidden_size,
            "seed": self.seed,
            "r1_orthogonality_error": self.r1_orthogonality_error,
            "fuse": asdict(self.fuse),
            "rotate": asdict(self.rotate),
            "apply_r2": self.apply_r2,
            "r2_layers": self.r2_layers,
            "online_r2": self.online_r2,
            "r2_online_layers": self.r2_online_layers,
            "apply_r4": self.apply_r4,
            "r4_linears": self.r4_linears,
            "r4_expert_modules": self.r4_expert_modules,
            "r4_skipped": self.r4_skipped,
            "head_dim": self.head_dim,
            "note": note,
        }
        if self.model_family == "qwen4exp":
            result["r1_scheme"] = "unsigned_permutation"
        return result


@torch.no_grad()
def run_spinquant(
    model: nn.Module,
    *,
    seed: int = 0,
    r1: torch.Tensor | None = None,
    save_r1_path: str | None = None,
    apply_r2: bool | None = None,
    online_r2: bool = True,
    r2_per_layer: dict[int, torch.Tensor] | None = None,
    save_r2_path: str | None = None,
    apply_r4: bool = False,
    r4_by_size: dict[int, torch.Tensor] | None = None,
    save_r4_path: str | None = None,
    skip_fuse: bool = False,
) -> SpinQuantResult:
    """Apply SpinQuant R1 (+ optional R2/R4) preprocess in-place.

    Steps:
      1. Fuse residual RMSNorm into consumers
         (Qwen3.5: ``1+w`` then zero; Qwen2/3: ``w`` then ones).
         Skipped for Qwen4Exp, whose grouped hyper-connection norms cannot be fused.
         Also skipped when ``skip_fuse=True`` (e.g. after ``learn_r1``).
      2. Absorb R1 into residual boundary weights, including MoE 3D expert
         tensors. Qwen4Exp uses an unsigned permutation; other families use a
         random Hadamard or a learned orthogonal matrix.
      3. Optionally absorb per-layer R2 into ``self_attn.v_proj`` /
         ``self_attn.o_proj`` (skips linear-attention layers). With
         ``online_r2=True``, also install the gate sandwich for Qwen3.5.
      4. Optionally absorb FFN intermediate R4 into ``down_proj`` and install
         online Hadamard (Linear pre-hooks + MoE experts forward wrap).
    """

    adapter: QwenGPTQAdapter = get_model_adapter(model)
    hidden = int(adapter.text_config.hidden_size)
    num_heads = int(adapter.text_config.num_attention_heads)
    head_dim = getattr(adapter.text_config, "head_dim", None)
    head_dim = int(head_dim) if head_dim is not None else hidden // num_heads

    is_qwen4exp = adapter.model_family == "qwen4exp"
    if apply_r2 is None:
        apply_r2 = not is_qwen4exp
    if is_qwen4exp and apply_r2:
        raise ValueError(
            "Qwen4Exp gated attention R2 needs an online runtime transform; "
            "use --no-apply_r2"
        )
    if is_qwen4exp and apply_r4:
        raise ValueError(
            "Qwen4Exp R4 needs an online runtime transform; use --no-apply_r4"
        )

    if r1 is None:
        r1 = (
            random_permutation_matrix(hidden, seed=seed)
            if is_qwen4exp else random_hadamard_matrix(hidden, seed=seed)
        )
    else:
        r1 = r1.detach().to(dtype=torch.float64)
        if tuple(r1.shape) != (hidden, hidden):
            raise ValueError(
                f"r1 shape {tuple(r1.shape)} incompatible with hidden_size={hidden}"
            )

    if is_qwen4exp:
        _qwen4exp_r1_indices(r1)
        err = 0.0
    else:
        err = orthogonality_error(r1)
    if save_r1_path:
        torch.save(r1.cpu(), save_r1_path)

    if skip_fuse or is_qwen4exp:
        from .fuse_norm import FuseNormStats

        fuse_stats = FuseNormStats(
            fused_linears=0,
            fused_expert_tensors=0,
            fused_norms=0,
            zero_centered=False,
        )
    else:
        fuse_stats = fuse_residual_norms(adapter)
    rotate_stats = absorb_r1(adapter, r1)

    r2_layers = 0
    r2_online_layers = 0
    if apply_r2:
        r2_stats, used_r2 = absorb_r2(
            adapter,
            seed=seed,
            r2_per_layer=r2_per_layer,
            online=online_r2,
        )
        r2_layers = r2_stats.r2_layers
        r2_online_layers = r2_stats.r2_online_layers
        rotate_stats = RotateStats(
            input_side=rotate_stats.input_side,
            output_side=rotate_stats.output_side,
            expert_tensors=rotate_stats.expert_tensors,
            r2_layers=r2_layers,
            r2_online_layers=r2_online_layers,
            r4_linears=rotate_stats.r4_linears,
            r4_expert_modules=rotate_stats.r4_expert_modules,
            r4_skipped=rotate_stats.r4_skipped,
        )
        if save_r2_path:
            torch.save({f"layer.{i}.R2": m for i, m in used_r2.items()}, save_r2_path)

    r4_linears = r4_expert_modules = r4_skipped = 0
    if apply_r4:
        r4_stats, used_r4 = absorb_r4(adapter, r4_by_size=r4_by_size)
        r4_linears = r4_stats.r4_linears
        r4_expert_modules = r4_stats.r4_expert_modules
        r4_skipped = r4_stats.r4_skipped
        rotate_stats = RotateStats(
            input_side=rotate_stats.input_side,
            output_side=rotate_stats.output_side,
            expert_tensors=rotate_stats.expert_tensors,
            r2_layers=rotate_stats.r2_layers,
            r2_online_layers=rotate_stats.r2_online_layers,
            r4_linears=r4_linears,
            r4_expert_modules=r4_expert_modules,
            r4_skipped=r4_skipped,
        )
        if save_r4_path:
            torch.save({f"R4.{size}": m for size, m in used_r4.items()}, save_r4_path)

    return SpinQuantResult(
        model_family=adapter.model_family,
        hidden_size=hidden,
        seed=seed,
        r1_orthogonality_error=err,
        fuse=fuse_stats,
        rotate=rotate_stats,
        apply_r2=apply_r2,
        r2_layers=r2_layers,
        online_r2=online_r2 if apply_r2 else False,
        r2_online_layers=r2_online_layers,
        apply_r4=apply_r4,
        r4_linears=r4_linears,
        r4_expert_modules=r4_expert_modules,
        r4_skipped=r4_skipped,
        head_dim=head_dim,
    )


# Alias kept for symmetry with AWQ's apply_awq naming.
apply_spinquant = run_spinquant
