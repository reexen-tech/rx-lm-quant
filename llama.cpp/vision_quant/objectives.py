"""Calibration objectives shared by feature and decoder stages."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def _flatten_feature_tokens(value: torch.Tensor) -> torch.Tensor:
    if value.ndim < 2:
        raise ValueError(f"expected token features, got shape {tuple(value.shape)}")
    return value.reshape(-1, value.shape[-1]).float()


@dataclass(frozen=True)
class FeatureMetrics:
    cosine: float
    relative_l2: float
    mse: float


@dataclass(frozen=True)
class DecoderMetrics:
    kl: float


class FeatureReconstructionObjective:
    """Normalized feature loss for the vision merger output."""

    def __init__(self, cosine_weight: float = 1.0, relative_mse_weight: float = 1.0) -> None:
        if cosine_weight < 0 or relative_mse_weight < 0:
            raise ValueError("objective weights must be non-negative")
        if cosine_weight == 0 and relative_mse_weight == 0:
            raise ValueError("at least one objective weight must be positive")
        self.cosine_weight = cosine_weight
        self.relative_mse_weight = relative_mse_weight

    def __call__(self, prediction: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        prediction_f = _flatten_feature_tokens(prediction)
        teacher_f = _flatten_feature_tokens(teacher).to(prediction_f.device)
        if prediction_f.shape != teacher_f.shape:
            raise ValueError(
                f"feature shape mismatch: {tuple(prediction_f.shape)} != {tuple(teacher_f.shape)}"
            )
        cosine_loss = 1.0 - F.cosine_similarity(prediction_f, teacher_f, dim=-1).mean()
        denominator = teacher_f.square().mean().clamp_min(torch.finfo(torch.float32).eps)
        relative_mse = (prediction_f - teacher_f).square().mean() / denominator
        return self.cosine_weight * cosine_loss + self.relative_mse_weight * relative_mse

    @staticmethod
    @torch.no_grad()
    def metrics(prediction: torch.Tensor, teacher: torch.Tensor) -> FeatureMetrics:
        prediction_f = _flatten_feature_tokens(prediction)
        teacher_f = _flatten_feature_tokens(teacher).to(prediction_f.device)
        if prediction_f.shape != teacher_f.shape:
            raise ValueError(
                f"feature shape mismatch: {tuple(prediction_f.shape)} != {tuple(teacher_f.shape)}"
            )
        delta = prediction_f - teacher_f
        denominator = torch.linalg.vector_norm(teacher_f).clamp_min(
            torch.finfo(torch.float32).eps
        )
        return FeatureMetrics(
            cosine=float(F.cosine_similarity(prediction_f, teacher_f, dim=-1).mean()),
            relative_l2=float(torch.linalg.vector_norm(delta) / denominator),
            mse=float(delta.square().mean()),
        )


class DecoderKLObjective:
    """Teacher-to-student KL divergence for frozen-decoder calibration."""

    def __init__(self, temperature: float = 1.0) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def __call__(
        self,
        prediction_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if prediction_logits.shape != teacher_logits.shape:
            raise ValueError(
                "decoder logit shape mismatch: "
                f"{tuple(prediction_logits.shape)} != {tuple(teacher_logits.shape)}"
            )
        temperature = self.temperature
        student = prediction_logits.float() / temperature
        teacher = teacher_logits.detach().float().to(student.device) / temperature
        token_loss = F.kl_div(
            F.log_softmax(student, dim=-1),
            F.softmax(teacher, dim=-1),
            reduction="none",
        ).sum(dim=-1)
        if mask is not None:
            mask_f = mask.to(device=token_loss.device, dtype=token_loss.dtype)
            if mask_f.shape != token_loss.shape:
                raise ValueError(
                    f"decoder mask shape mismatch: {tuple(mask_f.shape)} != {tuple(token_loss.shape)}"
                )
            loss = (token_loss * mask_f).sum() / mask_f.sum().clamp_min(1)
        else:
            loss = token_loss.mean()
        return loss * (temperature**2)

    @torch.no_grad()
    def metrics(
        self,
        prediction_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
    ) -> DecoderMetrics:
        return DecoderMetrics(
            kl=float(self(prediction_logits, teacher_logits))
        )


class LanguageModelObjective:
    """Optional supervised language loss for Stage-2 calibration."""

    def __init__(self, ignore_index: int = -100) -> None:
        self.ignore_index = ignore_index

    def __call__(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if logits.shape[:-1] != labels.shape:
            raise ValueError(
                f"logit/label shape mismatch: {tuple(logits.shape)} and {tuple(labels.shape)}"
            )
        return F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            labels.to(logits.device).reshape(-1),
            ignore_index=self.ignore_index,
        )
