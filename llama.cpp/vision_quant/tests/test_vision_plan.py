from __future__ import annotations

import pytest

from vision_quant.plan import (
    ResolvedVisionQuantPlan,
    VisionQuantPolicy,
    VisionTensorPlan,
)


def _policy(*, pad: bool = False) -> VisionQuantPolicy:
    return VisionQuantPolicy(
        mode="w8a8",
        scale_dtype="fp16",
        fallback_dtype="bf16",
        pad=pad,
        weight_quantization="ptq4vit",
    )


def test_policy_requires_exact_supported_fields() -> None:
    policy = _policy()

    assert VisionQuantPolicy.from_dict(policy.to_dict()) == policy
    with pytest.raises(ValueError, match="fields mismatch"):
        VisionQuantPolicy.from_dict({"mode": "w8a8"})
    with pytest.raises(ValueError, match="unsupported vision quant mode"):
        VisionQuantPolicy(
            mode="w4a4",
            scale_dtype="fp16",
            fallback_dtype="bf16",
            pad=False,
            weight_quantization="ptq4vit",
        )


def test_resolved_plan_round_trips_arbitrary_tensor_names_and_count() -> None:
    plan = ResolvedVisionQuantPlan(
        policy=_policy(pad=True),
        tensors=(
            VisionTensorPlan("encoder.alpha", "attention", "Q8_0_64", 65, 128),
            VisionTensorPlan("encoder.beta", "other", "BF16", 0, 0),
        ),
    )

    restored = ResolvedVisionQuantPlan.from_metadata(plan.to_metadata())

    assert restored == plan
    assert restored.digest == plan.digest


def test_resolved_plan_rejects_duplicate_or_unsorted_tensor_names() -> None:
    tensor = VisionTensorPlan("encoder.alpha", "attention", "Q8_0_64", 64, 64)
    with pytest.raises(ValueError, match="unique"):
        ResolvedVisionQuantPlan(policy=_policy(), tensors=(tensor, tensor))
    with pytest.raises(ValueError, match="sorted"):
        ResolvedVisionQuantPlan(
            policy=_policy(),
            tensors=(
                VisionTensorPlan("encoder.beta", "other", "BF16", 0, 0),
                tensor,
            ),
        )


def test_tensor_padding_requires_policy_quantized_type_and_block_alignment() -> None:
    padded = VisionTensorPlan("encoder.linear", "mlp_reduce", "Q8_0_64", 65, 128)
    with pytest.raises(ValueError, match="disabled"):
        padded.validate(_policy())
    with pytest.raises(ValueError, match="only quantized"):
        VisionTensorPlan(
            "encoder.linear", "mlp_reduce", "BF16", 65, 128
        ).validate(_policy(pad=True))


def test_tensor_plan_enforces_mode_fallback_and_quant_alignment() -> None:
    with pytest.raises(ValueError, match="Q4 tensor is not allowed"):
        VisionTensorPlan(
            "encoder.linear", "mlp_expand", "Q4_0_64", 64, 64
        ).validate(_policy())
    with pytest.raises(ValueError, match="fallback type mismatch"):
        VisionTensorPlan(
            "encoder.bias", "other", "F16", 0, 0
        ).validate(_policy())
    with pytest.raises(ValueError, match="not block aligned"):
        VisionTensorPlan(
            "encoder.linear", "attention", "Q8_0_64", 65, 65
        ).validate(_policy(pad=True))
    with pytest.raises(ValueError, match="not block aligned"):
        VisionTensorPlan(
            "encoder.linear", "mlp_reduce", "Q8_0_64", 65, 96
        ).validate(_policy(pad=True))


def test_metadata_rejects_mismatched_arrays_and_digest() -> None:
    plan = ResolvedVisionQuantPlan(
        policy=_policy(),
        tensors=(
            VisionTensorPlan("encoder.linear", "attention", "Q8_0_64", 64, 64),
        ),
    )
    metadata = plan.to_metadata()
    metadata["reex.vision.quant.tensor_roles"] = []
    with pytest.raises(ValueError, match="different lengths"):
        ResolvedVisionQuantPlan.from_metadata(metadata)

    metadata = plan.to_metadata()
    metadata["reex.vision.quant.plan_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="digest mismatch"):
        ResolvedVisionQuantPlan.from_metadata(metadata)


def test_basic_quantization_policy_rejects_old_method_names() -> None:
    policy = VisionQuantPolicy(mode="w8a8", scale_dtype="bf16", fallback_dtype="bf16", pad=False,
                               weight_quantization="basic-quantization")
    assert VisionQuantPolicy.from_dict(policy.to_dict()) == policy
    for name in ("rtn", "RTN", "block64"):
        document = policy.to_dict()
        document["weight_quantization"] = name
        with pytest.raises(ValueError, match="unsupported vision weight quantization"):
            VisionQuantPolicy.from_dict(document)
