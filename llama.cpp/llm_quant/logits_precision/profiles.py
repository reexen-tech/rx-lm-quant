"""Explicit native product profiles and honest native-BF16 HF execution identity."""
from __future__ import annotations

import json
from typing import Any

PRODUCT_AUDIO_PROFILE_ID = "audio-serving-product-hardware-sage-fullattn-v1"
PRODUCT_TEXT_PROFILE_ID = "text4096x32-product-hardware-sage-fullattn-v1"

HF_REFERENCE_EXECUTION_PROFILE = {
    "profile_id": "hf-native-bf16-eager-no-reex-v1",
    "framework": "transformers",
    "parameter_dtype": "torch.bfloat16",
    "kv_type": "bf16",
    "attention": "eager",
    "lut": False,
    "bf16_pipeline": False,
    "sage": False,
    "tf32": False,
    "applies_reex_product_math": False,
}


def is_product_profile(profile: Any) -> bool:
    return isinstance(profile, dict) and profile.get("profile_id") in (
        PRODUCT_AUDIO_PROFILE_ID, PRODUCT_TEXT_PROFILE_ID)


def product_profile_fields(domain: str) -> dict[str, Any]:
    if domain not in ("audio", "text"):
        raise ValueError("unknown product profile domain")
    return {
        "profile_id": PRODUCT_AUDIO_PROFILE_ID if domain == "audio" else PRODUCT_TEXT_PROFILE_ID,
        "execution": "serving" if domain == "audio" else "bulk",
        "kv_type": "f16", "expected_kv_types": {"k": "q8_0", "v": "f16"},
        "sage_kv_policy": "default_auto", "sage_f16_kv": False,
        "sage_fused_prefill": False, "flash_attention": False,
        "lut": True, "lut_sfu": True, "lut_sfu_tanh": True,
        "lut_div_high_precision": True, "bf16_pipeline": True,
        "gdn_step_bf16": True, "bf16_fma": False,
        "sage": True, "sage_group": 64, "tf32": False,
        "cuda_graphs": False, "a16w4": False, "psum_bits": None,
    }


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def validate_product_profile(profile: dict[str, Any], domain: str,
                             error: type[ValueError] = ValueError) -> None:
    for key, expected in product_profile_fields(domain).items():
        if key not in profile or _canonical(profile[key]) != _canonical(expected):
            raise error("native product profile differs at " + key)


def reference_execution_fields(profile: dict[str, Any]) -> dict[str, Any]:
    return {"reference_execution_profile": dict(HF_REFERENCE_EXECUTION_PROFILE)} if is_product_profile(profile) else {}


def native_product_build_fields() -> dict[str, bool]:
    return {"lut": True, "lut_sfu": True, "lut_sfu_tanh": True,
            "lut_div_high_precision": True, "bf16_pipeline": True,
            "gdn_step_bf16": True, "bf16_fma": False, "sage_compiled": True,
            "q64": True, "bf16_scale": True}


def validate_sage_graph_observations(evidence: Any, profile: dict[str, Any],
                                     error: type[ValueError] = ValueError) -> None:
    """Check scheduler graph metadata, not a CUDA launch counter or cache API."""
    if not isinstance(evidence, dict):
        raise error("Sage graph metadata is missing")
    for field, reason in (("expected_kv_types", "Sage graph expected KV types"),
                          ("observed_kv_view_types", "Sage graph observed KV view types")):
        if _canonical(evidence.get(field)) != _canonical(profile["expected_kv_types"]):
            raise error(reason + " differ")
    rows = evidence.get("layer_kind_observations")
    expected = {f"{layer}:{kind}" for layer in range(28) for kind in ("qk", "pv")}
    if not isinstance(rows, dict) or set(rows) != expected:
        raise error("Sage graph layer/kind coverage differs")
    for layer in range(28):
        for kind, cache in (("qk", "k"), ("pv", "v")):
            row = rows[f"{layer}:{kind}"]
            if not isinstance(row, dict) or _canonical(row.get("layer")) != _canonical(layer) or row.get("kind") != kind:
                raise error("Sage graph layer/kind identity differs")
            if type(row.get("observations")) is not int or row["observations"] <= 0:
                raise error("Sage graph observation count must be positive")
            for boundary in ("first", "last"):
                item = row.get(boundary, {})
                if _canonical(item.get("layer")) != _canonical(layer) or item.get("kind") != kind:
                    raise error("Sage graph boundary layer/kind identity differs")
                if (item.get("src0", {}).get("dtype") != profile["expected_kv_types"][cache] or
                        item.get("src1", {}).get("dtype") != "f32" or item.get("dst", {}).get("dtype") != "f32"):
                    raise error("Sage graph operand/view types differ")


def validate_reference_execution(record: dict[str, Any], profile: dict[str, Any],
                                 error: type[ValueError] = ValueError) -> None:
    if is_product_profile(profile) and _canonical(record.get("reference_execution_profile")) != _canonical(HF_REFERENCE_EXECUTION_PROFILE):
        raise error("HF reference execution profile must remain native BF16/eager without REEX product math")
