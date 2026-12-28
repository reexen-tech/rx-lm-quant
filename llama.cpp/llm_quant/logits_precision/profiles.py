"""Explicit native product profiles and honest native-BF16 HF execution identity."""
from __future__ import annotations

import json
from typing import Any

PRODUCT_AUDIO_PROFILE_ID = "audio-serving-product-hardware-sage-fullattn-v1"
PRODUCT_TEXT_PROFILE_ID = "text4096x32-product-hardware-sage-fullattn-v1"
PRODUCT_AUDIO_BF16GRAPH_PROFILE_ID = "audio-serving-product-hardware-sage-fullattn-bf16graph-v2"
PRODUCT_TEXT_BF16GRAPH_PROFILE_ID = "text4096x32-product-hardware-sage-fullattn-bf16graph-v2"
PRODUCT_AUDIO_LUTGRAPH_PROFILE_ID = "audio-serving-product-hardware-sage-fullattn-lutgraph-v3"
PRODUCT_TEXT_LUTGRAPH_PROFILE_ID = "text4096x32-product-hardware-sage-fullattn-lutgraph-v3"
TEXT_GRAPH_BF16_POLICY = "glmasr-graph-boundary-v1"
AUDIO_NONLINEAR_POLICY = "glmasr-lut-sfu-v1"
GELU_ERF_POLICY = "native-erf-v1"
LUT_NATIVE_FIELDS = ("lut_native_sin_cos", "lut_native_exp", "lut_native_log",
                     "lut_native_reciprocal", "lut_native_rsqrt", "lut_native_sqrt")
GLMASR_TEXT_MODEL_LAYERS = 28

_PRODUCT_PROFILE_IDS = {
    "audio": (PRODUCT_AUDIO_PROFILE_ID, PRODUCT_AUDIO_BF16GRAPH_PROFILE_ID, PRODUCT_AUDIO_LUTGRAPH_PROFILE_ID),
    "text": (PRODUCT_TEXT_PROFILE_ID, PRODUCT_TEXT_BF16GRAPH_PROFILE_ID, PRODUCT_TEXT_LUTGRAPH_PROFILE_ID),
}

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


def is_product_profile(profile: Any, domain: str | None = None) -> bool:
    ids = (_PRODUCT_PROFILE_IDS["audio"] + _PRODUCT_PROFILE_IDS["text"]
           if domain is None else _PRODUCT_PROFILE_IDS.get(domain, ()))
    return isinstance(profile, dict) and profile.get("profile_id") in ids


def is_bf16_graph_profile(profile: Any) -> bool:
    return isinstance(profile, dict) and profile.get("profile_id") in (
        PRODUCT_AUDIO_BF16GRAPH_PROFILE_ID, PRODUCT_TEXT_BF16GRAPH_PROFILE_ID,
        PRODUCT_AUDIO_LUTGRAPH_PROFILE_ID, PRODUCT_TEXT_LUTGRAPH_PROFILE_ID)


def is_lut_graph_profile(profile: Any) -> bool:
    return isinstance(profile, dict) and profile.get("profile_id") in (
        PRODUCT_AUDIO_LUTGRAPH_PROFILE_ID, PRODUCT_TEXT_LUTGRAPH_PROFILE_ID)


def lut_graph_policy_fields() -> dict[str, Any]:
    return {"audio_nonlinear_policy": AUDIO_NONLINEAR_POLICY, "gelu_erf_policy": GELU_ERF_POLICY,
            **{field: False for field in LUT_NATIVE_FIELDS}}


def product_profile_fields(domain: str, *, version: int = 1) -> dict[str, Any]:
    if domain not in _PRODUCT_PROFILE_IDS:
        raise ValueError("unknown product profile domain")
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError("unknown product profile version")
    result = {
        "profile_id": _PRODUCT_PROFILE_IDS[domain][version - 1],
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
    if version >= 2:
        result["text_graph_bf16_policy"] = TEXT_GRAPH_BF16_POLICY
    if version == 3:
        result.update(lut_graph_policy_fields())
    return result


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def validate_product_profile(profile: dict[str, Any], domain: str,
                             error: type[ValueError] = ValueError) -> None:
    version = 3 if is_lut_graph_profile(profile) else 2 if is_bf16_graph_profile(profile) else 1
    for key, expected in product_profile_fields(domain, version=version).items():
        if key not in profile or _canonical(profile[key]) != _canonical(expected):
            raise error("native product profile differs at " + key)
    if version == 1 and "text_graph_bf16_policy" in profile:
        raise error("native product profile differs at text_graph_bf16_policy: v2 identity required")
    if version < 3:
        for field in lut_graph_policy_fields():
            if field in profile:
                raise error("native product profile differs at " + field + ": v3 identity required")


def reference_execution_fields(profile: dict[str, Any]) -> dict[str, Any]:
    return {"reference_execution_profile": dict(HF_REFERENCE_EXECUTION_PROFILE)} if is_product_profile(profile) else {}


def native_product_build_fields(profile: dict[str, Any] | None = None) -> dict[str, Any]:
    result = {"lut": True, "lut_sfu": True, "lut_sfu_tanh": True,
              "lut_div_high_precision": True, "bf16_pipeline": True,
              "gdn_step_bf16": True, "bf16_fma": False, "sage_compiled": True,
              "q64": True, "bf16_scale": True}
    if is_bf16_graph_profile(profile):
        # Effective LLAMA graph capability derived from the existing pipeline,
        # not an independently selectable compile or runtime option.
        result["glmasr_bf16_pipeline"] = result["bf16_pipeline"]
    if is_lut_graph_profile(profile):
        result.update(lut_graph_policy_fields())
    return result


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


def validate_text_bf16_graph_observations(evidence: Any, profile: dict[str, Any],
                                          error: type[ValueError] = ValueError) -> None:
    """Validate GLM's fixed 28-layer contract and sampled BF16 stores, not GPU hits."""
    if not is_bf16_graph_profile(profile):
        return
    if not isinstance(evidence, dict):
        raise error("text BF16 graph evidence is missing")
    if evidence.get("schema") != "reex.glmasr-bf16-graph-observations.v1":
        raise error("text BF16 graph evidence schema differs")
    if evidence.get("policy") != profile["text_graph_bf16_policy"]:
        raise error("text BF16 graph evidence policy differs")
    # This evaluator is bound to GLM-ASR-Nano, not a configurable tiny-model test.
    if (type(evidence.get("expected_model_layers")) is not int or
            evidence["expected_model_layers"] != GLMASR_TEXT_MODEL_LAYERS):
        raise error("text BF16 graph model layer count must be 28")
    if evidence.get("graph_observations_are_not_per_layer_gpu_hit_counts") is not True:
        raise error("text BF16 graph observation scope differs")
    if "empty_pruned_graph_observations" in evidence:
        pruned = evidence["empty_pruned_graph_observations"]
        if type(pruned) is not int or pruned < 0:
            raise error("text BF16 graph empty-pruned observation count must be a nonnegative integer")
    rows = evidence.get("boundaries")
    if not isinstance(rows, list):
        raise error("text BF16 graph boundary list is missing")
    kinds = ("q_rope", "k_rope", "attn_residual", "ffn_residual")
    required = {("input_consumed", -1)} | {
        (kind, layer) for layer in range(GLMASR_TEXT_MODEL_LAYERS) for kind in kinds}
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise error("text BF16 graph boundary must be an object")
        kind, layer = row.get("kind"), row.get("layer")
        if (kind not in (*kinds, "input_consumed", "cvec") or type(layer) is not int or
                (layer != -1 if kind == "input_consumed" else not 0 <= layer < GLMASR_TEXT_MODEL_LAYERS)):
            raise error("text BF16 graph boundary kind/layer differs")
        key = (kind, layer)
        if key in seen:
            raise error("text BF16 graph duplicate boundary")
        seen.add(key)
        if row.get("input_dtype") != "f32" or row.get("store_dtype") != "bf16":
            raise error("text BF16 graph boundary input/store dtype differs")
        shape = row.get("ne")
        if not isinstance(shape, list) or len(shape) != 4 or any(type(value) is not int or value <= 0 for value in shape):
            raise error("text BF16 graph boundary shape must contain four positive integers")
        for field in ("graph_observations", "executed_sample_checks", "sampled_elements"):
            if type(row.get(field)) is not int or row[field] <= 0:
                raise error("text BF16 graph positive execution/observation counter required: " + field)
        if type(row.get("rne_mismatches")) is not int or row["rne_mismatches"] != 0:
            raise error("text BF16 graph RNE mismatch count must be zero")
    if not required <= seen:
        raise error("text BF16 graph mandatory boundary coverage differs")


def validate_reference_execution(record: dict[str, Any], profile: dict[str, Any],
                                 error: type[ValueError] = ValueError) -> None:
    if is_product_profile(profile) and _canonical(record.get("reference_execution_profile")) != _canonical(HF_REFERENCE_EXECUTION_PROFILE):
        raise error("HF reference execution profile must remain native BF16/eager without REEX product math")
