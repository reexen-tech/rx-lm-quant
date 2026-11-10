"""Native BF16 HF decoder teacher forcing with original score logits saved as F32."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any

from .dataset import (InputError, VOCABULARY_ALGORITHM, identity, imported_sources, require,
                      sha_file, validate_input, vocabulary_digest, write_json)
from . import profiles as execution_profiles
from .profiles import (PRODUCT_TEXT_PROFILE_ID, is_product_profile, reference_execution_fields,
                       validate_reference_execution)


OUTPUT_SCHEMA = "reex.text-logits-f32-output.v1"


def mapped_libraries() -> dict[str, Any]:
    executable = Path(sys.executable).resolve()
    paths = {executable}
    omitted = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        columns = line.split(maxsplit=5)
        if len(columns) != 6 or not columns[5].startswith("/"):
            continue
        path = Path(columns[5])
        if ".so" in path.name:
            if path.is_file():
                paths.add(path.resolve())
            else:
                omitted.append(columns[5])
    require(not omitted, "mapped shared-library file cannot be read: " + repr(omitted))
    return {"scope": "Actual /proc/self/maps shared libraries and Python executable, after all measured forwards",
            "model_mmaps_excluded": True, "files": [identity(path) for path in sorted(paths)]}


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    require(not args.output_dir.exists(), "output directory already exists")
    require(sha_file(args.dataset) == args.dataset_sha256, "input manifest SHA256 differs")
    document = json.loads(args.dataset.read_bytes())
    validate_input(document)
    profile = document["comparison_profile"]
    if is_product_profile(profile):
        require(profile.get("profile_id") == PRODUCT_TEXT_PROFILE_ID,
                "HF text reference requires the text-domain product profile")
        validate_reference_execution(document, profile, InputError)
    else:
        require(profile.get("kv_type") == "bf16" and profile.get("flash_attention") is False,
                "HF baseline requires explicit BF16 KV and eager attention")
        require(all(profile.get(key) is False for key in ("lut", "bf16_pipeline", "sage")),
                "HF text baseline requires the structure bulk comparison profile")
    require(sha_file(args.model_dir / "model.safetensors") == args.model_sha256, "HF source weight SHA256 differs")
    config = json.loads((args.model_dir / "config.json").read_bytes())
    require(config.get("architectures") == ["GlmAsrForConditionalGeneration"], "unsupported HF source architecture")
    text = config["text_config"]
    require(text["vocab_size"] == document["vocabulary"]["size"], "source vocabulary size differs")
    require(profile["context_length"] <= text["max_position_embeddings"], "context exceeds source model support")
    return document


def _tensor_facts(value: Any, torch: Any, depth: int = 0) -> Any:
    if isinstance(value, torch.Tensor):
        return {"dtype": str(value.dtype), "shape": list(value.shape), "device": str(value.device)}
    if depth >= 2:
        return None
    if isinstance(value, (tuple, list)):
        return [_tensor_facts(item, torch, depth + 1) for item in value]
    if isinstance(value, dict):
        return {str(key): _tensor_facts(item, torch, depth + 1) for key, item in value.items()}
    return None


def run(args: argparse.Namespace, document: dict[str, Any]) -> dict[str, Any]:
    import importlib
    import inspect
    import platform
    import resource
    import time

    import gguf
    import numpy as np
    import torch
    import transformers
    from transformers import AutoTokenizer, GlmAsrForConditionalGeneration
    from llm_quant.glmasr_nano.tokenizer_validation import _source_metadata

    require(torch.cuda.is_available(), "formal HF BF16 text measurement requires CUDA")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name in ("hf_reference.py", "dataset.py"):
        shutil.copyfile(Path(__file__).parent / name, args.output_dir / ("producer-" + name))
    if is_product_profile(document["comparison_profile"]):
        shutil.copyfile(Path(execution_profiles.__file__), args.output_dir / "producer-profiles.py")
    producer_before = {"producer": identity(Path(__file__)),
        "dataset_validation": identity(Path(__file__).parent / "dataset.py"), "dataset": identity(args.dataset),
        "source_model": [identity(args.model_dir / name) for name in
            ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja")]}
    if is_product_profile(document["comparison_profile"]):
        producer_before["execution_profiles"] = identity(Path(execution_profiles.__file__))
    write_json(args.output_dir / "producer-before.json", producer_before)
    profile = document["comparison_profile"]
    torch.set_num_threads(profile.get("threads", 4))
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    source_metadata = _source_metadata(args.model_dir)
    tokens = source_metadata["tokenizer.ggml.tokens"]
    unused_ids = []
    for token_id, (token, token_type) in enumerate(zip(tokens, source_metadata["tokenizer.ggml.token_type"])):
        observed = tokenizer.convert_ids_to_tokens(token_id)
        if token_type == int(gguf.TokenType.UNUSED):
            require(observed is None and token == f"[PAD{token_id}]", "HF unused token source differs")
            unused_ids.append(token_id)
        else:
            require(observed == token, f"HF/source token differs at ID{token_id}")
    require(document["vocabulary"] == {"size": len(tokens), "algorithm": VOCABULARY_ALGORITHM, "sha256": vocabulary_digest(tokens)},
            "actual HF source vocabulary order differs from dataset")
    require(document["bos"] == {"token_id": source_metadata["tokenizer.ggml.bos_token_id"],
        "add_bos": source_metadata["tokenizer.ggml.add_bos_token"],
        "policy": "replace_first" if source_metadata["tokenizer.ggml.add_bos_token"] else "preserve"}, "HF BOS source differs")
    started = time.perf_counter()
    model = GlmAsrForConditionalGeneration.from_pretrained(args.model_dir, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="eager").to("cuda:0").eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - started
    decoder = model.language_model
    parameter_dtypes = sorted({str(parameter.dtype) for parameter in model.parameters()})
    require(parameter_dtypes == ["torch.bfloat16"], "HF source parameters are not all native BF16")
    audio_calls = {"audio_tower": 0, "multi_modal_projector": 0}
    hooks = []
    for name in audio_calls:
        def refuse_audio(module: Any, inputs: Any, module_name: str = name) -> None:
            audio_calls[module_name] += 1
            raise InputError("audio execution is outside the text-only profile: " + module_name)
        hooks.append(getattr(model, name).register_forward_pre_hook(refuse_audio))
    dtype_observations: list[dict[str, Any]] = []
    current_chunk = -1
    for name, module in decoder.named_modules():
        def observe(module: Any, inputs: Any, output: Any, module_name: str = name) -> None:
            dtype_observations.append({"chunk": current_chunk, "module": module_name or "language_model",
                "class": type(module).__name__, "inputs": _tensor_facts(inputs, torch),
                "outputs": _tensor_facts(output, torch)})
        hooks.append(module.register_forward_hook(observe))
    source_snapshots = []
    source_dir = args.output_dir / "hf-source"
    source_dir.mkdir()
    for name in ("transformers.models.glmasr.modeling_glmasr", "transformers.models.llama.modeling_llama",
                 "transformers.cache_utils", "transformers.masking_utils", "transformers.modeling_rope_utils"):
        path = Path(inspect.getfile(importlib.import_module(name)))
        copied = source_dir / (name + ".py")
        shutil.copyfile(path, copied)
        source_snapshots.append({"module": name, "original": identity(path), "snapshot": identity(copied)})
    write_json(args.output_dir / "hf-source-manifest.json", source_snapshots)
    result = {"schema": OUTPUT_SCHEMA, "status": "RUNNING", "mode": document["mode"],
        "dataset": identity(args.dataset), "vocabulary": document["vocabulary"], "bos": document["bos"],
        "comparison_profile": profile,
        **reference_execution_fields(profile),
        "producer": {"kind": "transformers-native-bf16-text-decoder", "source": identity(Path(__file__)),
            "loading_scope": "Complete GlmAsrForConditionalGeneration source loaded in BF16; only language_model executes",
            "weight_dtype": "torch.bfloat16", "float32_compute_promotion": False,
            "logits_serialization": "Original HF output converted losslessly to float32-le; no F16/BF16/uint16 compression step",
            "hf_bulk_call": "One full-context forward per chunk; actual native ubatch execution is a separate framework implementation",
            "unused_source_and_gguf_vocabulary_ids": unused_ids},
        "model": {"root": str(args.model_dir.resolve()), "weights": identity(args.model_dir / "model.safetensors"),
            "config": identity(args.model_dir / "config.json"), "parameter_dtypes": parameter_dtypes,
            "language_parameters": sum(parameter.numel() for parameter in decoder.parameters()),
            "all_loaded_parameters": sum(parameter.numel() for parameter in model.parameters())},
        "effective_runtime": {"torch": torch.__version__, "transformers": transformers.__version__,
            "python": sys.version, "platform": platform.platform(), "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0),
            "attention_implementation": decoder.config._attn_implementation,
            "use_cache": True, "past_key_values_initial": None, "attention_mask": "all-valid plus source causal mask",
            "position_ids": "0..context_length-1 independently each chunk", "seed": 0,
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "sampling": "none; teacher-forced prefix; generation top_p is neither read nor changed"},
        "load_to_gpu_s": load_s, "chunks": [], "quality_thresholds": None,
        "scope": "Text-only logits measurement; not ASR/M4 holdout/M6 matrix/audio Q4/release"}
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for chunk in document["chunks"]:
            current_chunk = chunk["index"]
            directory = args.output_dir / f"chunk-{current_chunk:03d}"
            directory.mkdir()
            ids = torch.tensor([chunk["input_ids"]], dtype=torch.int64, device="cuda:0")
            positions = torch.arange(ids.shape[1], dtype=torch.int64, device="cuda:0")[None, :]
            attention_mask = torch.ones_like(ids)
            score_positions = torch.tensor(chunk["score_positions"], dtype=torch.int64, device="cuda:0")
            torch.cuda.synchronize()
            started = time.perf_counter()
            output = decoder(input_ids=ids, attention_mask=attention_mask, position_ids=positions,
                past_key_values=None, use_cache=True, return_dict=True, logits_to_keep=score_positions)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            logits = output.logits
            shape = [len(chunk["score_positions"]), document["vocabulary"]["size"]]
            require(list(logits.shape) == [1, *shape], "HF returned logits shape differs")
            require(logits.dtype in (torch.bfloat16, torch.float32) and bool(torch.isfinite(logits).all()),
                    "invalid HF native logits dtype or NaN/Inf")
            kv = []
            require(output.past_key_values is not None, "HF did not return actual KV cache")
            for layer_index, layer in enumerate(output.past_key_values.layers):
                require(layer.keys.dtype == layer.values.dtype == torch.bfloat16, "actual HF KV dtype differs")
                require(layer.keys.shape[-2] == layer.values.shape[-2] == ids.shape[1], "actual HF KV length differs")
                kv.append({"layer": layer_index, "key_dtype": str(layer.keys.dtype), "value_dtype": str(layer.values.dtype),
                    "key_shape": list(layer.keys.shape), "value_shape": list(layer.values.shape)})
            require(len(kv) == model.config.text_config.num_hidden_layers, "actual HF KV layer count differs")
            values = logits[0].detach().to(dtype=torch.float32, device="cpu").contiguous().numpy().astype("<f4", copy=False)
            require(values.shape == tuple(shape) and np.isfinite(values).all(), "invalid serialized score logits")
            path = directory / "logits.f32"
            with path.open("xb") as stream:
                stream.write(memoryview(values).cast("B"))
            record = {key: chunk[key] for key in ("index", "raw_input_ids", "input_ids", "score_positions", "target_ids",
                "token_offset_begin", "token_offset_end", "input_ids_sha256", "score_identity_sha256")}
            record.update({"logits": {"path": str(path.relative_to(args.output_dir)), "bytes": path.stat().st_size,
                "sha256": sha_file(path), "dtype": "float32-le", "shape": shape},
                "hf_original_logits_dtype": str(logits.dtype), "decoder_forward_s": elapsed,
                "actual_kv": kv, "cache_reset": "past_key_values=None for this independent chunk",
                "raw_argmax_ids": values.argmax(axis=1).tolist()})
            write_json(directory / "record.json", record)
            result["chunks"].append(record)
            print(json.dumps({"chunk": current_chunk, "rows": shape[0], "vocab": shape[1], "forward_s": elapsed,
                "native_logits_dtype": str(logits.dtype), "audio_calls": audio_calls}), flush=True)
            del values, logits, output, ids, positions, attention_mask, score_positions
    for hook in hooks:
        hook.remove()
    require(not any(audio_calls.values()), "text-only measurement executed audio")
    require(sha_file(args.dataset) == args.dataset_sha256 and sha_file(args.model_dir / "model.safetensors") == args.model_sha256,
            "input/model changed during HF measurement")
    require(len(result["chunks"]) == profile["chunk_count"], "INCOMPLETE: HF chunk coverage differs")
    producer_after = {"producer": identity(Path(__file__)), "dataset_validation": identity(Path(__file__).parent / "dataset.py"),
        "source_model": [identity(args.model_dir / name) for name in
            ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja")]}
    if is_product_profile(profile):
        producer_after["execution_profiles"] = identity(Path(execution_profiles.__file__))
    require(all(producer_after[key] == producer_before[key] for key in producer_after), "producer or source files changed during HF execution")
    require(all(sha_file(Path(entry["original"]["path"])) == entry["original"]["sha256"] for entry in source_snapshots),
            "actual HF implementation source changed during execution")
    write_json(args.output_dir / "producer-after.json", producer_after)
    write_json(args.output_dir / "mapped-libraries.json", mapped_libraries())
    result.update({"status": "completed_measurement_pending_independent_review", "audio_forward_calls": audio_calls,
        "chunk_count": len(result["chunks"]), "input_positions": profile["chunk_count"] * profile["context_length"],
        "scored_positions": sum(record["logits"]["shape"][0] for record in result["chunks"]),
        "resources": {"cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}})
    write_json(args.output_dir / "dtype-observations.json", dtype_observations)
    write_json(args.output_dir / "manifest.json", result)
    write_json(args.output_dir / "imported-python-modules.json", imported_sources())
    write_json(args.output_dir / "artifact-manifest.json", [identity(path) for path in sorted(args.output_dir.rglob("*")) if path.is_file()])
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        document = preflight(args)
    except (InputError, OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "rejected_before_model_load", "model_loaded": False, "reason": str(exc)}), file=sys.stderr)
        return 2
    try:
        result = run(args, document)
    except Exception as exc:
        if args.output_dir.is_dir() and not (args.output_dir / "failure.json").exists():
            write_json(args.output_dir / "failure.json", {"status": "failed", "error_type": type(exc).__name__, "reason": str(exc)})
        raise
    print(json.dumps({"status": result["status"], "chunks": result["chunk_count"], "scored_positions": result["scored_positions"],
        "manifest": identity(args.output_dir / "manifest.json"), "audio_forward_calls": result["audio_forward_calls"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
