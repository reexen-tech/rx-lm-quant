"""Explicit authorized HF acceptance worker; no inference imports before the gate."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

from .contracts import (ContractError, EOG, checked_file, identity, read, require,
                        sha, strict_equal, validate_authorization, write)


def preflight_hf(authorized, output):
    """Check the HF-specific file boundary using only metadata and file hashes."""
    bundle = authorized["bundle"]
    binding = bundle["hf_binding"]
    inventory = {(r["path"], r["sha256"]) for r in bundle["files"]}
    for field in ("helper", "generation_config"):
        reference = binding[field]
        require((reference["path"], reference["sha256"]) in inventory, "HF reference absent from inventory: " + field)
        checked_file(reference)
    model_root = Path(binding["model_root"])
    require(model_root.is_absolute() and model_root.is_dir(), "HF model root must be an existing absolute directory")
    for name in ("model.safetensors", "config.json", "processor_config.json", "tokenizer.json",
                 "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        target = model_root / name
        require(any(Path(r["path"]) == target for r in bundle["files"]), "HF model file not frozen: " + name)
    generation = read(binding["generation_config"]["path"])
    for key, value in bundle["generation"].items():
        if key != "seed":
            require(strict_equal(generation.get(key), value), "HF effective generation changed: " + key)
    require(generation.get("min_length") == 0 and generation.get("output_logits") is True
            and generation.get("output_scores") is True and generation.get("return_dict_in_generate") is True,
            "HF effective generation capture/minimum configuration differs")
    selection = read(bundle["selection"]["path"])
    require(selection["mode"] == "holdout-locked" and len(selection["samples"]) == 200,
            "HF formal selection lost locked split or coverage")
    for row in selection["samples"]:
        require(row["split"] == "holdout" and Path(row["id"]).name == row["id"] and row["id"] not in ("", ".", ".."),
                "invalid formal HF sample identity")
        frozen = row["data_identity"]["sample"]
        require(row["pcm_sha256"] == frozen["canonical_pcm"]["sha256"]
                and row["samples"] == frozen["samples"], "HF canonical PCM identity differs")
        pcm_path = Path(row["pcm_f32"])
        require(pcm_path.is_absolute(), "HF PCM path must remain absolute")
        require(any(r["sha256"] == row["pcm_sha256"] and r.get("bytes") == row["samples"] * 4
                    for r in bundle["files"]), "HF PCM absent from frozen inventory")
    require(not output.exists(), "formal HF output already exists")
    return binding, generation, selection["samples"]


def _import_helper(path):
    spec = importlib.util.spec_from_file_location("glmasr_authorized_hf_helpers", path)
    require(spec is not None and spec.loader is not None, "HF helper cannot be imported")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    for name in ("waveform_for", "save_tensor", "FirstTokenTimer", "describe_objects"):
        require(callable(getattr(helper, name, None)), "missing reviewed HF helper: " + name)
    return helper


def run_authorized(authorized, output, binding, generation_dict, samples):
    # Imports below this boundary require the complete real authorization chain above.
    import importlib
    import importlib.metadata
    import inspect
    import platform
    import resource
    import shutil
    import time
    import types

    import numpy as np
    import torch
    import transformers
    from transformers import AutoProcessor, GenerationConfig, GlmAsrForConditionalGeneration

    helper = _import_helper(binding["helper"]["path"])
    bundle = authorized["bundle"]
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, output / "worker-snapshot.py")
    shutil.copyfile(binding["helper"]["path"], output / "helper-snapshot.py")
    authorization = {key: authorized[key] for key in ("bundle_sha256", "decisions_sha256", "confirmation_sha256")}
    manifest = {"schema": "glmasr-formal-hf-v1", "group": "hf", "authorization": authorization,
        "input_manifest": bundle["selection"], "generation": bundle["generation"],
        "context_requested": bundle["common_context"], "context_effective": bundle["common_context"],
        "samples": [], "sample_count_expected": len(samples), "quality_accepted": None,
        "hf_independent_file_decode_parity": "UNVERIFIED", "input_boundary": "shared frozen mono16k F32 canonical PCM"}
    write(output / "authorized-inputs.json", {"authorization": authorization, "selection": bundle["selection"], "samples": samples})
    torch.set_num_threads(4)
    torch.manual_seed(bundle["generation"]["seed"])
    np.random.seed(bundle["generation"]["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    processor = AutoProcessor.from_pretrained(binding["model_root"], local_files_only=True)
    tokenizer = processor.tokenizer
    messages = [{"role": "user", "content": [{"type": "audio"},
        {"type": "text", "text": processor.default_transcription_prompt}]}]
    write(output / "prompt-contract.json", {"messages": messages,
        "rendered_before_audio_expansion": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
        "unexpanded_input_ids": tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True),
        "default_transcription_prompt": processor.default_transcription_prompt,
        "add_generation_prompt": True, "typed_audio_template": True})
    write(output / "processor-effective.json", {"feature_extractor": processor.feature_extractor.to_dict(),
        "default_prompt": processor.default_transcription_prompt, "chat_template": processor.chat_template,
        "special_tokens": tokenizer.special_tokens_map, "special_ids": tokenizer.all_special_ids,
        "max_audio_len_declared_s": processor.max_audio_len, "retained_audio_limit_samples": 10080000,
        "hf_independent_file_decode_parity": "UNVERIFIED"})
    write(output / "environment.json", {"python": sys.version, "platform": platform.platform(),
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "transformers": transformers.__version__, "device": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0), "seed": bundle["generation"]["seed"],
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "weight_dtype": "bfloat16", "features_dtype": "bfloat16", "mel_cpu_dtype": "float32",
        "attention_audio": "eager", "attention_text": "eager", "binding": binding})
    source_dir = output / "hf-sources"
    source_dir.mkdir()
    sources = []
    for name in ("transformers.models.glmasr.modeling_glmasr", "transformers.models.glmasr.processing_glmasr",
                 "transformers.models.llama.modeling_llama", "transformers.models.whisper.feature_extraction_whisper",
                 "transformers.generation.utils", "transformers.generation.logits_process",
                 "transformers.generation.stopping_criteria", "transformers.generation.configuration_utils",
                 "transformers.cache_utils", "transformers.processing_utils", "transformers.audio_utils"):
        source = Path(inspect.getfile(importlib.import_module(name)))
        target = source_dir / (name + ".py")
        shutil.copyfile(source, target)
        sources.append({"module": name, "original": identity(source), "snapshot": identity(target)})
    write(output / "hf-source-manifest.json", sources)
    write(output / "source-model-manifest.json", [r for r in bundle["files"]
          if Path(r["path"]).parent == Path(binding["model_root"])])
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = GlmAsrForConditionalGeneration.from_pretrained(binding["model_root"], local_files_only=True,
                dtype=torch.bfloat16, attn_implementation="eager").to("cuda:0").eval()
    torch.cuda.synchronize()
    manifest["load_to_gpu_s"] = time.perf_counter() - started
    manifest["load_kind"] = "new process; OS page cache not controlled"
    write(output / "model-effective.json", model.config.to_dict())
    generation = GenerationConfig.from_dict(generation_dict)
    write(output / "generation-config.json", generation.to_dict())
    generation_runtime = {}
    for method_name in ("_get_logits_processor", "_get_stopping_criteria"):
        original = getattr(model, method_name)

        def capture(self, *values, _original=original, _name=method_name, **kwargs):
            objects = _original(*values, **kwargs)
            generation_runtime[_name] = helper.describe_objects(objects)
            return objects

        setattr(model, method_name, types.MethodType(capture, model))
    with torch.inference_mode():
        for order, record in enumerate(samples):
            folder = output / record["id"]
            folder.mkdir()
            result = {"id": record["id"], "order": order, "source_order": record["data_identity"]["sample"]["order"],
                "split": "holdout", "language": record["language"], "data_record": record,
                "status": "error", "output_ids": [], "transcription": "", "stop_reason": "error",
                "input_truncated": None, "output_truncated": None, "cer_wer_evaluated_by_this_tool": False}
            cpu = inputs = generated = None
            generation_runtime.clear()
            try:
                waveform, pcm = helper.waveform_for(record)
                started = time.perf_counter()
                cpu = processor.apply_transcription_request(waveform, processor_kwargs={"sampling_rate": 16000})
                prepare_s = time.perf_counter() - started
                input_ids = cpu["input_ids"][0].tolist()
                frames = cpu["input_features_mask"].sum(-1).tolist()
                valid_projector = [((int(count) + 1) // 2) // 4 for count in frames]
                require(input_ids.count(59260) == sum(valid_projector), "HF placeholder/projector count mismatch")
                length = len(input_ids)
                budget = min(bundle["generation"]["max_new_tokens"], bundle["common_context"] - length)
                result.update({"pcm": pcm, "input_ids": input_ids, "prompt_length": length,
                    "valid_mel_frames": frames, "valid_projector_frames": valid_projector,
                    "audio_token_count": sum(valid_projector), "context_requested": bundle["common_context"],
                    "context_effective": bundle["common_context"], "generation_budget": budget,
                    "configured_max_new_tokens": 500, "input_truncated": len(waveform) > 10080000,
                    "original_samples": len(waveform), "retained_samples": min(len(waveform), 10080000),
                    "input_truncated_samples": max(0, len(waveform) - 10080000),
                    "input_truncation_warning": "retain first 21 waveform windows (630s)" if len(waveform) > 10080000 else None})
                require(budget > 0, "context_no_generation_capacity")
                input_mask = helper.save_tensor(folder, "input-feature-mask", cpu["input_features_mask"], "BT")
                inputs = cpu.to("cuda:0", dtype=torch.bfloat16)
                result["attention_mask"] = inputs["attention_mask"][0].tolist()
                result["audio_positions"] = [i for i, token in enumerate(input_ids) if token == 59260]
                torch.cuda.synchronize()
                started = time.perf_counter()
                timer = helper.FirstTokenTimer()
                generated = model.generate(**inputs, generation_config=generation, max_new_tokens=budget, streamer=timer)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                new_tokens = generated.sequences[0, length:].tolist()
                result["output_ids"] = new_tokens
                result["generated_tokens"] = len(new_tokens)
                require(bool(new_tokens) and len(new_tokens) <= budget and not any(t in EOG for t in new_tokens[:-1]),
                        "invalid or unbounded HF generated sequence")
                require(len(generated.logits) == len(generated.scores) == len(new_tokens), "HF logit/ID coverage differs")
                for raw, effective in zip(generated.logits, generated.scores):
                    require(bool(torch.isfinite(raw).all()) and bool(torch.isfinite(effective).all()), "nonfinite HF generation logits")
                ended = new_tokens[-1] in EOG
                prefix = new_tokens[:min(16, len(new_tokens) - 1)]
                steps = [step for step in (0, 1, 2, 4, 8, 16) if step <= len(prefix)]
                kv_layers = [{"layer": i, "key_dtype": str(layer.keys.dtype), "value_dtype": str(layer.values.dtype),
                              "key_shape": list(layer.keys.shape), "value_shape": list(layer.values.shape)}
                             for i, layer in enumerate(generated.past_key_values.layers)]
                require(bool(kv_layers) and all(layer["key_dtype"] == layer["value_dtype"] == "torch.bfloat16"
                        for layer in kv_layers), "actual HF KV dtype differs from frozen BF16 contract")
                kv_dtype = kv_layers[0]["key_dtype"]
                reference = {"id": record["id"], "input_ids": input_ids, "teacher_prefix": prefix, "logit_steps": steps,
                    "prefix_source": "same sample actual HF cached greedy output; not a native numerical comparison",
                    "prompt_length": length, "decoder_layers": model.config.text_config.num_hidden_layers,
                    "vocabulary_size": model.config.text_config.vocab_size, "input_features_mask": input_mask,
                    "generation_kv_dtype_actual": kv_dtype, "kv_dtype_actual": kv_dtype, "kv_layers_actual": kv_layers}
                reference["cached_logits"] = helper.save_tensor(folder, "cached-logits",
                    torch.stack([generated.logits[step][0] for step in steps]), "RV")
                reference["cached_processed_logits"] = helper.save_tensor(folder, "cached-processed-logits",
                    torch.stack([generated.scores[step][0] for step in steps]), "RV")
                reference["cached_argmax_ids"] = [int(generated.logits[step].argmax(-1).item()) for step in steps]
                reference["processed_argmax_ids"] = [int(generated.scores[step].argmax(-1).item()) for step in steps]
                write(folder / "reference.json", reference)
                raw_text = tokenizer.decode(new_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                filtered = tokenizer.decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                result.update({"status": "completed", "output_ids": new_tokens, "generated_tokens": len(new_tokens),
                    "stop_reason": "eog" if ended else ("context_limit" if budget < 500 else "max_new_tokens"),
                    "stop_id": new_tokens[-1] if ended else None, "stopped_on_eog": ended,
                    "output_truncated": not ended, "reached_configured_output_limit": len(new_tokens) == 500,
                    "reached_context_output_limit": len(new_tokens) == bundle["common_context"] - length,
                    "raw_text": raw_text, "special_filtered_text": filtered, "transcription": filtered.strip(),
                    "output_decode_contract": "skip all source tokenizer special IDs; clean_up_tokenization_spaces=false; strip outer whitespace",
                    "prepare_s": prepare_s, "generation_s": elapsed, "ttft_s": timer.first_token_s,
                    "generation_rtf": elapsed / (len(waveform) / 16000), "kv_dtype_actual": kv_dtype,
                    "kv_layers_actual": kv_layers,
                    "reference_path": str((folder / "reference.json").relative_to(output)),
                    "asr_accuracy_eligible": True})
            except Exception as exc:
                result.update({"status": "error", "error_type": type(exc).__name__, "error": str(exc), "stop_reason": "error"})
            finally:
                cpu = inputs = generated = None
            write(folder / "result.json", result)
            helper.write_json(folder / "generation-contract.json", {"configured": generation.to_dict(),
                "actual_budget": result.get("generation_budget"), "processors_and_criteria": generation_runtime,
                "eos_ids": EOG, "pad_id": 59246})
            manifest["samples"].append(result)
            print(json.dumps({"id": record["id"], "status": result["status"], "stop_reason": result["stop_reason"]}), flush=True)
    coverage = {"missing": len(samples) - len(manifest["samples"]),
        "execution_errors": sum(s["status"] != "completed" for s in manifest["samples"]),
        "input_truncated": sum(s["input_truncated"] is True for s in manifest["samples"]),
        "output_truncated": sum(s["output_truncated"] is True for s in manifest["samples"]),
        "empty_hypotheses": sum(s["status"] == "completed" and not s["transcription"].strip() for s in manifest["samples"])}
    manifest.update({"status": "completed" if not any(coverage.values()) else "has_failures_or_truncation", "coverage": coverage,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "timing_note": "generation includes encoder/projector/prefill/decode; tensor readback serialization excluded; no SLA",
        "native_numerical_comparison_performed": False})
    write(output / "manifest.json", manifest)
    imported = []
    for name, module in sorted(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if path and Path(path).is_file() and Path(path).suffix in (".py", ".so"):
            imported.append({"module": name, **identity(path)})
    write(output / "imported-python-modules.json", imported)
    write(output / "artifact-manifest.json", [{"path": str(p.relative_to(output)), "bytes": p.stat().st_size, "sha256": sha(p)}
          for p in sorted(output.rglob("*")) if p.is_file()])
    return 0 if manifest["status"] == "completed" else 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--confirmation-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        authorized = validate_authorization(args.bundle, args.decisions, args.confirmation,
                                             args.confirmation_sha, synthetic=False)
        binding, generation, samples = preflight_hf(authorized, args.output)
    except (ContractError, OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "rejected_before_inference_import", "error_type": type(exc).__name__,
                          "reason": str(exc), "model_loaded": False}), file=sys.stderr)
        return 2
    return run_authorized(authorized, args.output, binding, generation, samples)


if __name__ == "__main__":
    raise SystemExit(main())
