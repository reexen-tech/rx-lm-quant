"""Complete native BF16 HF audio-serving greedy targets and raw F32 logits, dev only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

from .contract import (ContractError, EOG, OUTPUT_SCHEMA, REFERENCE_SCHEMA, VOCABULARY,
                       digest, identity, imported_sources, read_json, require, same,
                       sha_file, target_identity, validate_pcm, validate_profile,
                       validate_reference, validate_selection, vocabulary_digest, write_json)
from llm_quant.logits_precision import profiles as execution_profiles
from llm_quant.logits_precision.profiles import reference_execution_fields


def preflight(args: argparse.Namespace) -> tuple[dict, dict]:
    require(not args.output_dir.exists(), "audio HF output directory already exists")
    require(sha_file(args.dataset) == args.dataset_sha256, "audio selection SHA differs")
    require(sha_file(args.profile) == args.profile_sha256, "audio profile SHA differs")
    selection, profile = read_json(args.dataset), validate_profile(read_json(args.profile))
    for sample in validate_selection(selection):
        validate_pcm(sample, args.dataset.parent)
    require(sha_file(args.model_dir / "model.safetensors") == args.model_sha256, "HF source weight SHA differs")
    config = read_json(args.model_dir / "config.json")
    require(config.get("architectures") == ["GlmAsrForConditionalGeneration"], "unsupported audio source architecture")
    require(config["text_config"]["vocab_size"] == VOCABULARY["size"], "HF source vocabulary size differs")
    require(profile["context_length"] <= config["text_config"]["max_position_embeddings"], "HF source context capacity differs")
    return selection, profile


def run(args: argparse.Namespace, selection: dict, profile: dict) -> dict:
    import importlib
    import inspect
    import platform
    import resource
    import time

    import gguf
    import numpy as np
    import torch
    import transformers
    from transformers import AutoProcessor, GlmAsrForConditionalGeneration
    from llm_quant.glmasr_nano.tokenizer_validation import _source_metadata
    from llm_quant.logits_precision.hf_reference import _tensor_facts, mapped_libraries

    require(torch.cuda.is_available(), "audio HF BF16 measurement requires CUDA")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    source_dir = out / "producer-sources"
    source_dir.mkdir()
    for name in ("contract.py", "hf_reference.py"):
        shutil.copyfile(Path(__file__).parent / name, source_dir / name)
    product_sources = []
    if execution_profiles.is_product_profile(profile):
        shutil.copyfile(Path(execution_profiles.__file__), source_dir / "comparison-profiles.py")
        product_sources = [identity(path) for path in (Path(__file__), Path(__file__).parent / "contract.py",
                                                       Path(execution_profiles.__file__))]
    write_json(out / "selected-inputs.json", {"schema": "reex.audio-logits-selected.v1", "mode": selection["mode"],
        "manifest": identity(args.dataset), "comparison_profile": profile, "vocabulary": VOCABULARY,
        "samples": selection["samples"], **reference_execution_fields(profile)})
    write_json(out / "producer-before.json", {"dataset": identity(args.dataset), "profile": identity(args.profile),
        "producer": identity(Path(__file__)), "contract": identity(Path(__file__).parent / "contract.py"),
        "model_files": [identity(args.model_dir / name) for name in ("model.safetensors", "config.json",
            "processor_config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja")]})
    torch.set_num_threads(profile["threads"])
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
    tokenizer = processor.tokenizer
    metadata = _source_metadata(args.model_dir)
    tokens = metadata["tokenizer.ggml.tokens"]
    unused = []
    for token_id, (token, token_type) in enumerate(zip(tokens, metadata["tokenizer.ggml.token_type"])):
        observed = tokenizer.convert_ids_to_tokens(token_id)
        if token_type == int(gguf.TokenType.UNUSED):
            require(observed is None and token == f"[PAD{token_id}]", "HF unused vocabulary ID differs")
            unused.append(token_id)
        else:
            require(observed == token, f"HF source vocabulary differs at ID{token_id}")
    same({"size": len(tokens), "algorithm": VOCABULARY["algorithm"], "sha256": vocabulary_digest(tokens)},
         VOCABULARY, "actual HF vocabulary order")
    same(metadata["tokenizer.ggml.bos_token_id"], 59246, "source BOS")
    same(metadata["tokenizer.ggml.add_bos_token"], False, "source add_bos")
    messages = [{"role": "user", "content": [{"type": "audio"},
        {"type": "text", "text": processor.default_transcription_prompt}]}]
    template_tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if hasattr(template_tokens, "keys"):
        template_tokens = template_tokens["input_ids"]
    write_json(out / "prompt-contract.json", {"messages": messages,
        "rendered_before_audio_expansion": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
        "unexpanded_input_ids": template_tokens,
        "default_transcription_prompt": processor.default_transcription_prompt, "typed_audio_template": True})
    write_json(out / "processor-effective.json", {"feature_extractor": processor.feature_extractor.to_dict(),
        "chat_template": processor.chat_template, "special_tokens": tokenizer.special_tokens_map,
        "special_ids": tokenizer.all_special_ids, "default_prompt": processor.default_transcription_prompt,
        "input_boundary": "shared frozen mono16k canonical PCM; independent HF file decode parity UNVERIFIED"})
    snapshots = []
    for name in ("transformers.models.glmasr.modeling_glmasr", "transformers.models.glmasr.processing_glmasr",
                 "transformers.models.llama.modeling_llama", "transformers.cache_utils", "transformers.audio_utils",
                 "transformers.models.whisper.feature_extraction_whisper", "transformers.generation.utils"):
        path = Path(inspect.getfile(importlib.import_module(name)))
        copied = source_dir / (name + ".py")
        shutil.copyfile(path, copied)
        snapshots.append({"module": name, "original": identity(path), "snapshot": identity(copied)})
    write_json(out / "hf-source-manifest.json", snapshots)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = GlmAsrForConditionalGeneration.from_pretrained(args.model_dir, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="eager").to("cuda:0").eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - started
    require(sorted({str(p.dtype) for p in model.parameters()}) == ["torch.bfloat16"], "HF parameters are not all native BF16")
    require(model.audio_tower.config._attn_implementation == model.language_model.config._attn_implementation == "eager",
            "HF actual audio/text attention must be eager")
    generation = model.generation_config
    for key, value in {"do_sample": False, "num_beams": 1, "max_new_tokens": 500, "min_length": 0,
        "min_new_tokens": 0, "repetition_penalty": 1.0, "length_penalty": 1.0, "no_repeat_ngram_size": 0,
        "use_cache": True, "return_dict_in_generate": True, "output_logits": True, "output_scores": True,
        "eos_token_id": list(EOG), "pad_token_id": 59246}.items():
        setattr(generation, key, value)
    write_json(out / "generation-config.json", generation.to_dict())
    manifest = {"schema": OUTPUT_SCHEMA, "kind": "hf", "status": "RUNNING", "mode": selection["mode"],
        "selection": identity(args.dataset), "comparison_profile": profile, "vocabulary": VOCABULARY,
        "sample_count_expected": len(selection["samples"]), "samples": [], "load_to_gpu_s": load_s,
        **reference_execution_fields(profile),
        "producer": {"source": identity(Path(__file__)), "kind": "HF-native-bf16-complete-audio-serving",
            "float32_compute_promotion": False, "default_internal_f32_reductions": "preserved",
            "logits_serialization": "original returned logits losslessly expanded to little-endian F32",
            "unused_vocabulary_ids": unused},
        "model": {"root": str(args.model_dir), "weights": identity(args.model_dir / "model.safetensors")},
        "runtime": {"python": sys.version, "torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0), "platform": platform.platform(),
            "attention_audio": model.audio_tower.config._attn_implementation,
            "attention_text": model.language_model.config._attn_implementation,
            "tf32": False, "seed": 0, "actual_parameter_dtype": "torch.bfloat16"},
        "holdout_inferred": False, "quality_thresholds": None, "quality_accepted": None,
        "hf_independent_file_decode_parity": "UNVERIFIED", "real_mer_quality": "UNVERIFIED"}

    def save(folder: Path, name: str, tensor: torch.Tensor) -> dict:
        original_dtype = str(tensor.dtype)
        array = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().astype("<f4", copy=False)
        require(bool(np.isfinite(array).all()), "nonfinite HF payload: " + name)
        path = folder / (name + ".f32")
        with path.open("xb") as stream:
            stream.write(memoryview(array).cast("B"))
        return {"path": path.name, "bytes": path.stat().st_size, "sha256": sha_file(path),
                "shape": list(array.shape), "dtype": "float32-le", "source_dtype": original_dtype}

    class FirstTokenTimer:
        def __init__(self):
            self.started = time.perf_counter()
            self.calls = 0
            self.first_token_s = None
        def put(self, value):
            self.calls += 1
            if self.calls == 2:
                torch.cuda.synchronize()
                self.first_token_s = time.perf_counter() - self.started
        def end(self):
            pass

    with torch.inference_mode():
        for order, sample in enumerate(selection["samples"]):
            folder = out / sample["id"]
            folder.mkdir()
            result = {"id": sample["id"], "order": order, "language": sample.get("language"), "source": sample,
                "status": "error", "output_ids": [], "transcription": "", "stop_reason": "error"}
            hooks = []
            generated = inputs = cpu = None
            try:
                pcm_path = validate_pcm(sample, args.dataset.parent)
                waveform = np.fromfile(pcm_path, dtype="<f4")
                started = time.perf_counter()
                cpu = processor.apply_transcription_request(waveform, processor_kwargs={"sampling_rate": 16000})
                prepare_s = time.perf_counter() - started
                ids = cpu["input_ids"][0].tolist()
                length = len(ids)
                frames = [int(v) for v in cpu["input_features_mask"].sum(-1).tolist()]
                valid = [((n + 1) // 2) // 4 for n in frames]
                audio_positions = [i for i, t in enumerate(ids) if t == 59260]
                require(bool(audio_positions) and len(audio_positions) == sum(valid), "HF audio placeholder/valid length differs")
                budget = min(500, profile["context_length"] - length)
                require(budget > 0, "audio context has no generation capacity")
                front = {"input_mel_f32": save(folder, "input-mel-f32", cpu["input_features"]),
                    "input_features_mask": save(folder, "input-features-mask", cpu["input_features_mask"]),
                    "windows": [{"index": i, "sample_offset": i * 480000,
                        "valid_samples": min(480000, max(0, len(waveform) - i * 480000)),
                        "valid_mel_frames": n, "valid_projector_frames": valid[i]}
                        for i, n in enumerate(frames)],
                    "frontend_source": identity(Path(inspect.getfile(type(processor.feature_extractor))))}
                inputs = cpu.to("cuda:0", dtype=torch.bfloat16)
                front["input_mel_bf16_as_f32"] = save(folder, "input-mel-bf16", inputs["input_features"])
                calls = {"audio_tower": 0, "multi_modal_projector": 0, "language_model": 0}
                observations = []
                stage_times = {}
                stage_starts = {}
                placement = {}
                for name in calls:
                    module = getattr(model, name)
                    def before(module, args_, kwargs, label=name):
                        calls[label] += 1
                        if label != "language_model":
                            torch.cuda.synchronize()
                            stage_starts[label] = time.perf_counter()
                        if label == "language_model" and calls[label] == 1:
                            embedding = kwargs.get("inputs_embeds")
                            require(embedding is not None and list(embedding.shape[:2]) == [1, length],
                                    "actual HF decoder audio embedding placement absent")
                            placement["decoder_input_embeddings"] = save(folder, "decoder-prefill-input-embeddings", embedding)
                            placement["audio_positions"] = audio_positions
                            placement["shape"] = list(embedding.shape)
                    def after(module, args_, output, label=name):
                        if label != "language_model":
                            torch.cuda.synchronize()
                            stage_times[label] = stage_times.get(label, 0.0) + time.perf_counter() - stage_starts[label]
                        if calls[label] == 1:
                            observations.append({"module": label, "inputs": _tensor_facts(args_, torch),
                                                 "outputs": _tensor_facts(output, torch)})
                        if label == "multi_modal_projector":
                            placement["projector_output"] = save(folder, "actual-projector-output", output)
                    hooks.append(module.register_forward_pre_hook(before, with_kwargs=True))
                    hooks.append(module.register_forward_hook(after))
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                timer = FirstTokenTimer()
                started = time.perf_counter()
                generated = model.generate(**inputs, generation_config=generation, max_new_tokens=budget, streamer=timer)
                torch.cuda.synchronize()
                generation_s = time.perf_counter() - started
                targets = generated.sequences[0, length:].tolist()
                require(bool(targets) and len(targets) <= budget and all(t not in EOG for t in targets[:-1]),
                        "invalid HF greedy target sequence")
                require(len(generated.logits) == len(generated.scores) == len(targets), "HF raw F32 target row count differs")
                require(calls["audio_tower"] > 0 and calls["multi_modal_projector"] > 0 and calls["language_model"] > 0,
                        "actual HF audio encoder/projector/decoder did not execute")
                ended = targets[-1] in EOG
                raw = torch.stack([row[0] for row in generated.logits])
                require(raw.shape == (len(targets), VOCABULARY["size"]), "HF original logits shape differs")
                descriptor = save(folder, "complete-greedy-raw-logits", raw)
                kv = []
                for i, layer in enumerate(generated.past_key_values.layers):
                    require(layer.keys.dtype == layer.values.dtype == torch.bfloat16, "actual HF KV is not BF16")
                    kv.append({"layer": i, "key_dtype": str(layer.keys.dtype), "value_dtype": str(layer.values.dtype),
                        "key_shape": list(layer.keys.shape), "value_shape": list(layer.values.shape)})
                require(len(kv) == model.config.text_config.num_hidden_layers, "actual HF KV layer count differs")
                rows = [{"step": i, "prefix_length": i, "prediction_position": length + i - 1,
                    "target_position": length + i, "target_id": t, "part": "eog" if i == len(targets) - 1 and ended else "body",
                    "score": True} for i, t in enumerate(targets)]
                reference = {"schema": REFERENCE_SCHEMA, "id": sample["id"], "pcm_sha256": sample["pcm_sha256"],
                    "samples": sample["samples"], "input_ids": ids, "prompt_length": length,
                    "audio_positions": audio_positions, "attention_mask": inputs["attention_mask"][0].tolist(),
                    "teacher_prefix": targets[:-1] if ended else targets, "target_ids": targets,
                    "score_mask": [1] * len(targets), "rows": rows, "logit_steps": list(range(len(targets))),
                    "prefix_source": "same actual HF native BF16 complete cached greedy history; first natural EOG included as target only",
                    "prefix_source_truncated": not ended, "input_truncated": len(waveform) > 10080000,
                    "comparison_profile": profile, "vocabulary": VOCABULARY, "front_end": front,
                    **reference_execution_fields(profile),
                    "embedding_placement": placement, "actual_calls": calls, "stage_dtype_observations": observations,
                    "kv_dtype_actual": "torch.bfloat16", "kv_layers_actual": kv, "cached_logits": descriptor,
                    "hf_original_logits_dtype": str(raw.dtype), "cached_argmax_ids": raw.argmax(-1).tolist()}
                reference["target_identity_sha256"] = digest(target_identity(reference))
                write_json(folder / "reference.json", reference)
                result.update({"status": "completed" if ended else "INCOMPLETE", "output_ids": targets,
                    "generated_tokens": len(targets), "transcription": tokenizer.decode(targets, skip_special_tokens=True,
                        clean_up_tokenization_spaces=False).strip(),
                    "raw_text": tokenizer.decode(targets, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                    "stop_reason": "eog" if ended else ("context_limit" if budget < 500 else "max_new_tokens"),
                    "output_truncated": not ended, "input_truncated": len(waveform) > 10080000,
                    "input_ids": ids, "prompt_length": length, "generation_budget": budget,
                    "reference_path": str((folder / "reference.json").relative_to(out)), "actual_calls": calls,
                    "prepare_s": prepare_s, "generation_s": generation_s, "ttft_s": timer.first_token_s,
                    "generation_rtf": generation_s / (len(waveform) / 16000), "stage_forward_s": stage_times,
                    "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "process_lifetime_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
                validate_reference(reference, sample, profile)
            except Exception as exc:
                result.update({"status": "error", "error_type": type(exc).__name__, "error": str(exc)})
            finally:
                for hook in hooks:
                    hook.remove()
                generated = inputs = cpu = None
            write_json(folder / "result.json", result)
            manifest["samples"].append(result)
            print(json.dumps({"id": sample["id"], "status": result["status"], "error": result.get("error"),
                              "tokens": len(result["output_ids"])}), flush=True)
    manifest.update({"status": "MEASUREMENT_COMPLETE_PENDING_INDEPENDENT_REVIEW" if all(
        row["status"] == "completed" for row in manifest["samples"]) else "INCOMPLETE",
        "sample_count": len(manifest["samples"]), "failures": sum(row["status"] != "completed" for row in manifest["samples"]),
        "process_lifetime_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "timing_note": "instrumented generation includes actual encoder/projector/prefill/decode and observer synchronization/readbacks; stage timings are synchronized module wall times; CUDA peaks are per-sample Torch allocator peaks, RSS process lifetime"})
    if product_sources:
        require(all(sha_file(Path(item["path"])) == item["sha256"] for item in product_sources),
                "product HF producer/reference profile source changed during execution")
        write_json(out / "product-producer-source-check.json", {"sources": product_sources, "unchanged": True})
    write_json(out / "manifest.json", manifest)
    write_json(out / "actual-imports.json", imported_sources())
    write_json(out / "mapped-libraries.json", mapped_libraries())
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "dataset", "profile", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("model-sha256", "dataset-sha256", "profile-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    try:
        selection, profile = preflight(args)
        result = run(args, selection, profile)
        return 0 if result["failures"] == 0 else 1
    except (ValueError, OSError, RuntimeError) as exc:
        print(json.dumps({"status": "FAILED_NOT_COMPLETE", "error": str(exc)}), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
