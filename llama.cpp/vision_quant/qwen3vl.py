"""Qwen3.5 vision-only loading and image preprocessing."""

from __future__ import annotations

import importlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch

from .calibration import CalibrationRecord

VISION_PREFIXES = ("model.visual.", "visual.")


def _vision_model_class(outer_config: Any):
    model_type = str(getattr(outer_config, "model_type", "") or "")
    architectures = [
        str(name)
        for name in (getattr(outer_config, "architectures", None) or [])
    ]
    is_moe = model_type == "qwen3_5_moe" or any("Moe" in name for name in architectures)
    if is_moe:
        module_name = "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe"
        class_name = "Qwen3_5MoeVisionModel"
    else:
        module_name = "transformers.models.qwen3_5.modeling_qwen3_5"
        class_name = "Qwen3_5VisionModel"
    module = importlib.import_module(module_name)
    try:
        return getattr(module, class_name)
    except AttributeError as error:
        raise RuntimeError(
            f"installed transformers does not expose {class_name}"
        ) from error


def _checkpoint_weight_map(model_path: Path) -> dict[str, str]:
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"invalid safetensors index: {index_path}")
        return {
            str(name): str(filename)
            for name, filename in weight_map.items()
            if isinstance(name, str) and isinstance(filename, str)
        }

    files = sorted(model_path.glob("*.safetensors"))
    if len(files) != 1:
        raise ValueError(
            f"expected a safetensors index or one checkpoint file in {model_path}"
        )
    from safetensors import safe_open

    with safe_open(files[0], framework="pt", device="cpu") as handle:
        return {name: files[0].name for name in handle.keys()}


def _local_vision_name(source_name: str) -> str | None:
    for prefix in VISION_PREFIXES:
        if source_name.startswith(prefix):
            return source_name[len(prefix) :]
    return None


def load_vision_state_dict(model_path: str | Path) -> dict[str, torch.Tensor]:
    """Read only visual tensors from a sharded multimodal checkpoint."""

    root = Path(model_path).expanduser().resolve()
    weight_map = _checkpoint_weight_map(root)
    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for source_name, filename in weight_map.items():
        local_name = _local_vision_name(source_name)
        if local_name is not None:
            grouped[filename].append((source_name, local_name))
    if not grouped:
        raise ValueError(f"checkpoint has no model.visual tensors: {root}")

    from safetensors import safe_open

    state: dict[str, torch.Tensor] = {}
    for filename, names in sorted(grouped.items()):
        with safe_open(root / filename, framework="pt", device="cpu") as handle:
            for source_name, local_name in names:
                state[local_name] = handle.get_tensor(source_name)
    return state


def load_qwen35_vision_model(
    model_path: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.nn.Module:
    """Instantiate Qwen3.5's visual tower without loading the text decoder."""

    from transformers import AutoConfig

    root = Path(model_path).expanduser().resolve()
    outer_config = AutoConfig.from_pretrained(
        root, trust_remote_code=False, local_files_only=True
    )
    vision_config = getattr(outer_config, "vision_config", None)
    if vision_config is None:
        raise ValueError(f"model has no vision_config: {root}")
    model = _vision_model_class(outer_config)(vision_config)
    state = load_vision_state_dict(root)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [
        name
        for name in missing
        if not name.endswith(("rotary_pos_emb.inv_freq",))
    ]
    if missing or unexpected:
        raise ValueError(
            f"vision checkpoint mismatch: missing={missing[:8]}, "
            f"unexpected={unexpected[:8]}"
        )
    model.requires_grad_(True)
    model.eval()
    return model.to(device=torch.device(device), dtype=dtype)


class Qwen35ImagePreprocessor:
    """Apply the checkpoint's dynamic-resolution image processor."""

    def __init__(self, model_path: str | Path) -> None:
        from transformers import AutoImageProcessor

        self.processor = AutoImageProcessor.from_pretrained(
            Path(model_path).expanduser().resolve(),
            trust_remote_code=False,
            local_files_only=True,
        )

    def __call__(
        self, record: CalibrationRecord
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        from PIL import Image

        with Image.open(record.image) as opened:
            image = opened.convert("RGB")
            image_size = list(image.size)
            encoded = self.processor(images=[image], return_tensors="pt")
        pixel_values = encoded.get("pixel_values")
        grid_thw = encoded.get("image_grid_thw")
        if grid_thw is None:
            grid_thw = encoded.get("grid_thw")
        if not isinstance(pixel_values, torch.Tensor) or not isinstance(
            grid_thw, torch.Tensor
        ):
            raise ValueError(
                "Qwen processor did not return pixel_values and image_grid_thw"
            )
        grid = grid_thw.reshape(-1, 3).to(torch.long)
        batch = {
            "pixel_values": pixel_values,
            "image_grid_thw": grid,
        }
        metadata = {
            "id": record.sample_id,
            "image": str(record.image),
            "sha256": record.sha256,
            "original_size": image_size,
            "grid_thw": grid.tolist(),
            "vision_tokens": int((grid[:, 0] * grid[:, 1] * grid[:, 2]).sum()),
        }
        return batch, metadata


def prepare_calibration_batches(
    model_path: str | Path,
    records: Sequence[CalibrationRecord],
) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, Any]]]:
    processor = Qwen35ImagePreprocessor(model_path)
    batches = []
    metadata = []
    for record in records:
        batch, sample_metadata = processor(record)
        batches.append(batch)
        metadata.append(sample_metadata)
    return batches, metadata


DEFAULT_DECODER_PROMPT = "Describe this image briefly."


class FrozenQwen35Decoder:
    """Frozen multimodal decoder that consumes already-computed vision features."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        device_map: str | dict[str, str] | None = None,
        max_memory: dict[int, str] | None = None,
    ) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        root = Path(model_path).expanduser().resolve()
        self.processor = AutoProcessor.from_pretrained(
            root, trust_remote_code=False, local_files_only=True
        )
        load_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "trust_remote_code": False,
            "local_files_only": True,
        }
        if device_map is None:
            load_kwargs["device_map"] = torch.device(device)
        else:
            load_kwargs["device_map"] = device_map
            if max_memory is not None:
                load_kwargs["max_memory"] = max_memory
        self.model = AutoModelForImageTextToText.from_pretrained(root, **load_kwargs)
        self.model.requires_grad_(False)
        self.model.eval()
        if hasattr(self.model, "model") and hasattr(self.model.model, "visual"):
            del self.model.model.visual

    def encode_prompt(
        self, record: CalibrationRecord, prompt: str
    ) -> dict[str, torch.Tensor]:
        from PIL import Image

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": record.prompt or prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        with Image.open(record.image) as opened:
            encoded = self.processor(
                text=[text],
                images=[opened.convert("RGB")],
                return_tensors="pt",
            )
        keep = (
            "input_ids",
            "attention_mask",
            "mm_token_type_ids",
            "image_grid_thw",
        )
        return {
            name: value
            for name, value in encoded.items()
            if name in keep and isinstance(value, torch.Tensor)
        }

    def __call__(
        self, features: torch.Tensor, batch: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        core = self.model.model
        embed_device = core.get_input_embeddings().weight.device
        input_ids = batch["input_ids"].to(embed_device)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(embed_device)
        image_grid_thw = batch.get("image_grid_thw")
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.to(embed_device)
        mm_token_type_ids = batch.get("mm_token_type_ids")
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids.to(embed_device)
        inputs_embeds = core.get_input_embeddings()(input_ids)
        image_embeds = features.reshape(-1, features.shape[-1]).to(
            dtype=inputs_embeds.dtype, device=inputs_embeds.device
        )
        image_mask, _ = core.get_placeholder_mask(
            input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
        position_ids = core.compute_3d_position_ids(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            mm_token_type_ids=mm_token_type_ids,
        )
        outputs = core.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
        hidden = outputs[0] if isinstance(outputs, tuple) else outputs.last_hidden_state
        return self.model.lm_head(hidden)


def attach_decoder_inputs(
    decoder: FrozenQwen35Decoder,
    records: Sequence[CalibrationRecord],
    batches: Sequence[dict[str, torch.Tensor]],
    metadata: Sequence[dict[str, Any]],
    prompt: str,
) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, Any]]]:
    attached = []
    updated_metadata = []
    for record, batch, sample in zip(records, batches, metadata, strict=True):
        encoded = decoder.encode_prompt(record, prompt)
        merged = {**batch, **encoded}
        attached.append(merged)
        updated_metadata.append(
            {**sample, "prompt": record.prompt or prompt}
        )
    return attached, updated_metadata
