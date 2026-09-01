from types import SimpleNamespace

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

from llm_quant.adapters import resolve_model_adapter


class _TextTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.embed_tokens = nn.Identity()
        self.rotary_emb = nn.Identity()


class _OuterTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = _TextTower()


class Qwen3_5ForConditionalGeneration(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3_5", text_config=SimpleNamespace())
        self.model = _OuterTower()


class Qwen3_5MoeForCausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3_5_text")
        self.model = _TextTower()


def test_qwen35_conditional_adapter_resolves_shared_text_topology():
    adapter = resolve_model_adapter(Qwen3_5ForConditionalGeneration())

    assert adapter.model_type == "qwen3_5"
    assert adapter.model_family == "qwen3_5"
    assert adapter.is_multimodal is True
    assert adapter.is_moe is False
    assert adapter.dtype == torch.bfloat16
    assert adapter.auto_model_cls is AutoModelForImageTextToText
    assert adapter.tensor_prefix() == "model.language_model.layers"


def test_qwen35_text_adapter_uses_text_only_path():
    model = Qwen3_5MoeForCausalLM()
    adapter = resolve_model_adapter(model)

    assert adapter.model_type == "qwen3_5_moe"
    assert adapter.is_multimodal is False
    assert adapter.is_moe is True
    assert adapter.auto_model_cls is AutoModelForCausalLM
    assert adapter.layers(model) is model.model.layers
    assert adapter.tensor_prefix() == "model.layers"


def test_qwen35_text_config_resolves_without_a_loaded_model():
    config = SimpleNamespace(model_type="qwen3_5_text")

    adapter = resolve_model_adapter("Qwen3.5-9B", config=config)

    assert adapter.model_family == "qwen3_5"
    assert adapter.is_multimodal is False
    assert adapter.dtype == torch.bfloat16
    assert adapter.auto_model_cls is AutoModelForCausalLM
