"""Model-specific accessors used by the GPTQ layer runner."""

from .qwen import GPTQAdapter, QwenGPTQAdapter, get_model_adapter

__all__ = ["GPTQAdapter", "QwenGPTQAdapter", "get_model_adapter"]
