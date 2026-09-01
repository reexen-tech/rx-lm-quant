"""Shared model topology and loading adapters for quantization exporters."""

from .registry import ModelAdapter, resolve_model_adapter

__all__ = ["ModelAdapter", "resolve_model_adapter"]
