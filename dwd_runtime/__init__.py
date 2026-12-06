"""Standalone MiniMax H3 DWD adapter & pixel-head runtime for ComfyUI-DWD-UltraFrame.

Derived from LakonLab's ComfyUI-piFlow (https://github.com/Lakonik/ComfyUI-piFlow),
Copyright (c) 2026 Hansheng Chen, licensed under GNU AGPL-3.0-or-later.
"""
from .adapter_patch import (
    ADAPTER_KEY_RULES,
    DWD_HEAD_PATCHES,
    install_minimax_h3_lora_keys_hook,
    load_adapter_module,
    patch_model_with_adapter,
)
from .dwd_head import get_dwd_pixels

__all__ = [
    "ADAPTER_KEY_RULES",
    "DWD_HEAD_PATCHES",
    "get_dwd_pixels",
    "install_minimax_h3_lora_keys_hook",
    "load_adapter_module",
    "patch_model_with_adapter",
]
