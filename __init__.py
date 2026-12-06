"""ComfyUI-DWD-UltraFrame — Standalone Production ComfyUI Node Pack for DWD UltraFrame (MiniMax H3 / Ref2VA)."""
from .dwd_runtime import install_minimax_h3_lora_keys_hook
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

install_minimax_h3_lora_keys_hook()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
