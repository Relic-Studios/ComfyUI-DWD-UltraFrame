# Derived from LakonLab's ComfyUI-piFlow (https://github.com/Lakonik/ComfyUI-piFlow)
# Copyright (c) 2026 Hansheng Chen — Licensed under GNU AGPL-3.0-or-later.
"""Self-contained MiniMax H3 DWD adapter patching & LoRA key-mapping runtime (zero ComfyUI-piFlow dependency)."""
from __future__ import annotations

import logging
import torch
import comfy.lora
import comfy.ops
import comfy.sd
import comfy.utils
from comfy.utils import swap_scale_shift

from .minimax_h3_dwd import patch_minimax_h3_dwd

_LORA_REQUIRED_PAIRS = (
    (".lora_A.default.weight", ".lora_B.default.weight"),
    (".lora_down.weight", ".lora_up.weight"),
    (".lora_A.weight", ".lora_B.weight"),
    (".lora_A", ".lora_B"),
)
_LORA_PRIMARY_SUFFIXES = tuple(suffix for pair in _LORA_REQUIRED_PAIRS for suffix in pair)
_LORA_COMPANION_SUFFIXES = _LORA_PRIMARY_SUFFIXES + (
    ".alpha",
    ".dora_scale",
    ".lora_A.bias",
    ".lora_B.bias",
    ".lora_mid.weight",
    ".reshape_weight",
)
_QUANTIZATION_POSTFIXES = (
    "scale_input",
    "scale_weight",
    "input_scale",
    "weight_scale",
    "weight_scale_2",
    "comfy_quant",
)


def _key_without_suffix(key: str, suffixes: tuple[str, ...]) -> str | None:
    for suffix in suffixes:
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return None


def _quantization_layer_from_key(key: str) -> tuple[str | None, str | None]:
    for postfix in _QUANTIZATION_POSTFIXES:
        suffix = "." + postfix
        if key.endswith(suffix):
            return key[: -len(suffix)], postfix
    return None, None


def _mapped_weight_key(key_mapping: dict, weight_key: str) -> str:
    mapped = key_mapping.get(weight_key)
    if mapped is None:
        return weight_key
    if isinstance(mapped, str):
        return mapped
    return mapped[0]


def split_adapter_state_dict(adapter_sd: dict, base_image_model: str) -> tuple[dict, dict]:
    """Separate complete LoRA groups from full/quantized tensors merged into the base model."""
    lora_roots = set()
    for key in adapter_sd:
        root = _key_without_suffix(key, _LORA_PRIMARY_SUFFIXES)
        if root is not None:
            lora_roots.add(root)

    for root in lora_roots:
        matching_pairs = [
            pair for pair in _LORA_REQUIRED_PAIRS
            if root + pair[0] in adapter_sd or root + pair[1] in adapter_sd
        ]
        if not any(
            root + left in adapter_sd and root + right in adapter_sd
            for left, right in matching_pairs
        ):
            raise ValueError(f"Incomplete LoRA pair for adapter layer: {root}")

    lora_sd = {}
    full_sd = {}
    for key, value in adapter_sd.items():
        root = _key_without_suffix(key, _LORA_COMPANION_SUFFIXES)
        if root not in lora_roots:
            full_sd[key] = value
        else:
            lora_sd[key] = value
    return full_sd, lora_sd


def convert_diffusers_to_comfyui(state_dict: dict, diffusers_weight, comfy_weight_map, cloned_weight_keys=None):
    """Map a diffusers-format adapter tensor into ComfyUI's state_dict in place."""
    if cloned_weight_keys is None:
        cloned_weight_keys = set()

    if isinstance(comfy_weight_map, str):
        comfy_weight_key = comfy_weight_map
        state_dict[comfy_weight_key] = diffusers_weight
    else:
        comfy_weight_key = comfy_weight_map[0]
        weight_convert_fun = comfy_weight_map[2] if len(comfy_weight_map) > 2 else (lambda a: a)
        offset = comfy_weight_map[1]
        converted_weight = weight_convert_fun(diffusers_weight)
        if offset is not None:
            updated_weight = state_dict.get(comfy_weight_key, None)
            if updated_weight is None:
                updated_shape = list(diffusers_weight.shape)
                updated_shape[offset[0]] = offset[1] + offset[2]
                updated_weight = torch.empty(
                    updated_shape, device=diffusers_weight.device, dtype=diffusers_weight.dtype
                )
            elif comfy_weight_key not in cloned_weight_keys:
                updated_weight = updated_weight.clone()
                cloned_weight_keys.add(comfy_weight_key)
            if updated_weight.shape[offset[0]] < offset[1] + offset[2]:
                expanded_shape = list(diffusers_weight.shape)
                expanded_shape[offset[0]] = offset[1] + offset[2]
                expanded_weight = torch.empty(
                    expanded_shape, device=diffusers_weight.device, dtype=diffusers_weight.dtype
                )
                expanded_weight.narrow(offset[0], 0, updated_weight.shape[offset[0]])[:] = updated_weight
                updated_weight = expanded_weight
                cloned_weight_keys.add(comfy_weight_key)
            updated_weight.narrow(offset[0], offset[1], offset[2])[:] = converted_weight
        else:
            updated_weight = converted_weight
        state_dict[comfy_weight_key] = updated_weight
    return comfy_weight_key


def minimax_h3_to_diffusers(dit_config: dict, output_prefix: str = "") -> dict:
    inner_dim = dit_config["num_attention_heads"] * dit_config["attention_head_dim"]
    key_map = {}

    def add_block_keys(prefix_from: str, prefix_to: str, block_map: dict):
        qkv = f"{prefix_to}.attn.qkv_proj.weight"
        key_map[f"{prefix_from}.attn.to_q.weight"] = (qkv, (0, 0, inner_dim))
        key_map[f"{prefix_from}.attn.to_k.weight"] = (qkv, (0, inner_dim, inner_dim))
        key_map[f"{prefix_from}.attn.to_v.weight"] = (qkv, (0, inner_dim * 2, inner_dim))
        key_map[f"{prefix_from}.ff.net.0.proj.weight"] = (f"{prefix_to}.mlp.fc1.weight", None, swap_scale_shift)
        for k_from, k_to in block_map.items():
            key_map[f"{prefix_from}.{k_from}"] = f"{prefix_to}.{k_to}"

    refiner_block_map = {
        "norm1.weight": "norm1.weight",
        "norm2.weight": "norm2.weight",
        "attn.norm_q.weight": "attn.q_norm.weight",
        "attn.norm_k.weight": "attn.k_norm.weight",
        "attn.to_out.0.weight": "attn.out_proj.weight",
        "ff.net.2.weight": "mlp.fc2.weight",
    }
    block_map = {
        **refiner_block_map,
        "adaln_proj.linear.weight": "adaln_proj.linear.weight",
        "adaln_proj.linear.bias": "adaln_proj.linear.bias",
        "adaln_proj.folded_bias": "adaln_proj.linear.bias",
    }

    for index in range(dit_config.get("token_refiner_num_layers", 0)):
        add_block_keys(
            f"token_refiner.refiner_blocks.{index}", f"{output_prefix}token_refiner.blocks.{index}", refiner_block_map
        )
    for index in range(dit_config.get("num_layers", 0)):
        add_block_keys(f"transformer_blocks.{index}", f"{output_prefix}blocks.{index}", block_map)

    map_basic = (
        ("video_patch_proj.weight", "proj_in.weight"),
        ("video_patch_proj.bias", "proj_in.bias"),
        ("audio_patch_proj.weight", "audio_proj_in.weight"),
        ("audio_patch_proj.bias", "audio_proj_in.bias"),
        ("condition_proj.weight", "context_embedder.weight"),
        ("condition_proj.bias", "context_embedder.bias"),
        ("adaln_t_table", "time_embedder.table"),
        ("token_refiner.final_norm.weight", "token_refiner.final_norm.weight"),
        ("final_layer.norm.weight", "norm_out.norm.weight"),
        ("final_layer.adaln_proj.linear.weight", "norm_out.linear.weight"),
        ("final_layer.adaln_proj.linear.bias", "norm_out.linear.bias"),
        ("final_layer.adaln_proj.linear.bias", "norm_out.folded_bias"),
        ("final_layer.video_out.weight", "proj_out.weight"),
        ("final_layer.video_out.bias", "proj_out.bias"),
        ("final_layer.audio_out.weight", "audio_proj_out.weight"),
        ("final_layer.audio_out.bias", "audio_proj_out.bias"),
    )
    for comfy_k, diffusers_k in map_basic:
        key_map[diffusers_k] = f"{output_prefix}{comfy_k}"
    return key_map


ADAPTER_KEY_RULES = {
    "minimax_h3": minimax_h3_to_diffusers,
    "minimax_h3_image": minimax_h3_to_diffusers,
}

DWD_HEAD_PATCHES = {
    "minimax_h3": patch_minimax_h3_dwd,
}


def install_minimax_h3_lora_keys_hook() -> None:
    """Idempotently register MiniMax H3 Diffusers LoRA key mappings in comfy.lora (works with or without ComfyUI-piFlow)."""
    fn = comfy.lora.model_lora_keys_unet
    if getattr(fn, "_dwd_ultraframe_h3_hooked", False):
        return
    prev_fn = fn

    def _wrapped_model_lora_keys_unet(model, key_map={}):
        key_map = prev_fn(model, key_map)
        key_rule = ADAPTER_KEY_RULES.get(model.model_config.unet_config.get("image_model"))
        if key_rule is not None:
            diffusers_keys = key_rule(model.model_config.unet_config, output_prefix="diffusion_model.")
            for k, to in diffusers_keys.items():
                if k.endswith(".weight"):
                    key_lora = k[: -len(".weight")]
                    key_map.setdefault(f"diffusion_model.{key_lora}", to)
                    key_map.setdefault(f"transformer.{key_lora}", to)
                    key_map.setdefault(f"lycoris_{key_lora.replace('.', '_')}", to)
                    key_map.setdefault(key_lora, to)
        return key_map

    _wrapped_model_lora_keys_unet._dwd_ultraframe_h3_hooked = True
    comfy.lora.model_lora_keys_unet = _wrapped_model_lora_keys_unet


def load_adapter_module(module, sd: dict) -> None:
    """Load adapter tensors into a freshly built module in their native format (FP16 or INT8 ConvRot)."""
    for name, m in module.named_modules():
        prefix = name + "." if name else ""
        if hasattr(m, "factory_kwargs") and prefix + "weight" in sd and prefix + "comfy_quant" not in sd:
            dtype = sd[prefix + "weight"].dtype
            m.factory_kwargs = dict(m.factory_kwargs, dtype=dtype)
            if m.bias is not None:
                m.bias = torch.nn.Parameter(torch.empty_like(m.bias, dtype=dtype), requires_grad=False)
    missing, unexpected = module.load_state_dict(sd, strict=False, assign=True)
    if len(missing) > 0 or len(unexpected) > 0:
        raise ValueError(f"Adapter tensors do not match the module: missing {missing}, unexpected {unexpected}")


def patch_model_with_adapter(model, adapter_sd: dict, key_mapping: dict, adapter_strength: float = 1.0):
    """Clone a ComfyUI MiniMax H3 model and patch DWD UltraFrame's LoRA + INT8 ConvRot full weights cleanly."""
    install_minimax_h3_lora_keys_hook()
    full_sd, lora_sd = split_adapter_state_dict(adapter_sd, model.model.model_config.unet_config["image_model"])
    diffusion_model = model.model.diffusion_model

    sd = {}
    for key, value in full_sd.items():
        if key in key_mapping:
            convert_diffusers_to_comfyui(sd, value, key_mapping[key])
        else:
            layer, postfix = _quantization_layer_from_key(key)
            if postfix is not None:
                key = _mapped_weight_key(key_mapping, layer + ".weight")[: -len("weight")] + postfix
            sd[key] = value

    model_sd = diffusion_model.state_dict()

    def in_model(key: str) -> bool:
        layer, postfix = _quantization_layer_from_key(key)
        return (key if postfix is None else layer + ".weight") in model_sd

    ignored = [k for k in sd if not in_model(k)]
    if len(ignored) > 0:
        logging.warning("Adapter tensors not in the model, ignored: %s", ignored)
    sd = {k: v for k, v in sd.items() if in_model(k)}

    for layer in {k[: -len(".comfy_quant")] for k in sd if k.endswith(".comfy_quant")}:
        old = comfy.utils.get_attr(diffusion_model, layer)
        linear = comfy.ops.mixed_precision_ops().Linear(old.in_features, old.out_features, bias=False, device="cpu")
        load_adapter_module(
            linear,
            {
                k[len(layer) + 1 :]: sd.pop(k)
                for k in list(sd)
                if k.rpartition(".")[0] == layer and k.rpartition(".")[2] != "bias"
            },
        )
        sd[layer + ".weight"] = linear.weight.dequantize()

    for key, value in sd.items():
        if value.shape != model_sd[key].shape:
            raise ValueError(
                f"Adapter tensor {key} has shape {tuple(value.shape)}, expected {tuple(model_sd[key].shape)}."
            )

    model = model.clone()
    for key in sd:
        model.patches.pop("diffusion_model." + key, None)
    model.add_patches({"diffusion_model." + key: ("set", (value,)) for key, value in sd.items()}, 1.0)

    if len(lora_sd) > 0:
        model, _ = comfy.sd.load_lora_for_models(model, None, lora_sd, adapter_strength, 0)
    return model
