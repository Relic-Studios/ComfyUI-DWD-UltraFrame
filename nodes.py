"""ComfyUI-DWD-UltraFrame — Standalone Production ComfyUI Node Pack for DWD UltraFrame (MiniMax H3 Ref2VA).

100% standalone on stock ComfyUI v0.46+ (zero external custom-node dependencies; ComfyUI-piFlow not required).

Core user-friendly production nodes:
  1. DWDUltraFrameLoader       — One-click loader for `DWD_Ultraframe.safetensors` (+ native Sigma Shift + optional Sol-Attn).
  2. DWDUltraFrameConfig       — One-click `2+1` / `3+1` / `1+1` schedule + Low-Res / High-Res / Frame-count planner (including RTX 3090 24 GB presets).
  3. DWDUltraFrameDecode       — Zero-VAE direct pixel decoder (`SolH3DWDHead`, zero 5B Video VAE decode).
  4. DWDUltraFramePromptHelper — Optional official 6-section MiniMax H3 Context-IR prompt builder.

Full backward-compatibility nodes (also exported):
  - DWDUnifiedAdapterLoader, DWDDecodePerfected, DWDSplitSigmaSchedule, DWDDeSeam3DLoader, DWDDeSeam3DRefine.

License: GNU AGPL-3.0-or-later
"""
from __future__ import annotations

import os
import pathlib
import sys
import urllib.request
import torch
import folder_paths
import comfy.model_management as mm
import comfy.utils

from .dwd_runtime import (
    ADAPTER_KEY_RULES,
    DWD_HEAD_PATCHES,
    get_dwd_pixels as _builtin_get_dwd_pixels,
    install_minimax_h3_lora_keys_hook,
    load_adapter_module,
    patch_model_with_adapter,
)
from .extend_nodes import EXTEND_NODE_CLASS_MAPPINGS, EXTEND_NODE_DISPLAY_NAME_MAPPINGS
from .model import DWDDeSeam3DV2, extract_deseam_state_dict, refine_images_tensor

install_minimax_h3_lora_keys_hook()

HF_REPO_ID = "Relic-Studios/DWD-UltraFrame"
HF_ADAPTER_FILENAME = "DWD_Ultraframe.safetensors"
HF_ADAPTER_URL = f"https://huggingface.co/{HF_REPO_ID}/resolve/main/{HF_ADAPTER_FILENAME}"
HF_ADAPTER_SHA256 = "037677e5c852617980ff188f781745bac0bd95de836ab8dd8884032451167bda"

# Register optional dedicated models/dwd_deseam3d folder alongside models/loras
_DESEAM_DIR = os.path.join(folder_paths.models_dir, "dwd_deseam3d")
os.makedirs(_DESEAM_DIR, exist_ok=True)
folder_paths.add_model_folder_path("dwd_deseam3d", _DESEAM_DIR)


def _auto_register_external_latent_upscale_paths() -> None:
    """Auto-discover external `latent_upscale_models` (and nested `latent_upscaler`) folders
    alongside model roots configured via `extra_model_paths.yaml`, preventing empty
    `LatentUpscaleModelLoader` dropdowns when users forget to map `latent_upscale_models:`.
    """
    try:
        existing = {
            os.path.normcase(os.path.realpath(p))
            for p in folder_paths.get_folder_paths("latent_upscale_models")
            if p
        }
    except Exception:
        existing = set()

    candidate_roots: set[str] = set()
    for folder_type in ("loras", "diffusion_models", "unet", "vae", "text_encoders", "checkpoints"):
        try:
            for p in folder_paths.get_folder_paths(folder_type):
                if p:
                    parent = os.path.dirname(os.path.normpath(p))
                    if parent:
                        candidate_roots.add(parent)
        except Exception:
            continue

    # Also catch nested `latent_upscale_models/latent_upscaler/` created by `hf download --local-dir`
    candidate_dirs: list[str] = []
    for root in sorted(candidate_roots):
        candidate_dirs.append(os.path.join(root, "latent_upscale_models"))
        candidate_dirs.append(os.path.join(root, "latent_upscaler"))
        candidate_dirs.append(os.path.join(root, "latent_upscale_models", "latent_upscaler"))
    for p in list(existing):
        candidate_dirs.append(os.path.join(p, "latent_upscaler"))

    for cand in candidate_dirs:
        if os.path.isdir(cand):
            norm = os.path.normcase(os.path.realpath(cand))
            if norm not in existing:
                folder_paths.add_model_folder_path("latent_upscale_models", cand)
                existing.add(norm)
                print(f"[DWD UltraFrame] Auto-registered latent_upscale_models path: {cand}")


_auto_register_external_latent_upscale_paths()

# ---------------------------------------------------------------------------
# Resolution & Schedule Presets (RTX 3090 24GB, RTX 4090, RTX 5090, PRO 6000)
# ---------------------------------------------------------------------------

RESOLUTION_PRESETS: dict[str, tuple[int, int, int, int] | None] = {
    "Portrait 2K (1440x2560 <- 768x1344)": (768, 1344, 1440, 2560),
    "Landscape 1080p (1920x1088 <- 1344x768)": (1344, 768, 1920, 1088),
    "Landscape 2K (2560x1440 <- 1344x768)": (1344, 768, 2560, 1440),
    "Portrait 1080p (1088x1920 <- 768x1344)": (768, 1344, 1088, 1920),
    "Square 2K (1440x1440 <- 768x768)": (768, 768, 1440, 1440),
    "RTX 3090 / 24GB Portrait 1080p (1088x1920 <- 576x1024)": (576, 1024, 1088, 1920),
    "RTX 3090 / 24GB Landscape 1080p (1920x1088 <- 1024x576)": (1024, 576, 1920, 1088),
    "RTX 3090 / 24GB Fast 720p (1280x704 <- 640x352)": (640, 352, 1280, 704),
    "Custom (use Low-Res & High-Res below)": None,
}

MODE_PRESETS: dict[str, dict[str, float | int]] = {
    "2+1 Fast (3 steps — Recommended)": {
        "steps": 3,
        "split_step": 2,
        "min_raw_t": 0.0,
        "max_raw_t": 0.96,
        "final_step_size_scale": 0.45,
    },
    "3+1 Cinema (4 steps — Max Quality)": {
        "steps": 4,
        "split_step": 3,
        "min_raw_t": 0.0,
        "max_raw_t": 0.96,
        "final_step_size_scale": 0.70,
    },
    "1+1 Draft (2 steps — Ultra-Fast)": {
        "steps": 2,
        "split_step": 1,
        "min_raw_t": 0.0,
        "max_raw_t": 0.93,
        "final_step_size_scale": 0.85,
    },
}

ATTENTION_PRESETS: dict[str, dict[str, object] | None] = {
    "Fast Sparse (dense 0,1 | tau 1.0 — Fastest)": {
        "enable_sparse": True,
        "dense_blocks": "0, 1",
        "sparse_tau": 1.0,
        "sparse_start_percent": 0.0,
    },
    "Realism Dense10 (dense 0..3,44..49 | tau 0.70 | start 0.25 — Slower on Long Clips)": {
        "enable_sparse": True,
        "dense_blocks": "0, 1, 2, 3, 44, 45, 46, 47, 48, 49",
        "sparse_tau": 0.70,
        "sparse_start_percent": 0.25,
    },
    "Full Dense (All 50 Blocks — Max Realism, Slowest)": {
        "enable_sparse": False,
        "dense_blocks": "0, 1",
        "sparse_tau": 1.0,
        "sparse_start_percent": 0.0,
    },
    "Custom (use dense_blocks / tau / start below)": None,
}


# ---------------------------------------------------------------------------
# Internal helpers (zero patches to ComfyUI-piFlow or ComfyUI core)
# ---------------------------------------------------------------------------

def _round_mod32(v: int, lo: int = 256, hi: int = 4096) -> int:
    v = max(lo, min(hi, int(v)))
    return max(lo, ((v + 16) // 32) * 32)


def _snap_h3_frames(frames: int) -> int:
    """Snap frame count to MiniMax H3's exact valid 17k + 5 temporal block grid (22..362)."""
    f = max(22, min(362, int(frames)))
    k = round((f - 5) / 17.0)
    k = max(1, min(21, k))
    return 17 * k + 5


def _resolve_dwd_pixels(samples: dict):
    """Fetch decoded RGB pixels from our built-in standalone DWD runtime,
    falling back to an externally installed ComfyUI-piFlow runtime if a mixed workflow was used.
    """
    try:
        return _builtin_get_dwd_pixels(samples)
    except ValueError:
        for name, mod in list(sys.modules.items()):
            if (
                name.endswith("modules.architectures.dwd_head")
                and hasattr(mod, "get_dwd_pixels")
                and mod.get_dwd_pixels is not _builtin_get_dwd_pixels
            ):
                try:
                    return mod.get_dwd_pixels(samples)
                except ValueError:
                    continue
        raise


def _apply_h3_sigma_shift(model, shift_video: float, shift_audio: float):
    """Apply ComfyUI's native MiniMaxH3SigmaShift cleanly."""
    try:
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift
        res = MiniMaxH3SigmaShift.execute(model=model, shift_video=float(shift_video), shift_audio=float(shift_audio))
        return res[0]
    except Exception:
        import comfy.model_sampling
        m = model.clone()
        m.model_options.setdefault("transformer_options", {})
        m.model_options["transformer_options"]["minimax_h3_sigma_shift_video"] = float(shift_video)
        m.model_options["transformer_options"]["minimax_h3_sigma_shift_audio"] = float(shift_audio)
        return m


def _apply_sol_sparse_attention(
    model,
    tau: float = 1.0,
    dense_blocks: str = "0, 1",
    start_percent: float = 0.0,
    end_percent: float = 1.0,
    min_tokens: int = 12288,
    extra_tokens: int = 256,
    sink_conditioning: str = "exact_kv_and_rows",
):
    """Apply ComfyUI's native BlockSparseAttention (sol-attn) cleanly."""
    try:
        from comfy_extras.nodes_sparse_attention import apply_block_sparse_attention, parse_block_list
        return apply_block_sparse_attention(
            model,
            tau=float(tau),
            topk_ratio=0.0,
            vsa=False,
            start_percent=float(start_percent),
            end_percent=float(end_percent),
            min_tokens=int(min_tokens),
            dense_blocks=parse_block_list(dense_blocks),
            sink_conditioning=str(sink_conditioning),
            extra_tokens=int(extra_tokens),
            verbose=False,
        )
    except Exception as exc:
        print(f"[DWD UltraFrame] Notice: BlockSparseAttention unavailable ({exc}); running dense attention.", flush=True)
        return model


def _compute_piflow_sigmas(
    model,
    steps: int,
    min_raw_t: float,
    max_raw_t: float,
    final_step_size_scale: float,
    fallback_shift_video: float = 12.0,
) -> torch.Tensor:
    """Exact bit-for-bit match to ComfyUI-piFlow's get_piflow_schedule."""
    raw_t = torch.linspace(
        float(max_raw_t),
        (float(max_raw_t) - float(min_raw_t))
        * float(final_step_size_scale)
        / (int(steps) - 1 + float(final_step_size_scale))
        + float(min_raw_t),
        int(steps),
    )
    if model is not None:
        try:
            model_sampling = model.get_model_object("model_sampling")
            sigmas = torch.tensor(
                [model_sampling.percent_to_sigma(1.0 - t) for t in raw_t.tolist()],
                dtype=torch.float32,
            )
            return torch.cat([sigmas, sigmas.new_zeros(1)])
        except Exception:
            pass
    # Analytical fallback matching MiniMax H3 ModelSamplingFlux / shift_video
    sh = float(fallback_shift_video)
    sigmas = (sh * raw_t) / (1.0 + (sh - 1.0) * raw_t)
    return torch.cat([sigmas.to(torch.float32), torch.zeros(1, dtype=torch.float32)])


def _list_lora_adapters() -> tuple[list[str], str]:
    loras = list(folder_paths.get_filename_list("loras") or [])
    if HF_ADAPTER_FILENAME not in loras:
        loras.insert(0, HF_ADAPTER_FILENAME)
    for preferred in (
        "DWD_Ultraframe.safetensors",
        "dwd_ultraframe.safetensors",
        "custom_surgery/DWD_Ultraframe.safetensors",
        "custom_surgery/dwd_ultraframe.safetensors",
    ):
        if preferred in loras:
            return loras, preferred
    return loras, loras[0]


def _ensure_ultraframe_adapter_path(adapter_name: str, auto_download: bool = True) -> str:
    """Resolve adapter path in ComfyUI/models/loras/, auto-downloading DWD_Ultraframe.safetensors from Hugging Face if missing."""
    existing = folder_paths.get_full_path("loras", adapter_name)
    if existing and os.path.isfile(existing):
        return existing
    if not auto_download or pathlib.Path(adapter_name).name != HF_ADAPTER_FILENAME:
        return folder_paths.get_full_path_or_raise("loras", adapter_name)

    loras_dirs = folder_paths.get_folder_paths("loras")
    target_dir = pathlib.Path(loras_dirs[0] if loras_dirs else os.path.join(folder_paths.models_dir, "loras"))
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / HF_ADAPTER_FILENAME
    if target_path.is_file():
        return str(target_path)

    print(f"[DWD UltraFrame] {HF_ADAPTER_FILENAME} not found locally — downloading from {HF_ADAPTER_URL} ...", flush=True)
    tmp_path = target_path.with_suffix(".safetensors.part")
    try:
        try:
            from huggingface_hub import hf_hub_download
            downloaded = hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=HF_ADAPTER_FILENAME,
                local_dir=str(target_dir),
            )
            return str(downloaded)
        except Exception:
            req = urllib.request.Request(HF_ADAPTER_URL, headers={"User-Agent": "ComfyUI-DWD-UltraFrame/1.1.0"})
            with urllib.request.urlopen(req) as resp, tmp_path.open("wb") as out_f:
                total = int(resp.headers.get("Content-Length") or 0)
                pbar = comfy.utils.ProgressBar(max(1, total // (1024 * 1024))) if total > 0 else None
                done = 0
                last_mb = 0
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    done += len(chunk)
                    if pbar is not None:
                        mb = done // (1024 * 1024)
                        if mb > last_mb:
                            pbar.update(mb - last_mb)
                            last_mb = mb
            os.replace(tmp_path, target_path)
            print(f"[DWD UltraFrame] Downloaded cleanly -> {target_path}", flush=True)
            return str(target_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _list_deseam_weights() -> list[str]:
    files = []
    for f in folder_paths.get_filename_list("dwd_deseam3d"):
        files.append(f"dwd_deseam3d/{f}")
    for f in folder_paths.get_filename_list("loras"):
        low = f.lower()
        if "deseam" in low or "dwd" in low:
            files.append(f"loras/{f}")
    return files or ["dwd_deseam3d/dwd_deseam3d_v2.safetensors"]


def _resolve_weight_path(name: str) -> str:
    if name.startswith("dwd_deseam3d/"):
        return folder_paths.get_full_path_or_raise("dwd_deseam3d", name[len("dwd_deseam3d/"):])
    if name.startswith("loras/"):
        return folder_paths.get_full_path_or_raise("loras", name[len("loras/"):])
    p = folder_paths.get_full_path("dwd_deseam3d", name)
    if p:
        return p
    return folder_paths.get_full_path_or_raise("loras", name)


def _pick_dtype(precision: str) -> torch.dtype:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return torch.float32


# ===========================================================================
# PRODUCTION DWD ULTRAFRAME NODES (User-Friendly First-Start Pack)
# ===========================================================================

class DWDUltraFrameLoader:
    """One-click standalone loader for `DWD_Ultraframe.safetensors` (no ComfyUI-piFlow required).

    Patches official stock MiniMax H3 Ref2VA (`minimax_h3_ref2va_pruned_int8_convrot.safetensors`
    or `minimax_h3_ref2va_pruned_bf16.safetensors`) with DWD UltraFrame's Ref2VA-distilled DiT LoRAs,
    blocks.46..49, and pure FP16 SolH3DWDHead, and automatically configures MiniMax H3 Sigma Shift
    (12.0 / 6.0) and fast BlockSparseAttention ('0, 1') with automatic dense fallback on RTX 3090 (SM86).
    """

    @classmethod
    def INPUT_TYPES(cls):
        loras, default_lora = _list_lora_adapters()
        return {
            "required": {
                "model": ("MODEL",),
                "adapter_name": (
                    loras,
                    {
                        "default": default_lora,
                        "tooltip": "Place DWD_Ultraframe.safetensors into ComfyUI/models/loras/ (or keep auto_download_if_missing=True to auto-download from https://huggingface.co/Relic-Studios/DWD-UltraFrame).",
                    },
                ),
                "adapter_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "shift_video": (
                    "FLOAT",
                    {
                        "default": 12.0,
                        "min": 1.0,
                        "max": 20.0,
                        "step": 0.5,
                        "tooltip": "MiniMax H3 video sigma shift (12.0 is native production default).",
                    },
                ),
                "shift_audio": (
                    "FLOAT",
                    {
                        "default": 6.0,
                        "min": 1.0,
                        "max": 12.0,
                        "step": 0.5,
                        "tooltip": "MiniMax H3 audio sigma shift (6.0 is native pi-Flow production default).",
                    },
                ),
                "enable_sparse_attention": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enables ComfyUI Sol-Attn BlockSparseAttention for ~2x faster 2K/15s renders. Disable for full dense attention.",
                    },
                ),
            },
            "optional": {
                "dense_blocks": (
                    "STRING",
                    {
                        "default": "0, 1",
                        "tooltip": "Blocks kept dense under Sol-Attn. '0, 1' is fastest (trained default); '0, 1, 48, 49' reduces rare sparse edge artifacts slightly.",
                    },
                ),
                "sparse_tau": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 2.5,
                        "step": 0.05,
                        "tooltip": "Sol-Attn adaptive threshold. 1.0 = fastest trained default; lower (0.65-0.8) = denser & smoother.",
                    },
                ),
                "sparse_start_percent": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "0.0 = sparse on all steps (fastest); 0.25 = Step 1 dense at low-res (+2s, cleaner structure).",
                    },
                ),
                "auto_download_if_missing": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically download DWD_Ultraframe.safetensors from Hugging Face (Relic-Studios/DWD-UltraFrame) into ComfyUI/models/loras/ if not found locally.",
                    },
                ),
                "attention_preset": (
                    list(ATTENTION_PRESETS.keys()),
                    {
                        "default": "Fast Sparse (dense 0,1 | tau 1.0 — Fastest)",
                        "tooltip": "Speed vs realism attention selector. 'Fast Sparse' = trained fastest default (best for 5–15s). 'Realism Dense10' = denser early/late blocks + tau 0.70 + start 0.25 (closer to full dense skin/pores; faster than Full Dense, though slower than Fast Sparse on longer 5–15s clips). 'Full Dense' = all 50 blocks dense (slowest). 'Custom' = use manual dense_blocks/tau/start above.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_ultraframe"
    CATEGORY = "DWD UltraFrame"

    def load_ultraframe(
        self,
        model,
        adapter_name: str,
        adapter_strength: float = 1.0,
        shift_video: float = 12.0,
        shift_audio: float = 6.0,
        enable_sparse_attention: bool = True,
        dense_blocks: str = "0, 1",
        sparse_tau: float = 1.0,
        sparse_start_percent: float = 0.0,
        auto_download_if_missing: bool = True,
        attention_preset: str = "Fast Sparse (dense 0,1 | tau 1.0 — Fastest)",
    ):
        image_model = model.model.model_config.unet_config.get("image_model")
        if image_model not in ADAPTER_KEY_RULES:
            raise ValueError(
                f"DWD UltraFrame requires a MiniMax H3 base model (got {image_model!r}). "
                "Use official stock minimax_h3_ref2va_pruned_int8_convrot.safetensors or minimax_h3_ref2va_pruned_bf16.safetensors."
            )
        key_mapping = ADAPTER_KEY_RULES[image_model](model.model.model_config.unet_config)
        adapter_path = _ensure_ultraframe_adapter_path(adapter_name, auto_download=auto_download_if_missing)
        adapter_sd = comfy.utils.load_torch_file(adapter_path, safe_load=True)

        # Strip optional legacy DeSeam3D keys if present so the strict head loader stays clean
        for k in [k for k in list(adapter_sd) if k.startswith("dwd_deseam3d.")]:
            adapter_sd.pop(k)
        dwd_sd = {k: adapter_sd.pop(k) for k in list(adapter_sd) if k.startswith("dwd_")}

        model = patch_model_with_adapter(model, adapter_sd, key_mapping, float(adapter_strength))
        if len(dwd_sd) > 0:
            if image_model not in DWD_HEAD_PATCHES:
                raise ValueError(f"DWD pixel heads are not supported on {image_model} models")
            model = DWD_HEAD_PATCHES[image_model](model, dwd_sd, load_adapter_module)

        model = _apply_h3_sigma_shift(model, shift_video=shift_video, shift_audio=shift_audio)
        preset_cfg = ATTENTION_PRESETS.get(attention_preset)
        if preset_cfg is not None:
            # Honor explicit enable_sparse_attention=False even if preset is left on Fast Sparse
            use_sparse = bool(enable_sparse_attention) and bool(preset_cfg["enable_sparse"])
            # For Fast Sparse default, also honor manual edits to dense_blocks/tau/start if user tweaked them
            if attention_preset == "Fast Sparse (dense 0,1 | tau 1.0 — Fastest)":
                eff_dense = dense_blocks
                eff_tau = sparse_tau
                eff_start = sparse_start_percent
            else:
                eff_dense = str(preset_cfg["dense_blocks"])
                eff_tau = float(preset_cfg["sparse_tau"])
                eff_start = float(preset_cfg["sparse_start_percent"])
        else:
            use_sparse = bool(enable_sparse_attention)
            eff_dense = dense_blocks
            eff_tau = sparse_tau
            eff_start = sparse_start_percent

        if use_sparse:
            model = _apply_sol_sparse_attention(
                model,
                tau=eff_tau,
                dense_blocks=eff_dense,
                start_percent=eff_start,
                end_percent=1.0,
                min_tokens=12288,
                extra_tokens=256,
                sink_conditioning="exact_kv_and_rows",
            )
        return (model,)


class DWDUltraFrameConfig:
    """All-in-one DWD UltraFrame Resolution & 2+1 / 3+1 Schedule Controller.

    Change your mode (2+1 Fast vs 3+1 Cinema), pick a preset OR set custom Low-Res and High-Res dimensions,
    and set your frame count in ONE place. Outputs exact Stage-1 and Stage-2 pi-Flow sigmas and synced sizes.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (
                    list(MODE_PRESETS.keys()),
                    {
                        "default": "2+1 Fast (3 steps — Recommended)",
                        "tooltip": "2+1 = 2 low-res steps + 1 high-res 2K step (fastest flagship). 3+1 = 3 low-res + 1 high-res step (max detail/motion).",
                    },
                ),
                "resolution_preset": (
                    list(RESOLUTION_PRESETS.keys()),
                    {
                        "default": "Portrait 2K (1440x2560 <- 768x1344)",
                        "tooltip": "Pick a tested 1080p/2K preset, or select 'Custom' to use any mod-32 Low-Res & High-Res below.",
                    },
                ),
                "low_res_width": (
                    "INT",
                    {
                        "default": 768,
                        "min": 256,
                        "max": 2048,
                        "step": 32,
                        "tooltip": "Stage-1 draft width (used when resolution_preset is 'Custom'). Keep ~768-1344 for fast coherent motion.",
                    },
                ),
                "low_res_height": (
                    "INT",
                    {
                        "default": 1344,
                        "min": 256,
                        "max": 2048,
                        "step": 32,
                        "tooltip": "Stage-1 draft height (used when resolution_preset is 'Custom').",
                    },
                ),
                "high_res_width": (
                    "INT",
                    {
                        "default": 1440,
                        "min": 512,
                        "max": 4096,
                        "step": 32,
                        "tooltip": "Stage-2 target output width (used when resolution_preset is 'Custom'). Must be multiple of 32.",
                    },
                ),
                "high_res_height": (
                    "INT",
                    {
                        "default": 2560,
                        "min": 512,
                        "max": 4096,
                        "step": 32,
                        "tooltip": "Stage-2 target output height (used when resolution_preset is 'Custom'). Must be multiple of 32.",
                    },
                ),
                "frames": (
                    "INT",
                    {
                        "default": 124,
                        "min": 22,
                        "max": 362,
                        "step": 1,
                        "tooltip": "24 fps frame count: 73=3.0s, 124=5.2s, 192=8.0s, 243=10.1s, 362=15.1s.",
                    },
                ),
                "snap_valid_frames": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically snaps frames to MiniMax H3's valid 17k+5 block grid (22, 39, 56, 73, 124, 192, 243, 362).",
                    },
                ),
            },
            "optional": {
                "model": (
                    "MODEL",
                    {
                        "tooltip": "Connect your loaded DWD UltraFrame MODEL to match its exact model_sampling shift automatically.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "INT", "SIGMAS", "SIGMAS")
    RETURN_NAMES = (
        "low_width",
        "low_height",
        "high_width",
        "high_height",
        "frames",
        "sigmas_stage1",
        "sigmas_stage2",
    )
    FUNCTION = "configure"
    CATEGORY = "DWD UltraFrame"

    def configure(
        self,
        mode: str,
        resolution_preset: str,
        low_res_width: int,
        low_res_height: int,
        high_res_width: int,
        high_res_height: int,
        frames: int,
        snap_valid_frames: bool = True,
        model=None,
    ):
        preset_dims = RESOLUTION_PRESETS.get(resolution_preset)
        if preset_dims is not None:
            lw, lh, hw, hh = preset_dims
        else:
            lw = _round_mod32(low_res_width, 256, 2048)
            lh = _round_mod32(low_res_height, 256, 2048)
            hw = _round_mod32(high_res_width, 512, 4096)
            hh = _round_mod32(high_res_height, 512, 4096)

        out_frames = _snap_h3_frames(frames) if snap_valid_frames else max(22, int(frames))
        cfg = MODE_PRESETS.get(mode, MODE_PRESETS["2+1 Fast (3 steps — Recommended)"])
        full_sigmas = _compute_piflow_sigmas(
            model=model,
            steps=int(cfg["steps"]),
            min_raw_t=float(cfg["min_raw_t"]),
            max_raw_t=float(cfg["max_raw_t"]),
            final_step_size_scale=float(cfg["final_step_size_scale"]),
            fallback_shift_video=12.0,
        )
        split_step = int(cfg["split_step"])
        # Exact match to ComfyUI's SplitSigmas(sigmas, step=split_step)
        s1_sigmas = full_sigmas[: split_step + 1]
        s2_sigmas = full_sigmas[split_step:]
        return (lw, lh, hw, hh, out_frames, s1_sigmas, s2_sigmas)


class DWDUltraFrameDecode:
    """Zero-VAE direct pixel decoder for DWD UltraFrame (`SolH3DWDHead`, zero 5B Video VAE decode)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "decode"
    CATEGORY = "DWD UltraFrame"

    def decode(self, samples: dict):
        return (_resolve_dwd_pixels(samples),)


class DWDUltraFramePromptHelper:
    """Optional structured MiniMax H3 6-section Context-IR prompt builder."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "detailed_description": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "[Shot 1] Live-action 35mm cinema, fluid 24fps motion, slow dolly push-in on a detective standing under neon rain in a wet alley. He looks up and says: <d>[English] We only get one clean take tonight.</d>",
                    },
                ),
            },
            "optional": {
                "subject_definitions": ("STRING", {"multiline": True, "default": ""}),
                "summary": ("STRING", {"multiline": True, "default": ""}),
                "overall_soundscape": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Steady rain on wet asphalt, distant city hum, crisp grounded diegetic foley.",
                    },
                ),
                "non_diegetic_music": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Subtle atmospheric cinema score.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "build_prompt"
    CATEGORY = "DWD UltraFrame"

    def build_prompt(
        self,
        detailed_description: str,
        subject_definitions: str = "",
        summary: str = "",
        overall_soundscape: str = "",
        non_diegetic_music: str = "",
    ):
        parts = []
        if subject_definitions.strip():
            parts.append(f"subject_definitions:\n{subject_definitions.strip()}")
        if summary.strip():
            parts.append(f"summary:\n{summary.strip()}")
        parts.append(f"detailed_description:\n{detailed_description.strip()}")
        if overall_soundscape.strip():
            parts.append(f"overall_soundscape:\n{overall_soundscape.strip()}")
        if non_diegetic_music.strip():
            parts.append(f"non_diegetic_music:\n{non_diegetic_music.strip()}")
        return ("\n\n".join(parts),)


# ===========================================================================
# BACKWARD-COMPATIBILITY NODES (H3 Studio & ComfyUI-DWD-Perfected workflows)
# ===========================================================================

class DWDUnifiedAdapterLoader:
    """Backward-compatible unified loader returning (MODEL, DWD_DESEAM_MODEL)."""

    @classmethod
    def INPUT_TYPES(cls):
        loras, default_lora = _list_lora_adapters()
        return {
            "required": {
                "model": ("MODEL",),
                "adapter_name": (loras, {"default": default_lora}),
                "adapter_strength": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}),
                "deseam_precision": (["bf16", "fp16", "fp32"], {"default": "bf16"}),
            }
        }

    RETURN_TYPES = ("MODEL", "DWD_DESEAM_MODEL")
    RETURN_NAMES = ("model", "deseam_model")
    FUNCTION = "load_unified"
    CATEGORY = "DWD UltraFrame/Advanced"

    def load_unified(self, model, adapter_name: str, adapter_strength: float = 1.0, deseam_precision: str = "bf16"):
        image_model = model.model.model_config.unet_config.get("image_model")
        if image_model not in ADAPTER_KEY_RULES:
            raise ValueError(f"DWD UltraFrame adapters are not supported on {image_model} models")
        key_mapping = ADAPTER_KEY_RULES[image_model](model.model.model_config.unet_config)
        adapter_path = _ensure_ultraframe_adapter_path(adapter_name, auto_download=True)
        adapter_sd = comfy.utils.load_torch_file(adapter_path, safe_load=True)

        deseam_sd = {k[len("dwd_deseam3d."):]: adapter_sd.pop(k) for k in list(adapter_sd) if k.startswith("dwd_deseam3d.")}
        dwd_sd = {k: adapter_sd.pop(k) for k in list(adapter_sd) if k.startswith("dwd_")}
        model = patch_model_with_adapter(model, adapter_sd, key_mapping, adapter_strength)
        if len(dwd_sd) > 0:
            if image_model not in DWD_HEAD_PATCHES:
                raise ValueError(f"DWD pixel heads are not supported on {image_model} models")
            model = DWD_HEAD_PATCHES[image_model](model, dwd_sd, load_adapter_module)

        if "stem.weight" not in deseam_sd:
            return (model, None)
        base_ch = int(deseam_sd["stem.weight"].shape[0])
        net = DWDDeSeam3DV2(base_ch=base_ch)
        net.load_state_dict(deseam_sd, strict=True)
        net.eval()
        return (model, {"net": net, "dtype": _pick_dtype(deseam_precision), "path": adapter_path})


class DWDDeSeam3DLoader:
    """Optional standalone legacy DWDDeSeam3D v2 loader."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "weight_name": (_list_deseam_weights(),),
                "precision": (["bf16", "fp16", "fp32"], {"default": "bf16"}),
            }
        }

    RETURN_TYPES = ("DWD_DESEAM_MODEL",)
    RETURN_NAMES = ("deseam_model",)
    FUNCTION = "load"
    CATEGORY = "DWD UltraFrame/Advanced"

    def load(self, weight_name: str, precision: str = "bf16"):
        path = _resolve_weight_path(weight_name)
        sd = extract_deseam_state_dict(path)
        base_ch = int(sd["stem.weight"].shape[0])
        net = DWDDeSeam3DV2(base_ch=base_ch)
        net.load_state_dict(sd, strict=True)
        net.eval()
        return ({"net": net, "dtype": _pick_dtype(precision), "path": path},)


class DWDDeSeam3DRefine:
    """Optional standalone legacy DWDDeSeam3D v2 refiner."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "deseam_model": ("DWD_DESEAM_MODEL",),
                "deseam_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.5, "step": 0.05}),
                "interior_authority": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "detail_preserve": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "multi_pass": ("INT", {"default": 1, "min": 1, "max": 2, "step": 1}),
                "chunk_t": ("INT", {"default": 8, "min": 1, "max": 32, "step": 1}),
                "temporal_overlap": ("INT", {"default": 1, "min": 0, "max": 4, "step": 1}),
                "spatial_tile_size": ("INT", {"default": 1024, "min": 0, "max": 2048, "step": 64}),
                "t0_offset": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1}),
                "preserve_frame0_phase": ("BOOLEAN", {"default": True}),
                "offload_to_cpu": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "adaptive_r16_threshold": ("FLOAT", {"default": 1.08, "min": 0.0, "max": 2.0, "step": 0.02}),
                "adaptive_r16_ramp": ("FLOAT", {"default": 0.27, "min": 0.05, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "refine"
    CATEGORY = "DWD UltraFrame/Advanced"

    def refine(
        self,
        images: torch.Tensor,
        deseam_model: dict,
        deseam_strength: float = 0.0,
        interior_authority: float = 0.0,
        detail_preserve: float = 0.0,
        multi_pass: int = 1,
        chunk_t: int = 8,
        temporal_overlap: int = 1,
        spatial_tile_size: int = 1024,
        t0_offset: int = 0,
        preserve_frame0_phase: bool = True,
        offload_to_cpu: bool = True,
        adaptive_r16_threshold: float = 1.08,
        adaptive_r16_ramp: float = 0.27,
    ):
        if deseam_strength == 0.0 or deseam_model is None:
            return (images,)
        device = mm.get_torch_device()
        net = deseam_model["net"]
        dtype = deseam_model["dtype"]
        net.to(device=device, dtype=dtype)
        try:
            out = refine_images_tensor(
                net=net,
                images=images,
                device=device,
                dtype=dtype,
                strength=deseam_strength,
                interior_authority=interior_authority,
                detail_preserve=detail_preserve,
                multi_pass=multi_pass,
                t0_offset=t0_offset,
                preserve_frame0_phase=preserve_frame0_phase,
                chunk_t=chunk_t,
                temporal_overlap=temporal_overlap,
                spatial_tile_size=spatial_tile_size,
                adaptive_r16_threshold=adaptive_r16_threshold,
                adaptive_r16_ramp=adaptive_r16_ramp,
            )
        finally:
            if offload_to_cpu:
                net.to("cpu")
                mm.soft_empty_cache()
        return (out,)


class DWDDecodePerfected:
    """Backward-compatible drop-in decoder (defaults to deseam_strength=0.0 for DWD UltraFrame)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "deseam_model": ("DWD_DESEAM_MODEL",),
                "deseam_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.5, "step": 0.05}),
                "interior_authority": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "detail_preserve": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "multi_pass": ("INT", {"default": 1, "min": 1, "max": 2, "step": 1}),
                "chunk_t": ("INT", {"default": 8, "min": 1, "max": 32, "step": 1}),
                "temporal_overlap": ("INT", {"default": 1, "min": 0, "max": 4, "step": 1}),
                "spatial_tile_size": ("INT", {"default": 1024, "min": 0, "max": 2048, "step": 64}),
                "offload_to_cpu": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "adaptive_r16_threshold": ("FLOAT", {"default": 1.08, "min": 0.0, "max": 2.0, "step": 0.02}),
                "adaptive_r16_ramp": ("FLOAT", {"default": 0.27, "min": 0.05, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode_and_refine"
    CATEGORY = "DWD UltraFrame/Advanced"

    def decode_and_refine(
        self,
        samples: dict,
        deseam_model: dict,
        deseam_strength: float = 0.0,
        interior_authority: float = 0.0,
        detail_preserve: float = 0.0,
        multi_pass: int = 1,
        chunk_t: int = 8,
        temporal_overlap: int = 1,
        spatial_tile_size: int = 1024,
        offload_to_cpu: bool = True,
        adaptive_r16_threshold: float = 1.08,
        adaptive_r16_ramp: float = 0.27,
    ):
        raw_images = _resolve_dwd_pixels(samples)
        if deseam_strength == 0.0 or deseam_model is None:
            return (raw_images,)
        refiner = DWDDeSeam3DRefine()
        return refiner.refine(
            images=raw_images,
            deseam_model=deseam_model,
            deseam_strength=deseam_strength,
            interior_authority=interior_authority,
            detail_preserve=detail_preserve,
            multi_pass=multi_pass,
            chunk_t=chunk_t,
            temporal_overlap=temporal_overlap,
            spatial_tile_size=spatial_tile_size,
            t0_offset=0,
            preserve_frame0_phase=True,
            offload_to_cpu=offload_to_cpu,
            adaptive_r16_threshold=adaptive_r16_threshold,
            adaptive_r16_ramp=adaptive_r16_ramp,
        )


class DWDSplitSigmaSchedule:
    """Legacy split-sigma scheduler preserved for backward compatibility."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": ([
                    "2+1_cinema_perfected",
                    "3+1_cinema_gold",
                    "1+1_ultra_fast",
                    "1+2_cinema_ultraframe",
                    "2+2_gold_4step",
                    "direct_native_2step",
                ], {"default": "2+1_cinema_perfected"}),
                "width": ("INT", {"default": 1440, "min": 256, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 2560, "min": 256, "max": 4096, "step": 32}),
                "shift_video": ("FLOAT", {"default": 12.0, "min": 1.0, "max": 20.0, "step": 0.5}),
                "shift_audio": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 12.0, "step": 0.5}),
            }
        }

    RETURN_TYPES = ("BOOLEAN", "INT", "INT", "SIGMAS", "SIGMAS", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("use_split_sigma", "draft_width", "draft_height", "sigmas_stage1", "sigmas_stage2", "shift_video", "shift_audio", "s2_dense_blocks")
    FUNCTION = "plan"
    CATEGORY = "DWD UltraFrame/Advanced"

    def plan(self, preset: str, width: int, height: int, shift_video: float, shift_audio: float):
        s2_dense = "0, 1"
        if height > width:
            dw, dh = min(768, width), min(1344, height)
        elif width > height:
            dw, dh = min(1344, width), min(768, height)
        else:
            dw, dh = min(768, width), min(768, height)

        if preset == "direct_native_2step":
            s1 = torch.tensor([0.9965398, 0.9044931, 0.0], dtype=torch.float32)
            s2 = torch.tensor([0.0], dtype=torch.float32)
            return (False, width, height, s1, s2, shift_video, shift_audio, s2_dense)
        if preset == "1+1_ultra_fast":
            full = _compute_piflow_sigmas(None, 2, 0.0, 0.93, 0.85, shift_video)
            return (True, dw, dh, full[:2], full[1:], shift_video, shift_audio, s2_dense)
        if preset == "3+1_cinema_gold":
            full = _compute_piflow_sigmas(None, 4, 0.0, 0.96, 0.70, shift_video)
            return (True, dw, dh, full[:4], full[3:], shift_video, shift_audio, s2_dense)
        if preset == "1+2_cinema_ultraframe":
            s1 = torch.tensor([0.9965398, 0.9044931], dtype=torch.float32)
            s2 = torch.tensor([0.9044931, 0.7270120, 0.0], dtype=torch.float32)
            return (True, dw, dh, s1, s2, shift_video, shift_audio, s2_dense)
        if preset == "2+2_gold_4step":
            s1 = torch.tensor([0.9965398, 0.9656042, 0.9044931], dtype=torch.float32)
            s2 = torch.tensor([0.9044931, 0.7270120, 0.0], dtype=torch.float32)
            return (True, dw, dh, s1, s2, shift_video, shift_audio, s2_dense)
        full = _compute_piflow_sigmas(None, 3, 0.0, 0.96, 0.45, shift_video)
        return (True, dw, dh, full[:3], full[2:], shift_video, shift_audio, s2_dense)


NODE_CLASS_MAPPINGS = {
    # Production first-start nodes
    "DWDUltraFrameLoader": DWDUltraFrameLoader,
    "DWDUltraFrameConfig": DWDUltraFrameConfig,
    "DWDUltraFrameDecode": DWDUltraFrameDecode,
    "DWDUltraFramePromptHelper": DWDUltraFramePromptHelper,
    # Zero-VAE-Encode Video Extend & Loop nodes
    **EXTEND_NODE_CLASS_MAPPINGS,
    # Backward-compatible nodes
    "DWDUnifiedAdapterLoader": DWDUnifiedAdapterLoader,
    "DWDDecodePerfected": DWDDecodePerfected,
    "DWDSplitSigmaSchedule": DWDSplitSigmaSchedule,
    "DWDDeSeam3DLoader": DWDDeSeam3DLoader,
    "DWDDeSeam3DRefine": DWDDeSeam3DRefine,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DWDUltraFrameLoader": "Load DWD UltraFrame Adapter",
    "DWDUltraFrameConfig": "DWD UltraFrame Setup (2+1 / 3+1 + Resolution)",
    "DWDUltraFrameDecode": "DWD UltraFrame Decode (Zero 5B VAE)",
    "DWDUltraFramePromptHelper": "DWD UltraFrame 6-Section Prompt Helper",
    **EXTEND_NODE_DISPLAY_NAME_MAPPINGS,
    "DWDUnifiedAdapterLoader": "Load Unified DWD Adapter (Advanced)",
    "DWDDecodePerfected": "DWD Decode Perfected (Advanced)",
    "DWDSplitSigmaSchedule": "DWD Split-Sigma Schedule (Legacy)",
    "DWDDeSeam3DLoader": "Load DWDDeSeam3D v2 (Legacy)",
    "DWDDeSeam3DRefine": "DWDDeSeam3D v2 Refine (Legacy)",
}
