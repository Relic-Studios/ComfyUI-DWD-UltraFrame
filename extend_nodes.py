"""Zero-VAE-Encode Native Latent Extend & Loop Nodes for ComfyUI-DWD-UltraFrame.

Solves two core problems with extending Decoder-Free Diffusion (DWD) videos without slow VAE re-encoding:
  1. Carry Stage 1's clean `denoised_output` (low-res) latent — NOT Stage 2's DWD-head high-res latent —
     splice ONLY into Stage 1 with `noise_mask = 0.0`, upscale once, and let Stage 2 refine the entire
     extended sequence ONCE (zero double-refinement darkening / quality loss, zero `vae.encode`).
  2. Align overlap strictly to complete 5-token (`17`-frame) causal VAE blocks (`overlap = 17` / `34` / `51`)
     by dropping any partial trailing `17n + 5` tokens (`tail_rem = T % 5`, typically `2` tokens = `5` frames)
     before slicing — eliminating split-block latent variance spikes and seam pops.

License: GNU AGPL-3.0-or-later
"""
from __future__ import annotations

import os
import pathlib
import re
import torch
import folder_paths
from comfy.nested_tensor import NestedTensor
from safetensors.torch import load_file as st_load_file, save_file as st_save_file

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)  # MiniMax H3 causal video VAE: 5 tokens = 17 frames

OVERLAP_MODES: dict[str, int | None] = {
    "17 frames (5 tokens — Recommended Block-Aligned)": 17,
    "34 frames (10 tokens — Long Context Block-Aligned)": 34,
    "51 frames (15 tokens — Max Context Block-Aligned)": 51,
    "22 frames (7 tokens — Legacy 17k+5)": 22,
    "Custom (use custom_overlap_frames below)": None,
}

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _latents_dir() -> pathlib.Path:
    d = pathlib.Path(folder_paths.get_output_directory()) / "dwd_ultraframe_latents"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _list_saved_latents() -> list[str]:
    d = _latents_dir()
    files = sorted(p.name for p in d.glob("*.safetensors"))
    return files or ["segment_01_stage1.safetensors"]


def _extract_av_streams(latent: dict) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    samples = latent.get("samples") if isinstance(latent, dict) else None
    if samples is None:
        return None, None
    if getattr(samples, "is_nested", False):
        parts = list(samples.unbind())
        if len(parts) >= 2:
            return parts[0], parts[1]
        return (parts[0] if parts else None), None
    return samples, None


def _tokens_to_frames(num_tokens: int) -> int:
    return sum(FRAME_PER_TOKEN[i % 5] for i in range(int(num_tokens)))


def _parse_ramp(ramp: str) -> list[float]:
    vals = [float(x) for x in str(ramp or "").split(",") if x.strip()]
    if any(not 0.0 <= v <= 1.0 for v in vals):
        raise ValueError(f"loop_ramp values must be between 0.0 and 1.0 (got {ramp!r})")
    return vals


def splice_stage1_continuation(
    target_latent: dict,
    previous_stage1_latent: dict,
    overlap_frames: int = 17,
    continue_audio: bool = True,
    loop_head_stage1_latent: dict | None = None,
    loop_frames: int = 0,
    loop_ramp: str = "",
) -> tuple[dict, int, int]:
    """Splice a previous clip's Stage-1 `denoised_output` latent into a new Stage-1 target latent.

    Returns:
        (spliced_latent, trim_prev_frames, overlap_frames_used)
    """
    overlap_frames = int(overlap_frames)
    block_aligned = overlap_frames >= 17 and overlap_frames % 17 == 0
    if not block_aligned and (overlap_frames < 5 or overlap_frames % 17 != 5):
        raise ValueError(
            f"overlap_frames={overlap_frames} must be a complete 5-token block multiple (17, 34, 51...) "
            "or a 17k+5 count (5, 22, 39...)."
        )

    tv, ta = _extract_av_streams(target_latent)
    if tv is None or not torch.is_tensor(tv):
        raise ValueError("target_latent must contain a MiniMax H3 video (or nested AV) latent tensor.")

    prev_v, prev_a = _extract_av_streams(previous_stage1_latent)
    if prev_v is None or not torch.is_tensor(prev_v):
        raise ValueError("previous_stage1_latent must contain a valid Stage-1 denoised latent.")

    if tuple(tv.shape[3:]) != tuple(prev_v.shape[3:]):
        raise ValueError(
            f"Spatial latent size mismatch: previous_stage1_latent is {tuple(prev_v.shape[3:])} "
            f"({int(prev_v.shape[4])*16}x{int(prev_v.shape[3])*16}) while target_latent is {tuple(tv.shape[3:])} "
            f"({int(tv.shape[4])*16}x{int(tv.shape[3])*16}). "
            "Make sure you connect Stage 1's `denoised_output` (low-res), NOT Stage 2's high-res output!"
        )

    k_v = (overlap_frames // 17) * 5 if block_aligned else (overlap_frames - 5) // 17 * 5 + 2
    if k_v >= int(tv.shape[2]):
        raise ValueError(
            f"Overlap of {overlap_frames} frames ({k_v} tokens) leaves no room for new frames "
            f"in target_latent ({int(tv.shape[2])} tokens)."
        )

    if block_aligned:
        # Drop trailing partial causal-block tokens (e.g. 2 tokens = 5 frames on 17n+5 takes)
        # so the held overlap starts and ends on exact 5-token (17f) causal VAE block boundaries!
        tail_rem = int(prev_v.shape[2]) % 5
        end_tok = int(prev_v.shape[2]) - tail_rem
        if k_v > end_tok:
            raise ValueError(
                f"Block-aligned overlap of {overlap_frames}f ({k_v} tokens) exceeds previous clip's "
                f"{end_tok} complete-block tokens."
            )
        tail_tokens = prev_v[:1, :, end_tok - k_v : end_tok]
        trim_prev_frames = _tokens_to_frames(tail_rem)
    else:
        if k_v > int(prev_v.shape[2]) or (int(prev_v.shape[2]) - k_v) % 5 != 0:
            raise ValueError(
                f"Legacy overlap of {overlap_frames}f ({k_v} tokens) does not align cleanly on previous clip "
                f"({int(prev_v.shape[2])} tokens). Use block-aligned 17 or 34 frames instead."
            )
        tail_tokens = prev_v[:1, :, -k_v:]
        trim_prev_frames = 0

    video = tv.clone()
    video[:, :, :k_v] = tail_tokens.to(device=video.device, dtype=video.dtype)

    has_audio = ta is not None and torch.is_tensor(ta)
    audio = ta.clone() if has_audio else None

    existing_mask = target_latent.get("noise_mask")
    if existing_mask is not None and getattr(existing_mask, "is_nested", False):
        m_parts = list(existing_mask.unbind())
        vm = m_parts[0].clone()
        am = m_parts[1].clone() if len(m_parts) >= 2 else None
    elif torch.is_tensor(existing_mask):
        vm = existing_mask.clone()
        am = None
    else:
        vm = torch.ones((1, 1, int(tv.shape[2]), 1, 1), dtype=torch.float32, device=tv.device)
        am = None

    if has_audio and am is None:
        am_shape = (1, 1) + (1,) * max(0, audio.ndim - 3) + (int(audio.shape[-1]),)
        am = torch.ones(am_shape, dtype=torch.float32, device=audio.device)

    # Lock overlap tokens in Stage 1 (noise_mask = 0.0 -> held clean; 1.0 -> newly generated)
    vm[:, :, :k_v] = 0.0

    k_a = 0
    if continue_audio and has_audio and prev_a is not None and torch.is_tensor(prev_a) and int(audio.shape[-1]) > 1:
        prev_total_frames = _tokens_to_frames(int(prev_v.shape[2]))
        k_drop_a = int(round(int(prev_a.shape[-1]) * (trim_prev_frames / float(max(1, prev_total_frames))))) if trim_prev_frames else 0
        end_a = int(prev_a.shape[-1]) - k_drop_a
        k_a = max(
            1,
            min(
                end_a,
                int(audio.shape[-1]) - 1,
                int(round(int(prev_a.shape[-1]) * (overlap_frames / float(max(1, prev_total_frames))))),
            ),
        )
        audio[..., :k_a] = prev_a[:1, ..., end_a - k_a : end_a].to(device=audio.device, dtype=audio.dtype)
        if am is not None:
            am[..., :k_a] = 0.0

    # Optional seamless loop closure: pin head segment's opening tokens to the end of this segment
    loop_frames = int(loop_frames or 0)
    if loop_head_stage1_latent is not None and loop_frames > 0:
        if loop_frames < 5 or loop_frames % 17 != 5:
            raise ValueError(f"loop_frames={loop_frames} must be 17k+5 (e.g. 5, 22, 39).")
        head_v, _ = _extract_av_streams(loop_head_stage1_latent)
        if head_v is None or not torch.is_tensor(head_v):
            raise ValueError("loop_head_stage1_latent has no video tensor.")
        if tuple(tv.shape[3:]) != tuple(head_v.shape[3:]):
            raise ValueError(f"Loop head size {tuple(head_v.shape[3:])} != target size {tuple(tv.shape[3:])}.")
        k_loop = (loop_frames - 5) // 17 * 5 + 2
        if k_v + k_loop >= int(tv.shape[2]) or (int(tv.shape[2]) - k_loop) % 5 != 0 or k_loop > int(head_v.shape[2]):
            raise ValueError(f"loop_frames={loop_frames} ({k_loop} tokens) does not fit target latent ({int(tv.shape[2])} tokens).")
        video[:, :, -k_loop:] = head_v[:1, :, :k_loop].to(device=video.device, dtype=video.dtype)
        vm[:, :, -k_loop:] = 0.0
        ramp_vals = _parse_ramp(loop_ramp)
        if len(ramp_vals) >= k_loop:
            raise ValueError(f"loop_ramp ({len(ramp_vals)} values) must be shorter than loop tail ({k_loop} tokens).")
        for i, rv in enumerate(ramp_vals):
            vm[:, :, int(vm.shape[2]) - k_loop + i] = rv

    out = dict(target_latent)
    if has_audio:
        out["samples"] = NestedTensor((video, audio))
        out["noise_mask"] = NestedTensor((vm, am))
    else:
        out["samples"] = video
        out["noise_mask"] = vm

    print(
        f"[DWDUltraFrameExtendSplice] overlap={overlap_frames}f (k_v={k_v}, k_a={k_a}, "
        f"block_aligned={block_aligned}, trim_prev={trim_prev_frames}f, loop={loop_frames}f)",
        flush=True,
    )
    return out, trim_prev_frames, overlap_frames


class DWDUltraFrameExtendSplice:
    """Zero-VAE-Encode native latent video/audio extension & loop splicer for DWD UltraFrame.

    Carry Stage 1's clean `denoised_output` (NOT Stage 2's output!) into the next segment's Stage 1
    with exact 5-token (17-frame) causal VAE block alignment — zero `vae.encode`, zero color shift,
    zero double-refinement degradation!
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "target_latent": (
                    "LATENT",
                    {
                        "tooltip": "Fresh Stage-1 LATENT from MiniMaxH3ReferenceToVideo (or MiniMaxH3ImageToVideo) for the new extended segment.",
                    },
                ),
                "previous_stage1_latent": (
                    "LATENT",
                    {
                        "tooltip": "Previous segment's Stage-1 `denoised_output` (low-res) — or loaded via DWDUltraFrameLoadLatent. Do NOT connect Stage 2's high-res latent!",
                    },
                ),
                "overlap_mode": (
                    list(OVERLAP_MODES.keys()),
                    {
                        "default": "17 frames (5 tokens — Recommended Block-Aligned)",
                        "tooltip": "17 frames (5 tokens) aligns strictly on complete MiniMax H3 causal VAE blocks (1,4,4,4,4), preventing split-block std spikes & seams.",
                    },
                ),
                "custom_overlap_frames": (
                    "INT",
                    {
                        "default": 17,
                        "min": 5,
                        "max": 200,
                        "step": 1,
                        "tooltip": "Used only when overlap_mode is 'Custom'. Must be 17k (block-aligned: 17, 34, 51) or 17k+5 (5, 22, 39).",
                    },
                ),
                "continue_audio": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Also splice & lock the matching tail of Stage 1's 32kHz audio latent for continuous sound/speech across segments.",
                    },
                ),
            },
            "optional": {
                "loop_head_stage1_latent": (
                    "LATENT",
                    {
                        "tooltip": "Optional: connect Segment 1's Stage-1 `denoised_output` to seamlessly loop this final segment back to the opening.",
                    },
                ),
                "loop_frames": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 107,
                        "step": 1,
                        "tooltip": "Optional loop closure length in 17k+5 frames (0 = disabled, 22 = smooth ~0.9s loop lock).",
                    },
                ),
                "loop_ramp": (
                    "STRING",
                    {
                        "default": "0.8,0.55,0.3",
                        "tooltip": "Optional noise_mask ramp on the first tokens of the loop tail (spreads transition smoothly across frames).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("LATENT", "INT", "INT")
    RETURN_NAMES = ("spliced_latent", "trim_prev_frames", "overlap_frames")
    FUNCTION = "splice"
    CATEGORY = "DWD UltraFrame"

    def splice(
        self,
        target_latent: dict,
        previous_stage1_latent: dict,
        overlap_mode: str,
        custom_overlap_frames: int = 17,
        continue_audio: bool = True,
        loop_head_stage1_latent: dict | None = None,
        loop_frames: int = 0,
        loop_ramp: str = "0.8,0.55,0.3",
    ):
        ov = OVERLAP_MODES.get(overlap_mode)
        overlap_frames = int(custom_overlap_frames) if ov is None else int(ov)
        return splice_stage1_continuation(
            target_latent=target_latent,
            previous_stage1_latent=previous_stage1_latent,
            overlap_frames=overlap_frames,
            continue_audio=bool(continue_audio),
            loop_head_stage1_latent=loop_head_stage1_latent,
            loop_frames=int(loop_frames),
            loop_ramp=loop_ramp if int(loop_frames) > 0 else "",
        )


class DWDUltraFrameSaveLatent:
    """Save a Stage-1 `denoised_output` AV latent safely as `.safetensors` for extending across runs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "stage1_latent": (
                    "LATENT",
                    {
                        "tooltip": "Connect Stage-1 SamplerCustomAdvanced `denoised_output` (low-res) to save for future zero-VAE extensions.",
                    },
                ),
                "filename": (
                    "STRING",
                    {
                        "default": "segment_01_stage1",
                        "tooltip": "Saved to ComfyUI/output/dwd_ultraframe_latents/<filename>.safetensors",
                    },
                ),
            }
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("stage1_latent", "saved_path")
    FUNCTION = "save_latent"
    OUTPUT_NODE = True
    CATEGORY = "DWD UltraFrame"

    def save_latent(self, stage1_latent: dict, filename: str = "segment_01_stage1"):
        v, a = _extract_av_streams(stage1_latent)
        if v is None or not torch.is_tensor(v):
            raise ValueError("stage1_latent has no valid video tensor to save.")
        clean = _SAFE_NAME_RE.sub("_", str(filename).strip()) or "segment_01_stage1"
        if not clean.endswith(".safetensors"):
            clean += ".safetensors"
        out_path = _latents_dir() / clean
        tensors = {"video": v.detach().to("cpu").contiguous()}
        if a is not None and torch.is_tensor(a):
            tensors["audio"] = a.detach().to("cpu").contiguous()
        tmp_path = out_path.with_suffix(".safetensors.tmp")
        st_save_file(tensors, str(tmp_path), metadata={"format": "dwd_ultraframe_stage1_av_v1"})
        os.replace(tmp_path, out_path)
        print(f"[DWDUltraFrameSaveLatent] Saved {out_path} (video={tuple(v.shape)}, audio={tuple(a.shape) if a is not None else None})", flush=True)
        return (stage1_latent, str(out_path))


class DWDUltraFrameLoadLatent:
    """Load a saved Stage-1 AV latent (`.safetensors`) for zero-VAE-encode Extend / Loop."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent_file": (
                    _list_saved_latents(),
                    {
                        "tooltip": "Pick a saved Stage-1 latent from ComfyUI/output/dwd_ultraframe_latents/",
                    },
                ),
            },
            "optional": {
                "custom_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional absolute path to a saved .safetensors Stage-1 latent (overrides dropdown if non-empty).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("stage1_latent",)
    FUNCTION = "load_latent"
    CATEGORY = "DWD UltraFrame"

    def load_latent(self, latent_file: str, custom_path: str = ""):
        path = pathlib.Path(custom_path.strip()) if custom_path.strip() else (_latents_dir() / latent_file)
        if not path.is_file():
            raise FileNotFoundError(
                f"Saved Stage-1 latent not found: {path}. Run Segment 1 with DWDUltraFrameSaveLatent first!"
            )
        tensors = st_load_file(str(path), device="cpu")
        if "video" not in tensors:
            raise ValueError(f"{path} is not a valid DWD UltraFrame Stage-1 latent (missing 'video' tensor).")
        video = tensors["video"]
        audio = tensors.get("audio")
        if audio is not None:
            return ({"samples": NestedTensor((video, audio))},)
        return ({"samples": video},)


class DWDUltraFrameJoinExtension:
    """Auto-trim & join an extended DWD UltraFrame clip seamlessly with the previous clip (exact frame & audio math)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prev_images": ("IMAGE",),
                "next_images": ("IMAGE",),
                "trim_prev_frames": (
                    "INT",
                    {
                        "default": 5,
                        "min": 0,
                        "max": 200,
                        "tooltip": "Connect `trim_prev_frames` from DWDUltraFrameExtendSplice (5 for 17f block-aligned on a 17n+5 clip).",
                    },
                ),
                "overlap_frames": (
                    "INT",
                    {
                        "default": 17,
                        "min": 0,
                        "max": 200,
                        "tooltip": "Connect `overlap_frames` from DWDUltraFrameExtendSplice (trimmed cleanly off the front of next_images).",
                    },
                ),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5}),
            },
            "optional": {
                "prev_audio": ("AUDIO",),
                "next_audio": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("joined_images", "joined_audio")
    FUNCTION = "join"
    CATEGORY = "DWD UltraFrame"

    def join(
        self,
        prev_images: torch.Tensor,
        next_images: torch.Tensor,
        trim_prev_frames: int = 5,
        overlap_frames: int = 17,
        fps: float = 24.0,
        prev_audio: dict | None = None,
        next_audio: dict | None = None,
    ):
        t_prev = int(trim_prev_frames)
        t_ov = int(overlap_frames)
        p_cut = prev_images[:-t_prev] if (t_prev > 0 and prev_images.shape[0] > t_prev) else prev_images
        n_cut = next_images[t_ov:] if (t_ov > 0 and next_images.shape[0] > t_ov) else next_images
        joined_images = torch.cat([p_cut, n_cut], dim=0)

        joined_audio = None
        if prev_audio is not None and next_audio is not None:
            pw = prev_audio["waveform"]
            nw = next_audio["waveform"]
            sr = int(prev_audio.get("sample_rate", 32000))
            s_prev = int(round((t_prev / float(fps)) * sr))
            s_ov = int(round((t_ov / float(fps)) * sr))
            pw_cut = pw[..., :-s_prev] if (s_prev > 0 and pw.shape[-1] > s_prev) else pw
            nw_cut = nw[..., s_ov:] if (s_ov > 0 and nw.shape[-1] > s_ov) else nw
            # Tiny 15ms micro-crossfade right at the join boundary to prevent any sample-step click
            xf = min(int(round(0.015 * sr)), pw_cut.shape[-1] // 4, nw_cut.shape[-1] // 4)
            if xf > 4:
                ramp = torch.linspace(0.0, 1.0, xf, device=pw_cut.device, dtype=pw_cut.dtype)
                blend = pw_cut[..., -xf:] * (1.0 - ramp) + nw_cut[..., :xf].to(device=pw_cut.device, dtype=pw_cut.dtype) * ramp
                wf = torch.cat([pw_cut[..., :-xf], blend, nw_cut[..., xf:].to(device=pw_cut.device, dtype=pw_cut.dtype)], dim=-1)
            else:
                wf = torch.cat([pw_cut, nw_cut.to(device=pw_cut.device, dtype=pw_cut.dtype)], dim=-1)
            joined_audio = {"waveform": wf, "sample_rate": sr}
        elif prev_audio is not None:
            joined_audio = prev_audio
        elif next_audio is not None:
            joined_audio = next_audio
        else:
            joined_audio = {"waveform": torch.zeros((1, 2, 1), dtype=torch.float32), "sample_rate": 32000}

        return (joined_images, joined_audio)


EXTEND_NODE_CLASS_MAPPINGS = {
    "DWDUltraFrameExtendSplice": DWDUltraFrameExtendSplice,
    "DWDUltraFrameSaveLatent": DWDUltraFrameSaveLatent,
    "DWDUltraFrameLoadLatent": DWDUltraFrameLoadLatent,
    "DWDUltraFrameJoinExtension": DWDUltraFrameJoinExtension,
}

EXTEND_NODE_DISPLAY_NAME_MAPPINGS = {
    "DWDUltraFrameExtendSplice": "DWD UltraFrame Video Extend / Loop Splice (Zero VAE Encode)",
    "DWDUltraFrameSaveLatent": "Save DWD UltraFrame Stage-1 Latent (For Extend)",
    "DWDUltraFrameLoadLatent": "Load DWD UltraFrame Stage-1 Latent (For Extend)",
    "DWDUltraFrameJoinExtension": "DWD UltraFrame Join Extended Clips (Auto Seam Trim)",
}
