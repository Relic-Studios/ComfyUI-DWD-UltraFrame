#!/usr/bin/env python3
"""One-command verified model downloader for ComfyUI-DWD-UltraFrame.

Downloads and verifies `DWD_Ultraframe.safetensors` by default, or the complete
MiniMax H3 Ref2VA + upscaler stack with `--all` (add `--rtx3090` for the 14.6 GiB
NVFP4 AWQ text encoder recommended for 24 GB GPUs).

Handles Hugging Face subfolders automatically (such as
`latent_upscaler/h3_upscaler_lms_v0.1.safetensors`) so files land flat in the exact
ComfyUI `models/<folder>/` directory with zero 0-byte 404 files or nested folders.

Usage:
    # Adapter only (SHA-256 verified):
    python download_models.py --comfy ../..

    # Adapter + H3 latent upscaler (if you already have base MiniMax H3 weights):
    python download_models.py --comfy ../.. --upscaler

    # Complete stack (all 6 required files, standard 32 GB+ / RTX 5090):
    python download_models.py --comfy ../.. --all

    # Complete stack for RTX 3090 / 4090 24 GB (uses NVFP4 AWQ text encoder):
    python download_models.py --comfy ../.. --all --rtx3090

    # Custom external models directory (for extra_model_paths.yaml users):
    python download_models.py --models-dir /path/to/shared/models --all --rtx3090
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import shutil
import sys
import urllib.error
import urllib.request

EXPECTED_ADAPTER_SHA256 = "037677e5c852617980ff188f781745bac0bd95de836ab8dd8884032451167bda"

# (key, repo_id, hf_filename, target_subdir, local_filename, min_bytes, sha256_or_none)
MODEL_SPECS: dict[str, tuple[str, str, str, str, int, str | None]] = {
    "adapter": (
        "Relic-Studios/DWD-UltraFrame",
        "DWD_Ultraframe.safetensors",
        "loras",
        "DWD_Ultraframe.safetensors",
        2_500_000_000,
        EXPECTED_ADAPTER_SHA256,
    ),
    "upscaler": (
        "Alissonerdx/Minimax-H3-ComfyUI",
        "latent_upscaler/h3_upscaler_lms_v0.1.safetensors",
        "latent_upscale_models",
        "h3_upscaler_lms_v0.1.safetensors",
        600_000_000,
        None,
    ),
    "unet": (
        "Comfy-Org/MiniMax-H3",
        "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "diffusion_models",
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        19_000_000_000,
        None,
    ),
    "text_encoder_int8": (
        "Comfy-Org/MiniMax-H3",
        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "text_encoders",
        "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        25_000_000_000,
        None,
    ),
    "text_encoder_nvfp4": (
        "Comfy-Org/MiniMax-H3",
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "text_encoders",
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        14_000_000_000,
        None,
    ),
    "video_vae": (
        "Comfy-Org/MiniMax-H3",
        "vae/minimax_h3_video_vae_fp16.safetensors",
        "vae",
        "minimax_h3_video_vae_fp16.safetensors",
        4_500_000_000,
        None,
    ),
    "audio_vae": (
        "Comfy-Org/MiniMax-H3",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        "vae",
        "minimax_h3_audio_vae_fp32.safetensors",
        500_000_000,
        None,
    ),
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_urllib(url: str, target: pathlib.Path) -> None:
    tmp = target.with_suffix(target.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-DWD-UltraFrame/1.2.1"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            if getattr(resp, "status", 200) != 200:
                raise RuntimeError(f"HTTP {resp.status} for {url}")
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            with tmp.open("wb") as out:
                while True:
                    chunk = resp.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = 100.0 * downloaded / total
                        print(f"\r  {downloaded / 1024**2:,.1f} / {total / 1024**2:,.1f} MiB ({pct:5.1f}%)", end="", flush=True)
            if total > 0:
                print()
            if total > 0 and downloaded != total:
                raise RuntimeError(f"Incomplete download ({downloaded} / {total} bytes)")
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    tmp.replace(target)


def download_one(
    models_root: pathlib.Path,
    spec_key: str,
    skip_verify: bool = False,
) -> pathlib.Path:
    repo_id, hf_filename, subdir, local_name, min_bytes, expected_sha = MODEL_SPECS[spec_key]
    dest_dir = models_root / subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / local_name
    direct_url = f"https://huggingface.co/{repo_id}/resolve/main/{hf_filename}"

    if target.exists() and target.stat().st_size >= min_bytes:
        print(f"[SKIP] Already present ({target.stat().st_size / 1024**2:,.1f} MiB): {target}")
    else:
        if target.exists() and target.stat().st_size < min_bytes:
            print(f"[WARN] Removing truncated/empty file ({target.stat().st_size} bytes): {target}")
            target.unlink()

        print(f"[GET]  {repo_id}/{hf_filename} -> {target}")
        used_hf = False
        try:
            from huggingface_hub import hf_hub_download

            cached = pathlib.Path(hf_hub_download(repo_id=repo_id, filename=hf_filename))
            # Copy or hardlink flat into target so HF subfolders like `latent_upscaler/` never nest
            if target.exists():
                target.unlink()
            try:
                shutil.copy2(cached, target)
            except Exception:
                shutil.copyfile(cached, target)
            used_hf = True
        except ImportError:
            pass

        if not used_hf:
            _download_with_urllib(direct_url, target)

    size = target.stat().st_size
    if size < min_bytes:
        target.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded file {target.name} is unexpectedly small ({size} bytes < {min_bytes} bytes). "
            f"Removed corrupted/404 file. Verify URL: {direct_url}"
        )

    if expected_sha and not skip_verify:
        print(f"[HASH] Verifying SHA-256 for {target.name}...")
        got = sha256_file(target)
        if got != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch for {target}!\n  Expected: {expected_sha}\n  Got:      {got}")
        print(f"[OK]   Verified SHA-256: {got}")
    else:
        print(f"[OK]   Ready ({size / 1024**2:,.1f} MiB): {target}")

    return target


def main() -> None:
    ap = argparse.ArgumentParser(description="Download & verify DWD UltraFrame + MiniMax H3 models for ComfyUI.")
    ap.add_argument(
        "--comfy",
        type=pathlib.Path,
        default=pathlib.Path("../.."),
        help="Path to your ComfyUI root directory (default: ../.. when run from custom_nodes/ComfyUI-DWD-UltraFrame)",
    )
    ap.add_argument(
        "--models-dir",
        type=pathlib.Path,
        default=None,
        help="Optional explicit models root (e.g. external extra_model_paths.yaml base_path). Overrides --comfy.",
    )
    ap.add_argument(
        "--upscaler",
        action="store_true",
        help="Also download latent_upscaler/h3_upscaler_lms_v0.1.safetensors cleanly into models/latent_upscale_models/",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="Download all 6 required models (adapter, UNet, text encoder, video VAE, audio VAE, latent upscaler)",
    )
    ap.add_argument(
        "--rtx3090",
        action="store_true",
        help="With --all, download the 14.6 GiB NVFP4 AWQ text encoder instead of the 25.3 GiB INT8 one (recommended for 24 GB GPUs)",
    )
    ap.add_argument("--skip-verify", action="store_true", help="Skip SHA-256 verification on DWD_Ultraframe.safetensors")
    args = ap.parse_args()

    models_root = args.models_dir.resolve() if args.models_dir else (args.comfy.resolve() / "models")
    keys = ["adapter"]
    if args.upscaler or args.all:
        keys.append("upscaler")
    if args.all:
        keys.extend([
            "unet",
            "text_encoder_nvfp4" if args.rtx3090 else "text_encoder_int8",
            "video_vae",
            "audio_vae",
        ])

    print(f"Target ComfyUI models root: {models_root}")
    for key in keys:
        try:
            download_one(models_root, key, skip_verify=args.skip_verify)
        except Exception as exc:
            print(f"ERROR downloading {key}: {exc}", file=sys.stderr)
            sys.exit(1)

    if args.models_dir:
        print(
            "\nNote for external models directory (extra_model_paths.yaml):\n"
            "  ComfyUI-DWD-UltraFrame v1.2.1+ auto-discovers sibling `latent_upscale_models/` folders,\n"
            "  and you can also add `latent_upscale_models: latent_upscale_models` to extra_model_paths.yaml."
        )

    print("\nReady! Restart ComfyUI and open Templates -> ComfyUI-DWD-UltraFrame (or drag any JSON from example_workflows/).")


if __name__ == "__main__":
    main()
