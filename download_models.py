#!/usr/bin/env python3
"""One-command verified model downloader for ComfyUI-DWD-UltraFrame.

Downloads `DWD_Ultraframe.safetensors` (2.55 GiB, mixed INT8 ConvRot + pure FP16 SolH3DWDHead)
from Hugging Face (`Relic-Studios/DWD-UltraFrame`) directly into your ComfyUI `models/loras/` folder
and verifies its SHA-256 checksum.

Usage:
    python download_models.py --comfy /path/to/ComfyUI
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys

HF_REPO = "Relic-Studios/DWD-UltraFrame"
FILENAME = "DWD_Ultraframe.safetensors"
EXPECTED_SHA256 = "037677e5c852617980ff188f781745bac0bd95de836ab8dd8884032451167bda"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Download & verify DWD UltraFrame adapter for ComfyUI.")
    ap.add_argument(
        "--comfy",
        type=pathlib.Path,
        default=pathlib.Path("../.."),
        help="Path to your ComfyUI root directory (default: ../.. when run from custom_nodes/ComfyUI-DWD-UltraFrame)",
    )
    ap.add_argument("--skip-verify", action="store_true", help="Skip SHA-256 verification")
    args = ap.parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("Installing huggingface_hub is required: pip install huggingface_hub", file=sys.stderr)
        sys.exit(1)

    loras_dir = args.comfy.resolve() / "models" / "loras"
    loras_dir.mkdir(parents=True, exist_ok=True)
    target = loras_dir / FILENAME

    print(f"Downloading {HF_REPO}/{FILENAME} -> {target} ...")
    hf_hub_download(
        repo_id=HF_REPO,
        filename=FILENAME,
        local_dir=str(loras_dir),
    )

    if not args.skip_verify:
        print("Verifying SHA-256 checksum...")
        got = sha256_file(target)
        if got != EXPECTED_SHA256:
            print(f"ERROR: SHA-256 mismatch!\n  Expected: {EXPECTED_SHA256}\n  Got:      {got}", file=sys.stderr)
            sys.exit(1)
        print(f"OK — Verified SHA-256: {got}")

    print("\nReady! Restart ComfyUI and open Templates -> DWD UltraFrame (or drag any JSON from example_workflows/).")


if __name__ == "__main__":
    main()
