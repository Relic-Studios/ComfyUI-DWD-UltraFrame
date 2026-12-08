#!/usr/bin/env python3
"""Compare two decoded videos frame-by-frame: PSNR, MAE, Laplacian sharpness, mean luma.

Contributed by @yanbangqing-beep (h3-3090-bench, Issue #1).

Usage:
  python3 scripts/bench/fidelity.py A.mp4 B.mp4 [--frames 10,60,110]

A and B are the same latents decoded two ways (or two codecs). Frames are pulled
with ffmpeg into a temp dir, then measured on luma. Set FFMPEG=/path/to/ffmpeg if
it is not on PATH.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")


def grab(video: str, index: int, outdir: str, tag: str) -> str:
    out = os.path.join(outdir, f"{tag}-{index}.png")
    cmd = [
        FFMPEG, "-y", "-v", "error", "-i", video,
        "-vf", f"select=eq(n\\,{index})", "-frames:v", "1", out,
    ]
    subprocess.run(cmd, check=True)
    if not os.path.exists(out):
        raise SystemExit(f"frame {index} not extracted from {video}")
    return out


def luma(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float64)


def lap_var(arr: np.ndarray) -> float:
    lapl = (
        4 * arr[1:-1, 1:-1]
        - arr[:-2, 1:-1] - arr[2:, 1:-1]
        - arr[1:-1, :-2] - arr[1:-1, 2:]
    )
    return float(lapl.var())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--frames", default="10,60,110")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    rows = []
    with tempfile.TemporaryDirectory() as td:
        for idx in [int(x) for x in args.frames.split(",")]:
            pa = grab(args.a, idx, td, "a")
            pb = grab(args.b, idx, td, "b")
            la, lb = luma(pa), luma(pb)
            if la.shape != lb.shape:
                raise SystemExit(f"frame {idx} shape mismatch {la.shape} vs {lb.shape}")
            mse = float(np.mean((la - lb) ** 2))
            psnr = float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
            rows.append({
                "frame": idx,
                "psnr_db": round(psnr, 2),
                "mae": round(float(np.mean(np.abs(la - lb))), 2),
                "sharp_a": round(lap_var(la), 2),
                "sharp_b": round(lap_var(lb), 2),
                "sharp_std_a": round(lap_var(la) ** 0.5, 2),
                "sharp_std_b": round(lap_var(lb) ** 0.5, 2),
                "luma_a": round(float(la.mean()), 1),
                "luma_b": round(float(lb.mean()), 1),
            })

    print(f"{args.label_a} vs {args.label_b}")
    print("| frame | PSNR | MAE | sharpness A (std) | sharpness B (std) | mean luma A / B |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['frame']} | {r['psnr_db']} dB | {r['mae']} | {r['sharp_std_a']} | "
            f"{r['sharp_std_b']} | {r['luma_a']} / {r['luma_b']} |"
        )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump({"a": args.a, "b": args.b, "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
