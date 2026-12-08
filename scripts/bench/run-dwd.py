#!/usr/bin/env python3
"""Run a ComfyUI UI-format workflow through the HTTP API with VRAM peak sampling.

Contributed by @yanbangqing-beep (h3-3090-bench, Issue #1) with UTF-8, COMFY_URL,
and dynamic VAELoader fallback fixes for true Zero-Video-VAE T2V workflows.

Generic converter: reads /object_info, maps widgets_values positionally to the
widget-type inputs (required then optional, in declaration order), resolves
links to [node_id, slot], skips MarkdownNote-style nodes, then submits and
polls while sampling VRAM via nvidia-smi. Set COMFY_URL to override the default
http://127.0.0.1:8188 endpoint.

Usage:
  python3 scripts/bench/run-dwd.py example_workflows/05_DWD_UltraFrame_RTX3090_24GB_Starter.json \\
      --label a \\
      --set '8:0=3+1 Cinema (4 steps — Max Quality)' \\
      --set '23:0=dwd_ultraframe/threepone_a' \\
      [--vae-decode-from 20]   # replace node 20 with VAEDecode(minimax_h3_video_vae_fp16)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request

BASE = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
DEFAULT_VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"

LINK_TYPES = {
    "MODEL", "CLIP", "VAE", "LATENT", "IMAGE", "VIDEO", "NOISE", "GUIDER",
    "SAMPLER", "SIGMAS", "CONDITIONING", "AUDIO", "MASK", "CLIP_VISION",
}
SKIP_NODES = {"MarkdownNote", "Note"}


def get(path: str):
    return json.load(urllib.request.urlopen(BASE + path, timeout=30))


def post(path: str, payload: dict):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        return json.load(urllib.request.urlopen(req, timeout=60))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {e.code} {path}: {body[:4000]}")


def is_widget(spec_type) -> bool:
    if isinstance(spec_type, list):
        return not (spec_type and spec_type[0] in {"IMAGE", "VIDEO", "AUDIO"})
    if spec_type in LINK_TYPES:
        return False
    if spec_type in {"COMBO", "COMFY_DYNAMICCOMBO_V3", "COMFY_AUTOGROW_V3_DUMMY"}:
        return True
    if spec_type.startswith("COMBO_"):
        return True
    if spec_type.startswith("COMFY_") or spec_type.startswith("AUTOGROW"):
        return False
    return spec_type in {"INT", "FLOAT", "STRING", "BOOLEAN"}


def build_api(workflow: dict, info: dict) -> dict:
    links = {}
    for link in workflow.get("links", []):
        links[link[0]] = (link[1], link[2])

    api = {}
    for node in workflow.get("nodes", []):
        ntype = node["type"]
        if ntype in SKIP_NODES:
            continue
        spec = info.get(ntype)
        if not spec:
            raise SystemExit(f"node type not installed: {ntype}")
        inputs = {}
        for inp in node.get("inputs") or []:
            if inp.get("link") is not None and inp["link"] in links:
                src, slot = links[inp["link"]]
                inputs[inp["name"]] = [str(src), slot]
        widgets = list(node.get("widgets_values") or [])
        wpos = 0
        schema = spec["input"]
        for section in ("required", "optional"):
            for name, decl in (schema.get(section) or {}).items():
                if not is_widget(decl[0]):
                    continue
                if name in inputs:
                    wpos += 1
                    continue
                if wpos < len(widgets):
                    inputs[name] = widgets[wpos]
                    wpos += 1
                elif section == "required":
                    raise SystemExit(f"{ntype}.{name} has no widget value (have {widgets})")
        api[str(node["id"])] = {"class_type": ntype, "inputs": inputs}
    return api


def apply_set(api: dict, expr: str) -> str:
    node_slot, value = expr.split("=", 1)
    node_id, slot = node_slot.split(":")
    entry = api.get(node_id)
    if entry is None:
        raise SystemExit(f"no node {node_id}")
    if not slot.isdigit():
        if slot not in entry["inputs"]:
            raise SystemExit(f"node {node_id} has no input {slot!r}; has {list(entry['inputs'])}")
        entry["inputs"][slot] = value
        return slot
    spec_inputs = list(entry["inputs"])
    idx = int(slot)
    key = spec_inputs[idx] if idx < len(spec_inputs) else None
    if key is None:
        raise SystemExit(f"node {node_id} has only {spec_inputs}")
    entry["inputs"][key] = value
    return key


def _find_or_inject_video_vae(api: dict, vae_name: str) -> str:
    for nid, node in api.items():
        if node.get("class_type") == "VAELoader":
            vn = str(node.get("inputs", {}).get("vae_name", ""))
            if "video_vae" in vn.lower():
                return nid
    new_id = str(max((int(k) for k in api if k.isdigit()), default=100) + 1)
    api[new_id] = {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}}
    return new_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("workflow")
    ap.add_argument("--label", default="run")
    ap.add_argument("--set", action="append", default=[], metavar="NODE:SLOT=VALUE")
    ap.add_argument(
        "--vae-decode-from",
        default=None,
        help="replace this DWDUltraFrameDecode node with VAEDecode",
    )
    ap.add_argument(
        "--video-vae",
        default=DEFAULT_VIDEO_VAE,
        help=f"video VAE filename to inject when --vae-decode-from is used on a Zero-Video-VAE workflow (default: {DEFAULT_VIDEO_VAE})",
    )
    args = ap.parse_args()

    info = get("/object_info")
    with open(args.workflow, encoding="utf-8") as fh:
        wf = json.load(fh)
    api = build_api(wf, info)

    for expr in args.set:
        key = apply_set(api, expr)
        print(f"set {expr.split('=')[0]} -> {key}={expr.split('=', 1)[1][:60]}")

    if args.vae_decode_from:
        nid = args.vae_decode_from
        samples = api[nid]["inputs"]["samples"]
        vae_nid = _find_or_inject_video_vae(api, args.video_vae)
        api[nid] = {"class_type": "VAEDecode", "inputs": {"samples": samples, "vae": [vae_nid, 0]}}
        print(f"node {nid} -> VAEDecode(samples={samples}, vae=node{vae_nid})")

    peak = [0]
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip()
                if out:
                    peak[0] = max(peak[0], int(out.splitlines()[0]))
            except Exception:
                pass
            time.sleep(0.5)

    t0 = time.time()
    threading.Thread(target=sample, daemon=True).start()
    res = post("/prompt", {"prompt": api})
    pid = res["prompt_id"]
    print("queued", pid)
    while True:
        time.sleep(3)
        hist = get(f"/history/{pid}")
        if pid in hist:
            break
        if time.time() - t0 > 3600:
            raise SystemExit("timeout")
    stop.set()
    wall = time.time() - t0
    entry = hist[pid]
    status = entry.get("status", {})
    print(json.dumps({
        "label": args.label,
        "prompt_id": pid,
        "wall_s": round(wall, 1),
        "peak_mib": peak[0],
        "status": status.get("status_str"),
        "completed": status.get("completed"),
        "outputs": entry.get("outputs", {}),
    }, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()
