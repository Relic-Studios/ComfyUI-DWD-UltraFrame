#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BUCKET="${DWD_BUCKET:-gs://stream-dwd-train-614181553640}"
OUT_TAG="${DWD_OUT_TAG:-anyflow2_dwd_parity_v7_scale}"
BACKBONE="${DWD_BACKBONE:-AnyFlow2_H3_Ref2VA_4step}"
STAGE_MODE="${DWD_STAGE_MODE:-SingleStage_4step}"
STEPS="${DWD_STEPS:-1800}"
NUM_CLIPS="${DWD_NUM_CLIPS:-24}"
LR="${DWD_LR:-2e-5}"
GRAD_ACCUM="${DWD_GRAD_ACCUM:-4}"
EVAL_EVERY="${DWD_EVAL_EVERY:-100}"
SEED_CACHE_PREFIX="${DWD_SEED_CACHE_PREFIX:-outputs/anyflow2_dwd_parity_clean_v6}"
INIT_HEAD_GCS="${DWD_INIT_HEAD_GCS:-gs://stream-dwd-train-614181553640/outputs/anyflow2_dwd_parity_clean_v6/AnyFlow2_H3_Ref2VA_4step_SolH3DWDHead_FP16.safetensors}"

WORK="/workspace/anyflow2_dwd_run"
mkdir -p "$WORK" "$WORK/outputs/$OUT_TAG"
cd "$WORK"

echo "=== [GCP Vertex A100 — AnyFlow 2.0 + SolH3DWDHead 5B-VAE Parity & Extend Trainer] ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
apt-get update -qq && apt-get install -y -qq ffmpeg git libgl1 libglib2.0-0 >/dev/null 2>&1 || true

pip install -q --upgrade pip
pip install -q --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
pip install -q "comfy-kitchen>=0.2.41" comfy-aimdo safetensors huggingface_hub "transformers>=4.57.0" \
  accelerate einops kornia spandrel pillow tqdm pyyaml aiohttp yarl sentencepiece protobuf scipy \
  google-cloud-storage av psutil torchsde alembic sqlalchemy pydantic-settings matplotlib \
  comfyui-frontend-package comfyui-workflow-templates comfyui-embedded-docs blake3

git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$WORK/ComfyUI"
git clone --depth 1 https://github.com/Relic-Studios/ComfyUI-DWD-UltraFrame.git "$WORK/ComfyUI/custom_nodes/ComfyUI-DWD-UltraFrame"
git clone --depth 1 -b anyflow2-comfyui --single-branch https://github.com/NVlabs/AnyFlow.git "$WORK/ComfyUI/custom_nodes/AnyFlow2"

# Pull latest trainer script directly from GCS stage so overrides always take effect cleanly
python3 - << 'PYEOF'
import os
from google.cloud import storage
bname = os.environ.get("DWD_BUCKET", "gs://stream-dwd-train-614181553640").replace("gs://", "").strip("/")
storage.Client().bucket(bname).blob("stage/train_anyflow2_sol_dwd_head.py").download_to_filename("/workspace/anyflow2_dwd_run/train_anyflow2_sol_dwd_head.py")
PYEOF

# Check if GCS already has the full Phase 1 cache (2 * NUM_CLIPS .pt files across out_tag + seed_cache_prefix); if so, skip 42 GB DiT/CLIP/VAE downloads!
NEED_FULL=$(python3 - << 'PYEOF'
import os, pathlib
from google.cloud import storage
bname = os.environ.get("DWD_BUCKET", "gs://stream-dwd-train-614181553640").replace("gs://", "").strip("/")
out_tag = os.environ.get("DWD_OUT_TAG", "anyflow2_dwd_parity_v8_symseam")
seed_prefs = [p.strip().strip("/") for p in os.environ.get("DWD_SEED_CACHE_PREFIX", "").split(",") if p.strip()]
num_clips = int(os.environ.get("DWD_NUM_CLIPS", "24"))
bucket = storage.Client().bucket(bname)
names = set()
for pref in [f"outputs/{out_tag}/cache/"] + [f"{p}/cache/" for p in seed_prefs]:
    for b in bucket.list_blobs(prefix=pref):
        if b.name.endswith(".pt"):
            names.add(pathlib.Path(b.name).name)
print("0" if len(names) >= 2 * num_clips else "1")
PYEOF
)

if [ "$NEED_FULL" = "0" ]; then
  echo "=== [FAST RESUME] All cached clips already present in GCS! Downloading ONLY DWD_Ultraframe.safetensors (680 MiB) ==="
  python3 "$WORK/ComfyUI/custom_nodes/ComfyUI-DWD-UltraFrame/download_models.py" \
    --comfy "$WORK/ComfyUI"
else
  # Download verified stock MiniMax H3 + DWD_Ultraframe (head warm-init) + NVIDIA AnyFlow 2.0 H3-Ref2VA-33B 4-step LoRA
  python3 "$WORK/ComfyUI/custom_nodes/ComfyUI-DWD-UltraFrame/download_models.py" \
    --comfy "$WORK/ComfyUI" --all --rtx3090

  python3 - << 'PYEOF'
import pathlib, shutil, time
from huggingface_hub import hf_hub_download
t0 = time.perf_counter()
cached = hf_hub_download("dc-ai/AnyFlow2-LoRA-Collections", "H3-Ref2VA-33B/AnyFlow2-H3-Ref2VA-33B-4step.pt")
dst = pathlib.Path("/workspace/anyflow2_dwd_run/ComfyUI/models/loras/AnyFlow2-H3-Ref2VA-33B-4step.pt")
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(cached, dst)
print(f"Downloaded AnyFlow2-H3-Ref2VA-33B-4step.pt ({dst.stat().st_size/1024**3:.2f} GiB) in {time.perf_counter()-t0:.1f}s", flush=True)
PYEOF
fi

python3 "$WORK/train_anyflow2_sol_dwd_head.py" \
  --comfy-dir "$WORK/ComfyUI" \
  --dwd-node-dir "$WORK/ComfyUI/custom_nodes/ComfyUI-DWD-UltraFrame" \
  --af2-node-dir "$WORK/ComfyUI/custom_nodes/AnyFlow2" \
  --out-dir "$WORK/outputs/$OUT_TAG" \
  --backbone "$BACKBONE" \
  --stage-mode "$STAGE_MODE" \
  --num-clips "$NUM_CLIPS" \
  --extend-pairs \
  --steps "$STEPS" \
  --lr "$LR" \
  --grad-accum "$GRAD_ACCUM" \
  --ema-decay 0.992 \
  --eval-every "$EVAL_EVERY" \
  --val-clips 4 \
  --seed-cache-prefix "$SEED_CACHE_PREFIX" \
  --init-head-gcs "$INIT_HEAD_GCS" \
  --gcs-bucket "$BUCKET" \
  --gcs-prefix "outputs/$OUT_TAG"

echo "=== [GCP Vertex A100] ANYFLOW2 + DWD HEAD TRAINING COMPLETE ==="
