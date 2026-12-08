# ComfyUI-DWD-UltraFrame

**Standalone ComfyUI Node Pack & `2+1` / `3+1` Workflows for `DWD UltraFrame` — Ref2VA-Distilled Zero-VAE 1080p/2K Audio-Video for MiniMax H3**

[![Comfy Registry](https://img.shields.io/badge/Comfy%20Registry-comfyui--dwd--ultraframe-00C49A)](https://registry.comfy.org/publishers/relic-studios/nodes/comfyui-dwd-ultraframe)
[![Hugging Face Model](https://img.shields.io/badge/HuggingFace-Relic--Studios%2FDWD--UltraFrame-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Relic-Studios/DWD-UltraFrame)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL%203.0-blue.svg)](LICENSE)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-v0.46%2B%20Standalone-brightgreen)](https://github.com/comfyanonymous/ComfyUI)

`DWD UltraFrame` is a **`2.55 GiB` drop-in mixed-precision adapter (`DWD_Ultraframe.safetensors`)** and **100% standalone ComfyUI node pack** (no `ComfyUI-piFlow` installation required!) for **official stock MiniMax H3 Ref2VA** (`minimax_h3_ref2va_pruned_int8_convrot.safetensors` or `minimax_h3_ref2va_pruned_bf16.safetensors`). It decodes **1080p and 2K synchronized audio-video directly from DiT hidden states (`SolH3DWDHead`) — with ZERO 5B Video VAE decode and ZERO post-processing.**

### Why `DWD UltraFrame`?
- **Distilled Directly from MiniMax H3 `Ref2VA` (Fixes `pi-H3`'s Reference Gap)**: Official `pi-H3` was distilled on T2V/FL2V and degrades heavily on multi-reference conditioning. `DWD UltraFrame` is explicitly distilled from the **official MiniMax H3 `Ref2VA` teacher** — unlocking crisp, identity-locked **multi-reference `R2V` (1–9 reference images)** alongside `T2V`, `I2V`, and `F2L` in one `2.55 GiB` file.
- **100% Standalone — Zero External Custom Nodes**: Bundles the MiniMax H3 DWD runtime cleanly inside `dwd_runtime/` (GNU AGPL-3.0-or-later, derived from LakonLab's `ComfyUI-piFlow`). Works out of the box on stock ComfyUI `v0.46+` with **no `ComfyUI-piFlow` dependency** and **zero extra pip packages**.
- **0% Synthetic Sharpening — Pure Real-4K Mode-Seeking DMD2 + Audio-DMD2**: Eliminates the glittering speckle (`-96%` to `-100%`), diagonal crackle, and `16×16` patch-grid seams of raw DWD adapters while running **faster than Base `pi-H3` 4-Step** in `2+1` mode. Includes a dedicated `shift_audio = 6.0` Audio-DMD2 + Stage-2 `blocks.46..49` audio velocity lock pass (`-67%` to `-81%` Stage-2 audio velocity error).
- **Runs on RTX 3090 (24 GB), RTX 4090 (24 GB), RTX 5090 (32 GB) & RTX PRO 6000 (96 GB)**: Built-in **RTX 3090 / 24 GB** resolution presets (**`78.0 s`** warm / **`106.6 s`** cold for `1080p × 124f` on a 3090, avoiding the 5B VAE's `156 s` tiled fallback cliff) + automatic `sol-attn` → dense attention fallback on Ampere (`SM86`) + **true 100% Zero-Video-VAE** on pure-T2V workflows (`v1.2.2+` drops the unused 4.85 GiB Video VAE loader completely).

![DWD UltraFrame Multi-Genre 2K Showcase](assets/DWD_UltraFrame_GenreShowcase_8Grid.jpg)

---

## Highlights & Real RTX 5090 Benchmarks

All timings measured end-to-end (including sampling, native FP16 latent upscale, zero-VAE pixel decode, and 32 kHz audio decode) on a **single NVIDIA RTX 5090 (32 GB)** with `BlockSparseAttention("0, 1")` and `CRF 14` export:

| Flagship Scene | Modality & Spec | `DWD UltraFrame 2+1` (3 steps) | `DWD UltraFrame 3+1` (4 steps) | Base `pi-H3` 4-Step | Speckle Reduction (`ppm`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **15s Forest Continuous** | T2V `1088×1920 × 362f` (`15.1s`) | **`157.9 s`** (`0.0 ppm`) | `181.6 s` (`0.0 ppm`) | `179.3 s` (`15.1 ppm`, DQ) | **`15.1 → 0.0` (`-100%`)** |
| **8s Neo-Noir Dialogue** | T2V `1440×2560 × 192f` (`8.0s`) | **`116.5 s`** (`0.0 ppm`) | `126.9 s` (`0.0 ppm`) | `125.6 s` (`9.9 ppm`) | **`9.9 → 0.0` (`-100%`)** |
| **8s Anime Shrine I2V** | I2V `1440×2560 × 192f` (`8.0s`) | **`131.7 s`** (`3.3 ppm`) | `142.3 s` (`1.9 ppm`) | `139.8 s` (`48.3 ppm`, DQ) | **`48.3 → 1.9` (`-96.1%`)** |
| **5s Autumn→Winter F2L** | F2L `1440×2560 × 124f` (`5.2s`) | **`98.0 s`** (`5.3 ppm`) | `102.8 s` (`5.0 ppm`) | `102.1 s` (`556.3 ppm`) | **`556.3 → 5.0` (`-99.1%`)** |
| **5s 5-Ref Cyber Heist** | 5-Ref R2V `1440×2560 × 124f` | **`140.8 s`** (`0.1 ppm`) | `149.3 s` (`0.0 ppm`) | `149.7 s` (`577.3 ppm`) | **`577.3 → 0.0` (`-100%`)** |
| **5s MAPPA Sakuga Duel** | T2V `1440×2560 × 124f` (`5.2s`) | **`68.1 s`** (`0.0 ppm`) | `75.1 s` (`0.0 ppm`) | `74.7 s` (`38.5 ppm`) | **`38.5 → 0.0` (`-100%`)** |
| **5s F1 Monaco Wet Track** | T2V `1920×1088 × 124f` (`5.2s`) | **`45.6 s`** (`0.0 ppm`) | — | — | `0.0 ppm` / `0.1 diag` |
| **8s Ghibli Coastal Bakery** | T2V `1920×1088 × 192f` (`8.0s`) | **`75.8 s`** (`0.0 ppm`) | — | — | `0.0 ppm` / `0.4 diag` |
| **8s Dune Landscape 2K** | T2V `2560×1440 × 192f` (`8.0s`) | — | **`129.2 s`** (`0.0 ppm`) | — | `0.0 ppm` / `0.0 diag` |

### 1:1 Native-Pixel Macro Zoom Comparisons *(Zero Resize, Raw DWD Pixels)*

> Every panel below is an unscaled **1:1 native pixel crop** comparing `DWD UltraFrame (2+1 / 3+1)` against official Base `pi-H3 (2-Step / 4-Step)` on identical seeds and prompts.

| 15s Forest (`1088×1920 × 362f`) — Zero Speckle vs. Base Speckle Swarm | 8s Noir Dialogue (`1440×2560 × 192f`) — Clean 35mm Skin & Droplets |
| :---: | :---: |
| ![Forest 1:1 Zoom](assets/ZoomBoard_C6_T2V_15s_Forest_1to1.png) | ![Noir 1:1 Zoom](assets/ZoomBoard_C2_T2V_Noir_8s_1to1.png) |

| 8s Shrine Maiden I2V (`1440×2560`) — Locked Identity vs. Face Meltdown | 5s Autumn→Winter F2L (`1440×2560`) — Clean Twigs vs. Screen-Door Mesh |
| :---: | :---: |
| ![Shrine I2V 1:1 Zoom](assets/ZoomBoard_C3_I2V_ShrineMaiden_8s_1to1.png) | ![Shrine F2L 1:1 Zoom](assets/ZoomBoard_C4_F2L_Shrine_5s_1to1.png) |

| 5s MAPPA Sakuga (`1440×2560`) — Clean Cel Linework (`0.0 ppm`) | 5s 5-Ref Cyber Heist R2V (`1440×2560`) — `-100%` Speckle vs. Base |
| :---: | :---: |
| ![Sakuga 1:1 Zoom](assets/ZoomBoard_C1_T2V_Sakuga_5s_1to1.png) | ![Cyber5 R2V 1:1 Zoom](assets/ZoomBoard_C5_R2V5_CyberHeist_5s_1to1.png) |

*(Watch full-motion side-by-side Timing + `3x ZOOM` comparison videos on [Hugging Face (`Relic-Studios/DWD-UltraFrame`)](https://huggingface.co/Relic-Studios/DWD-UltraFrame)!)*

---

## GPU & VRAM Compatibility (Including RTX 3090 24 GB)

Skipping MiniMax H3's 5B Video VAE decode eliminates its **~9–10 GB decode footprint** and avoids the **~70 s+ tiled-decode cliff** on 24 GB GPUs (`78.0 s` warm steady vs. `84.6 s` resident / `156.1 s` tiled fallback on an RTX 3090). Starting in **`v1.2.2`**, pure Text-to-Video workflows (`01`, `05`, `06`, `07`) also drop the unused `minimax_h3_video_vae_fp16` loader completely (it is only needed for `R2V` / `I2V` / `F2L` image encoding or optional 5B hero decode), saving a **4.85 GiB** download and eliminating the extra Video VAE memory residency on T2V runs.

| GPU | VRAM / Arch | Recommended Base UNET & Text Encoder | Recommended Mode & Presets | Notes |
| :--- | :---: | :--- | :--- | :--- |
| **RTX 3090 / 3090 Ti** | `24 GB` (Ampere `SM86`) | `minimax_h3_ref2va_pruned_int8_convrot` + **`qwen3vl_32b_minimax_h3_nvfp4_awq`** | **`2+1 Fast`** · **`RTX 3090 / 24GB`** presets (`1280×704`, `1088×1920`, `1920×1088`, `73f–124f`) | ComfyUI `BlockSparseAttention` automatically falls back to dense SDPA/Flash on `SM86` (zero crashes). Verified **`78.0 s` warm / `106.6 s` cold** for `1920×1088 × 124f`. Use 32–64 GB system RAM for smooth ComfyUI dynamic VRAM offload (`64 GB` RAM also supports `2K` offload). |
| **RTX 4090** | `24 GB` (Ada `SM89`) | `minimax_h3_ref2va_pruned_int8_convrot` + `qwen3vl_32b_minimax_h3_nvfp4_awq` | **`2+1 Fast`** · `1080p` (`73f–192f`) or `2K` (`73f–124f`) | Full `sol-attn` sparse acceleration supported natively. |
| **RTX 5090** | `32 GB` (Blackwell `SM120`) | `minimax_h3_ref2va_pruned_int8_convrot` + `int8_convrot` (or `nvfp4_awq`) | **`2+1 Fast` & `3+1 Cinema`** · Full `2K` (`1440×2560`, `2560×1440`) up to `15s` (`362f`) | Flagship benchmark GPU (`45.6s` 5s 1080p, `68.1s` 5s 2K, `157.9s` 15s 1080p). |
| **RTX PRO 6000 / H100 / H200** | `80–96+ GB` | `minimax_h3_ref2va_pruned_bf16` or `int8_convrot` | **`3+1 Cinema`** · Full `2K` `362f` (`15.1s`) + 9-ref R2V | Zero CPU offload needed; full `BF16` native option. |

### Community-Verified RTX 3090 (24 GB) Benchmark & Decoder Comparison

Measured on `05_DWD_UltraFrame_RTX3090_24GB_Starter.json` (`1920×1088`, `124 frames`, 24 fps, ComfyUI `0.46.0`, PyTorch `2.12.1+cu130`) by [@yanbangqing-beep](https://github.com/yanbangqing-beep/h3-3090-bench) ([#1](https://github.com/Relic-Studios/ComfyUI-DWD-UltraFrame/issues/1)). Both decoders ran on **identical Stage-2 latents** (`v1.1.3` graph; `v1.2.2+` further removes the unused 5B Video VAE loader from pure-T2V workflows):

| Mode (`1920×1088 × 124f`, RTX 3090 24 GB) | `DWDUltraFrameDecode` (Warm) | `VAEDecode` 5B VAE (Warm) | PSNR vs. 5B VAE (`f10/60/110`) | Sharpness Ratio (`DWD / 5B`) | Mean Luma Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`2+1 Fast` (3 steps)** | **`78.0 s`** *(steady)* | `84.6–87.5 s` resident / **`156.1 s`** tiled cliff | **`29.37 / 29.25 / 29.41 dB`** | `~0.53×` | `+5.8 to +6.3` |
| **`3+1 Cinema` (4 steps)** | **`87.0 s`** *(steady)* | `84.0–86.5 s` resident | **`29.01–29.67 dB`** *(2 seed pairs)* | `~0.53×` | `+5.5 to +6.2` |
| **`1+1 Draft` (2 steps)** | `93.1 s` | `87.0 s` | `27.29–27.33 dB` | `~0.35×` | `+6.7 to +7.3` |

*(On 24 GB cards, the 5B Video VAE is bimodal: similar wall time when decode stays resident, ~`70 s` slower when it spills into tiled fallback. `DWDUltraFrameDecode` stays flat with zero cliff. Reproduce on your own GPU using our bundled [`scripts/bench/run-dwd.py`](scripts/bench/run-dwd.py) and [`scripts/bench/fidelity.py`](scripts/bench/fidelity.py) harness!)*

---

## 30-Second Standalone Installation

### Prerequisites
- **ComfyUI `v0.46+`** (native MiniMax H3 support)
- **Zero other custom nodes required!** *(No `ComfyUI-piFlow` installation needed — `ComfyUI-DWD-UltraFrame` v1.1+ bundles its own standalone DWD runtime, and remains 100% compatible if `ComfyUI-piFlow` is also installed.)*

### Option A — 1-Click Drag-and-Drop Workflow Install (Easiest!)
Every workflow JSON in [`example_workflows/`](example_workflows/) embeds Comfy Registry (`cnr_id: "comfyui-dwd-ultraframe"`) and native ComfyUI Missing-Model metadata:
1. Download any workflow below and **drag & drop it onto ComfyUI `v0.46+`**:
   - [**T2V `2+1 / 3+1` (2K)**](https://raw.githubusercontent.com/Relic-Studios/ComfyUI-DWD-UltraFrame/main/example_workflows/01_DWD_UltraFrame_T2V_2plus1_3plus1.json)
   - [**Multi-Ref `R2V` (1–9 Images)**](https://raw.githubusercontent.com/Relic-Studios/ComfyUI-DWD-UltraFrame/main/example_workflows/02_DWD_UltraFrame_R2V_MultiRef_2plus1_3plus1.json)
   - [**Image-to-Video `I2V`**](https://raw.githubusercontent.com/Relic-Studios/ComfyUI-DWD-UltraFrame/main/example_workflows/03_DWD_UltraFrame_I2V_StartFrame_2plus1_3plus1.json)
   - [**First-to-Last Frame `F2L`**](https://raw.githubusercontent.com/Relic-Studios/ComfyUI-DWD-UltraFrame/main/example_workflows/04_DWD_UltraFrame_F2L_FirstToLast_2plus1_3plus1.json)
   - [**RTX 3090 / 24 GB Starter (`1080p` + `nvfp4_awq`)**](https://raw.githubusercontent.com/Relic-Studios/ComfyUI-DWD-UltraFrame/main/example_workflows/05_DWD_UltraFrame_RTX3090_24GB_Starter.json)
   - [**Photorealism Dense10 + MMH3 Realism Slider (Zero-Plastic 2K)**](https://raw.githubusercontent.com/Relic-Studios/ComfyUI-DWD-UltraFrame/main/example_workflows/06_DWD_UltraFrame_Photoreal_Dense10_RealismSlider.json)
   - [**Zero-VAE-Encode Video + Audio Extend (`17f` Block-Aligned)**](https://raw.githubusercontent.com/Relic-Studios/ComfyUI-DWD-UltraFrame/main/example_workflows/07_DWD_UltraFrame_VideoExtend_ZeroVAEEncode.json)
2. Click **Install Missing Custom Nodes** in ComfyUI Manager (installs `comfyui-dwd-ultraframe` automatically from Comfy Registry — zero `ComfyUI-piFlow` needed!) and restart ComfyUI.
3. Click **Download** on the ComfyUI Missing Models dialog (all 6 required models download automatically), then press **Run**!

### Option B — Comfy Registry / ComfyUI Manager / `git clone`
```bash
comfy node install comfyui-dwd-ultraframe
```
Or in **ComfyUI Manager → Custom Nodes Manager**, search **`ComfyUI-DWD-UltraFrame`** (or install via Git URL `https://github.com/Relic-Studios/ComfyUI-DWD-UltraFrame.git`), or `git clone` into `ComfyUI/custom_nodes/`:
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Relic-Studios/ComfyUI-DWD-UltraFrame.git
```
*(Zero extra Python dependencies — uses ComfyUI's built-in `torch` and `safetensors`.)*

### Step 2 — Download the Model Weights

**Automatic download inside ComfyUI:** All 7 bundled workflows include ComfyUI's native missing-model auto-download metadata (with verified exact subfolder URLs), and `Load DWD UltraFrame Adapter` (`auto_download_if_missing = True`) automatically fetches `DWD_Ultraframe.safetensors` from Hugging Face on first run!

**Or run the one-command verified downloader** (automatically flattens Hugging Face subfolders like `latent_upscaler/` and blocks 0-byte 404 files):
```bash
cd ComfyUI/custom_nodes/ComfyUI-DWD-UltraFrame

# Adapter only (SHA-256 verified):
python download_models.py --comfy ../..

# Adapter + H3 latent upscaler (if you already have base MiniMax H3 files):
python download_models.py --comfy ../.. --upscaler

# Complete 6-file stack (RTX 5090 / 32 GB+):
python download_models.py --comfy ../.. --all

# Complete 6-file stack for RTX 3090 / 4090 (24 GB — uses NVFP4 AWQ text encoder):
python download_models.py --comfy ../.. --all --rtx3090

# Using an external shared models folder (extra_model_paths.yaml):
python download_models.py --models-dir /path/to/shared/models --all --rtx3090
```

**Or download manually into `ComfyUI/models/` using the exact direct file links below:**

| File | Size | Folder inside `ComfyUI/models/` | Exact Direct Download Link |
| :--- | :---: | :--- | :--- |
| **`DWD_Ultraframe.safetensors`** | `2.55 GiB` | `models/loras/` | [Direct Download](https://huggingface.co/Relic-Studios/DWD-UltraFrame/resolve/main/DWD_Ultraframe.safetensors) ([Repo](https://huggingface.co/Relic-Studios/DWD-UltraFrame)) |
| **`minimax_h3_ref2va_pruned_int8_convrot.safetensors`** *(stock INT8; or `bf16`)* | `19.5 GiB` | `models/diffusion_models/` | [Direct Download](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) ([Repo](https://huggingface.co/Comfy-Org/MiniMax-H3)) |
| **`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`** *(32 GB+)* | `25.3 GiB` | `models/text_encoders/` | [Direct Download](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors) ([Repo](https://huggingface.co/Comfy-Org/MiniMax-H3)) |
| **`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`** *(RTX 3090 / 4090 24 GB)* | `14.6 GiB` | `models/text_encoders/` | [Direct Download](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) ([Repo](https://huggingface.co/Comfy-Org/MiniMax-H3)) |
| **`minimax_h3_video_vae_fp16.safetensors`** *(only needed for R2V/I2V/F2L ref encoding or optional 5B hero decode — NOT required for pure-T2V workflows `01`, `05`, `06`, `07`!)* | `4.85 GiB` | `models/vae/` | [Direct Download](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors) ([Repo](https://huggingface.co/Comfy-Org/MiniMax-H3)) |
| **`minimax_h3_audio_vae_fp32.safetensors`** | `577 MiB` | `models/vae/` | [Direct Download](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) ([Repo](https://huggingface.co/Comfy-Org/MiniMax-H3)) |
| **`h3_upscaler_lms_v0.1.safetensors`** *(inside `latent_upscaler/` on HF!)* | `659 MiB` | `models/latent_upscale_models/` | [Direct Download](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/resolve/main/latent_upscaler/h3_upscaler_lms_v0.1.safetensors) ([Repo](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI)) |

> **External Model Folders (`extra_model_paths.yaml`) Note:** `ComfyUI-DWD-UltraFrame` `v1.2.1+` automatically discovers sibling `latent_upscale_models/` (and nested `latent_upscaler/`) folders alongside your external `loras`/`diffusion_models`/`vae` directories at startup so `LatentUpscaleModelLoader` never comes up empty. If you also want ComfyUI core to map it explicitly, add:
> ```yaml
> latent_upscale_models: latent_upscale_models
> ```
> to your `extra_model_paths.yaml`. Note that `h3_upscaler_lms_v0.1.safetensors` lives inside the `latent_upscaler/` subfolder on Hugging Face (not the repo root) — use the direct link above or `download_models.py --upscaler` so it lands cleanly at `models/latent_upscale_models/h3_upscaler_lms_v0.1.safetensors`.

**SHA-256 (`DWD_Ultraframe.safetensors`):**
```text
037677e5c852617980ff188f781745bac0bd95de836ab8dd8884032451167bda
```

---

## Included Production Nodes & Workflows

### 7 Drag-and-Drop Workflows (`example_workflows/`)
After restarting ComfyUI, open **Templates → ComfyUI-DWD-UltraFrame** (or drag any JSON from [`example_workflows/`](example_workflows/) directly onto your canvas — every workflow supports **1-click Install Missing Custom Nodes** & **1-click Download Missing Models**!):

1. **[`01_DWD_UltraFrame_T2V_2plus1_3plus1.json`](example_workflows/01_DWD_UltraFrame_T2V_2plus1_3plus1.json)** — Text-to-Video (`2+1 Fast` & `3+1 Cinema` in 1 dropdown!)
2. **[`02_DWD_UltraFrame_R2V_MultiRef_2plus1_3plus1.json`](example_workflows/02_DWD_UltraFrame_R2V_MultiRef_2plus1_3plus1.json)** — Multi-Reference R2V (`<Picture 1>`, `<Picture 2>`, `<Picture 3>`, expandable up to 9 refs — unlocked by our Ref2VA distillation!)
3. **[`03_DWD_UltraFrame_I2V_StartFrame_2plus1_3plus1.json`](example_workflows/03_DWD_UltraFrame_I2V_StartFrame_2plus1_3plus1.json)** — Image-to-Video (auto-scales your start frame to both Low-Res and High-Res!)
4. **[`04_DWD_UltraFrame_F2L_FirstToLast_2plus1_3plus1.json`](example_workflows/04_DWD_UltraFrame_F2L_FirstToLast_2plus1_3plus1.json)** — First-to-Last Frame morph (auto-scales both keyframes to Low-Res and High-Res!)
5. **[`05_DWD_UltraFrame_RTX3090_24GB_Starter.json`](example_workflows/05_DWD_UltraFrame_RTX3090_24GB_Starter.json)** — RTX 3090 / 24 GB VRAM Starter (pre-configured with `qwen3vl_32b_minimax_h3_nvfp4_awq` + `1920×1088 ← 1024×576` `2+1 Fast`!)
6. **[`06_DWD_UltraFrame_Photoreal_Dense10_RealismSlider.json`](example_workflows/06_DWD_UltraFrame_Photoreal_Dense10_RealismSlider.json)** — Zero-Plastic Photorealism (`attention_preset = Realism Dense10` selector + optional `MMH3-RealismSlider-V1` at `1.2`)
7. **[`07_DWD_UltraFrame_VideoExtend_ZeroVAEEncode.json`](example_workflows/07_DWD_UltraFrame_VideoExtend_ZeroVAEEncode.json)** — **Zero-VAE-Encode Video + Audio Extension** (carries Stage-1 `denoised_output` with exact `17`-frame / `5`-token causal VAE block alignment + auto-joins Segment 1 & Segment 2 into one continuous video!)

---

## Zero-VAE-Encode Video & Audio Extension (How It Works Without Quality Loss)

Extending DWD videos naively by carrying the final Stage-2 latent degrades quality and causes color/darkening shifts, while re-encoding DWD pixels through the 5B Video VAE negates DWD's speed advantage. **`v1.2.0` adds 4 dedicated native-latent Extend & Loop nodes** that solve this cleanly with **zero `vae.encode`**:

- **`DWDUltraFrameExtendSplice`**: Takes the previous clip's **Stage-1 `denoised_output` (low-res) latent** — *not* Stage 2's DWD-head latent — drops any partial trailing `17n + 5` tokens (`2` tokens = `5` frames), slices a complete **5-token (`17`-frame) causal VAE block** (or `34f` / `51f`), locks it in Stage 1 with `noise_mask = 0.0` (alongside the matching audio latent tail), and lets Stage 2 refine the entire extended clip **once** (zero double-refinement shift, zero split-block variance spike!). Also supports seamless **Loop closure** (`loop_head_stage1_latent`, `loop_frames`, `loop_ramp`).
- **`DWDUltraFrameSaveLatent` & `DWDUltraFrameLoadLatent`**: Save and reload Stage-1 `denoised_output` AV latents safely as `.safetensors` (`ComfyUI/output/dwd_ultraframe_latents/`) to chain multi-segment extensions across separate runs.
- **`DWDUltraFrameJoinExtension`**: Uses `trim_prev_frames` and `overlap_frames` directly from `DWDUltraFrameExtendSplice` to seamlessly trim and join Segment 1 + Segment 2 video & stereo audio with exact frame alignment.

---

## Photorealism Tip: Eliminating "Plastic / Oily" Skin (`attention_preset` Selector + `MMH3-RealismSlider-V1`)

Because adding more dense attention blocks adds significant compute on longer 5s–15s clips (where sparse attention provides the biggest speedup), `DWDUltraFrameLoader` keeps **`Fast Sparse (dense 0,1 | tau 1.0 — Fastest)`** as the default and exposes an **`attention_preset` selector** right inside every workflow — plus our pre-wired workflow **[`06_DWD_UltraFrame_Photoreal_Dense10_RealismSlider.json`](example_workflows/06_DWD_UltraFrame_Photoreal_Dense10_RealismSlider.json)**:

1. **Optional `attention_preset` selector in `DWDUltraFrameLoader`**:
   - **`Fast Sparse (dense 0,1 | tau 1.0 — Fastest)`** *(default)*: Best speed for 5s–15s renders.
   - **`Realism Dense10 (dense 0..3,44..49 | tau 0.70 | start 0.25)`**: Closely matches full 50-block dense attention on close-up skin pores, hair, and lighting while staying faster than Full Dense (negligible overhead on short 3s clips, noticeable extra compute on longer 5s–15s clips).
   - **`Full Dense (All 50 Blocks — Max Realism, Slowest)`**: Disables sparse attention completely for maximum fidelity.
2. **Optional companion LoRA — [`[MMH3] Realism Slider V1`](https://civitai.com/models/3014078/mmh3-realism-slider)** (`2.6 MB`, rank-1 MLP LoRA on `blocks.25..49` by `alcaitiff`, tip by `thevegit0`): drop a standard `LoraLoaderModelOnly` (`strength = 1.2` to `1.5`) directly after `DWDUltraFrameLoader`. The slider itself adds **zero extra render time** on both `Fast Sparse` and `Realism Dense10`, removes waxy/oily specular glare (`spec>235`: `-76%` to `-100%`), and cuts residual face speckle another `63–87%` while keeping freckles and pores crisp.

![Photorealism Dense10 + MMH3 Realism Slider Comparison](assets/Realism_Dense10_Slider_Comparison.jpg)

### How to Switch `2+1` ↔ `3+1` & Change Low-Res / High-Res in 2 Seconds

Every workflow is driven by **one single control node** — **`DWD UltraFrame Setup (2+1 / 3+1 + Resolution)` (`DWDUltraFrameConfig`)**:

- **`mode`**:
  - **`2+1 Fast (3 steps — Recommended)`**: 2 low-res structure/motion steps + 1 high-res detail step (`max_raw_t=0.96`, `final_step_size_scale=0.45`). Fastest flagship quality — faster than Base `pi-H3` 4-Step!
  - **`3+1 Cinema (4 steps — Max Quality)`**: 3 low-res steps + 1 high-res step (`max_raw_t=0.96`, `final_step_size_scale=0.70`). Maximum detail on complex action & multi-ref ensembles.
  - **`1+1 Draft (2 steps — Ultra-Fast)`**: 1 low-res + 1 high-res step for rapid iteration.
- **`resolution_preset`**:
  - **2K / 1080p Presets**: Portrait 2K (`1440×2560 ← 768×1344`), Landscape 1080p (`1920×1088 ← 1344×768`), Landscape 2K (`2560×1440 ← 1344×768`), Portrait 1080p (`1088×1920 ← 768×1344`), Square 2K (`1440×1440 ← 768×768`).
  - **RTX 3090 / 24 GB Presets**: Portrait 1080p (`1088×1920 ← 576×1024`), Landscape 1080p (`1920×1088 ← 1024×576`), Fast 720p (`1280×704 ← 640×352`).
  - **`Custom`**: Type **any mod-32 `low_res_width / low_res_height` and `high_res_width / high_res_height`**!
- **`frames`**: Automatically snaps to MiniMax H3's exact `17k + 5` temporal grid (`73`=3.0s, `124`=5.2s, `192`=8.0s, `243`=10.1s, `362`=15.1s at 24 fps).

### Included Nodes
- **`Load DWD UltraFrame Adapter` (`DWDUltraFrameLoader`)**: Standalone loader for `DWD_Ultraframe.safetensors` (`524` tensors: `INT8 ConvRot` DiT + pure `FP16` `SolH3DWDHead`), sets native `MiniMaxH3SigmaShift (12.0 / 6.0)`, and configures `BlockSparseAttention("0, 1")` (auto-falling back cleanly to dense on RTX 3090 / SM86).
- **`DWD UltraFrame Setup (2+1 / 3+1 + Resolution)` (`DWDUltraFrameConfig`)**: All-in-one schedule & resolution planner outputting synced `low_width, low_height, high_width, high_height, frames, sigmas_stage1, sigmas_stage2`.
- **`DWD UltraFrame Decode (Zero 5B VAE)` (`DWDUltraFrameDecode`)**: Decodes RGB video frames directly from `SolH3DWDHead` — completely bypassing MiniMax H3's 5B Video VAE decode.
- **`DWD UltraFrame 6-Section Prompt Helper` (`DWDUltraFramePromptHelper`)**: Optional structured Context-IR prompt formatter for dialogue (`<d>[English] ... </d>`), soundscapes, and camera choreography.
- *(Advanced / Legacy compatibility nodes also included under `DWD UltraFrame/Advanced`: `DWDUnifiedAdapterLoader`, `DWDDecodePerfected`, `DWDSplitSigmaSchedule`, `DWDDeSeam3DLoader`, `DWDDeSeam3DRefine`.)*

---

## Technical Deep-Dive & Honest Notes

Read the complete phase-by-phase engineering chronicle — including **Ref2VA distillation**, our `BF16` half-ULP stall fix, the `MixedPrecisionOps.Linear._apply` autograd detachment discovery, why synthetic sharpening losses (`rsharp`, `GAN`, `FFT`, `contrast`) deep-fry skin while **0% synthetic pure real-4K DMD2 + DINOv2/VGG16** won our 16-scene double-blind audit **19 / 32 (`8/16` unanimous `2–0` sweeps, `0` DQs)**, and our `shift_audio = 6.0` Audio-DMD2 + Stage-2 audio velocity lock pass — in [**`TECHNICAL_REPORT.md`**](TECHNICAL_REPORT.md).

### Known Trade-offs & Upcoming Roadmap
- **Zero-VAE Pixel Head (`SolH3DWDHead`) vs. 5B Video VAE Decode**: `DWDUltraFrameDecode` decodes directly from DiT hidden states in `<1 s` (keeping warm RTX 3090 runs flat at `78–87 s` with zero tiled-VAE cliff), trading some high-frequency detail and a consistent `+5.5–6.3` luma lift against the 5B 3D VAE (**`~29.3 dB`** PSNR across both `2+1 Fast` and `3+1 Cinema`, `~0.53×` Laplacian std ratio; see [#1](https://github.com/Relic-Studios/ComfyUI-DWD-UltraFrame/issues/1)). **Pro tip (Best of Both Worlds):** Because `DWD UltraFrame` still emits clean, standard MiniMax H3 Stage-2 latents, you can **iterate fast with `DWDUltraFrameDecode`**, and once you lock a hero seed, **swap `DWDUltraFrameDecode` for standard `VAEDecode` (`minimax_h3_video_vae_fp16`)** for full 5B-VAE micro-sharpness on the exact same shot.
- **Upcoming `SolH3DWDHead` 5B-VAE Alignment Pass (Closing the ~29 dB Gap)**: Nearly half of the remaining MSE between `SolH3DWDHead` and the 5B Video VAE comes from that flat `+6/255` DC brightness lift, with the rest in fine high-frequency micro-texture. A dedicated head-alignment training pass against 5B-VAE decoded real-4K targets (with DC luma calibration and `0%` synthetic sharpening) is planned next to push `SolH3DWDHead` closer to true 5B-VAE parity without reintroducing speckle.
- **Sparse Attention (`sol-attn`)**: Using `dense_blocks = "0, 1"` maximizes speed on RTX 4090 / 5090 / PRO 6000 (and auto-falls back to dense on RTX 3090). On rare high-contrast edges or flat skies, switching `dense_blocks` to `"0, 1, 48, 49"` or `sparse_start_percent` to `0.25` in `DWDUltraFrameLoader` trades ~4–8% render time for extra spatial smoothness.
- **Reproducible Benchmarking (`scripts/bench/`)**: Run exact same-latent `DWD` vs. `5B VAE` A/B comparisons on your own GPU using [`scripts/bench/run-dwd.py`](scripts/bench/run-dwd.py) and [`scripts/bench/fidelity.py`](scripts/bench/fidelity.py) (contributed by `@yanbangqing-beep`).
- **Audio & Next-Gen Upscaling Roadmap**: `DWD_Ultraframe.safetensors` includes our `shift_audio = 6.0` Audio-DMD2 + Stage-2 `blocks.46..49` audio lock (`-67%` to `-81%` Stage-2 audio velocity error); an extended audio-decoupled polish pass and multi-tile 4K/8K upscaling suite are planned next.

---

## Credits & Acknowledgments

- **MiniMax** — for open-sourcing **MiniMax H3 (`ref2va` / `fl2va`)**.
- **LakonLab / Hansheng Chen** ([Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3) & [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow)) — for pioneering `pi-H3` Decoder-Free Diffusion (`DWD`), `SolH3DWDHead`, and `ComfyUI-piFlow` (whose AGPL-3.0 MiniMax H3 DWD runtime components power `dwd_runtime/`).
- **ComfyOrg** ([ComfyUI](https://github.com/comfyanonymous/ComfyUI) & [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)) — for ComfyUI v0.46, `BlockSparseAttention`, and official quantized packaging (`minimax_h3_ref2va_pruned_int8_convrot`).
- **Alissonerdx & LBH-123-AI** — for `h3_upscaler_lms_v0.1.safetensors`.
- **[@yanbangqing-beep](https://github.com/yanbangqing-beep/h3-3090-bench)** — for independent cold-start RTX 3090 (24 GB) benchmarks, 5B-VAE PSNR/luma comparison, and install-path debugging ([#1](https://github.com/Relic-Studios/ComfyUI-DWD-UltraFrame/issues/1)).
- **Pom (Peter O'Malley), MatlowAI, Ashmotv & the [Banodoco](https://banodoco.ai/) Community** — for open-source video tooling, community testing, and research inspiration.
- **Real Multi-Domain Datasets** (zero AI-generated training clips): [APRIL-AIGC/UltraVideo](https://huggingface.co/datasets/APRIL-AIGC/UltraVideo), [Blender Open Movies](https://studio.blender.org/films/), and [Sakugabooru](https://huggingface.co/datasets/trojblue/sakugabooru2025).

## License

Released under **GNU AGPL-3.0-or-later** (see [`LICENSE`](LICENSE)), consistent with `ComfyUI-piFlow` and MiniMax H3 DWD derivatives.
