# ComfyUI-DWD-UltraFrame

**Production ComfyUI Node Pack & `2+1` / `3+1` Workflows for `DWD UltraFrame` — Zero-VAE 1080p/2K Audio-Video for MiniMax H3 (`pi-H3`)**

[![Hugging Face Model](https://img.shields.io/badge/HuggingFace-Relic--Studios%2FDWD--UltraFrame-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Relic-Studios/DWD-UltraFrame)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL%203.0-blue.svg)](LICENSE)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-v0.46%2B-brightgreen)](https://github.com/comfyanonymous/ComfyUI)

`DWD UltraFrame` is a **`2.55 GB` drop-in mixed-precision adapter (`DWD_Ultraframe.safetensors`)** and production ComfyUI node pack for **MiniMax H3 (`Singularity v1.3 INT8` or official `ref2va_pruned_bf16`)** that decodes **1080p and 2K synchronized audio-video directly from DiT hidden states (`SolH3DWDHead`) — with ZERO 5B Video VAE decode and ZERO post-processing.**

Built through pure real-4K Mode-Seeking DMD2 + DINOv2/VGG16 perceptual supervision on 100% real multi-domain footage (live-action 4K, high-FPS 2D anime sakuga, 3D CGI, stop-motion), `DWD UltraFrame` eliminates the severe glittering speckle, diagonal crackle, and `16×16` patch-grid artifacts of raw 2-step/4-step DWD adapters while running **faster than Base `pi-H3` 4-Step** in `2+1` mode on a single RTX 5090.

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

## 30-Second Installation

### Prerequisites
- **ComfyUI `v0.46+`** (with native MiniMax H3 & `BlockSparseAttention` support)
- **`ComfyUI-piFlow`** installed in `ComfyUI/custom_nodes/ComfyUI-piFlow` ([Lakonik/ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow))
- **GPU**: NVIDIA RTX 4090 / 5090 / RTX PRO 6000 (24–32 GB VRAM recommended for 1080p/2K `2+1` & `3+1`)

### Option A — ComfyUI Manager (Recommended)
1. Open **ComfyUI Manager → Install via Git URL**
2. Paste:
   ```text
   https://github.com/Relic-Studios/ComfyUI-DWD-UltraFrame.git
   ```
3. Restart ComfyUI.

### Option B — Command Line (`git clone`)
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Relic-Studios/ComfyUI-DWD-UltraFrame.git
```
*(Zero extra Python dependencies — uses ComfyUI's built-in `torch` and `safetensors`.)*

### Step 2 — Download the Model Weights

**One-command verified download (SHA-256 checked):**
```bash
cd ComfyUI/custom_nodes/ComfyUI-DWD-UltraFrame
python download_models.py --comfy ../..
```

**Or download manually into `ComfyUI/models/`:**

| File | Size | Folder inside `ComfyUI/models/` | Source |
| :--- | :---: | :--- | :--- |
| **`DWD_Ultraframe.safetensors`** | `2.55 GB` | `models/loras/` | [Relic-Studios/DWD-UltraFrame](https://huggingface.co/Relic-Studios/DWD-UltraFrame) |
| **`Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors`** *(or `minimax_h3_ref2va_pruned_bf16.safetensors`)* | `~25 GB` | `models/diffusion_models/` | Singularity INT8 / [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| **`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`** *(or `nvfp4_awq`)* | `~32 GB` | `models/text_encoders/` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| **`minimax_h3_video_vae_fp16.safetensors`** *(ref/keyframe encode only)* | `~10 GB` | `models/vae/` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| **`minimax_h3_audio_vae_fp32.safetensors`** | `~605 MB` | `models/vae/` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| **`h3_upscaler_lms_v0.1.safetensors`** | `~1.1 GB` | `models/latent_upscale_models/` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |

**SHA-256 (`DWD_Ultraframe.safetensors`):**
```text
037677e5c852617980ff188f781745bac0bd95de836ab8dd8884032451167bda
```

---

## Included Production Nodes & Workflows

### 4 Drag-and-Drop Workflows (`example_workflows/`)
After restarting ComfyUI, open **Templates → ComfyUI-DWD-UltraFrame** (or drag any JSON from [`example_workflows/`](example_workflows/) directly onto your canvas):

1. **[`01_DWD_UltraFrame_T2V_2plus1_3plus1.json`](example_workflows/01_DWD_UltraFrame_T2V_2plus1_3plus1.json)** — Text-to-Video (`2+1 Fast` & `3+1 Cinema` in 1 dropdown!)
2. **[`02_DWD_UltraFrame_R2V_MultiRef_2plus1_3plus1.json`](example_workflows/02_DWD_UltraFrame_R2V_MultiRef_2plus1_3plus1.json)** — Multi-Reference R2V (`<Picture 1>`, `<Picture 2>`, `<Picture 3>`, expandable up to 9 refs!)
3. **[`03_DWD_UltraFrame_I2V_StartFrame_2plus1_3plus1.json`](example_workflows/03_DWD_UltraFrame_I2V_StartFrame_2plus1_3plus1.json)** — Image-to-Video (auto-scales your start frame to both Low-Res and High-Res!)
4. **[`04_DWD_UltraFrame_F2L_FirstToLast_2plus1_3plus1.json`](example_workflows/04_DWD_UltraFrame_F2L_FirstToLast_2plus1_3plus1.json)** — First-to-Last Frame morph (auto-scales both keyframes to Low-Res and High-Res!)

### How to Switch `2+1` ↔ `3+1` & Change Low-Res / High-Res in 2 Seconds

Every workflow is driven by **one single control node** — **`DWD UltraFrame Setup (2+1 / 3+1 + Resolution)` (`DWDUltraFrameConfig`)**:

- **`mode`**:
  - **`2+1 Fast (3 steps — Recommended)`**: 2 low-res structure/motion steps + 1 high-res 2K detail step (`max_raw_t=0.96`, `final_step_size_scale=0.45`). Fastest flagship quality — faster than Base `pi-H3` 4-Step!
  - **`3+1 Cinema (4 steps — Max Quality)`**: 3 low-res steps + 1 high-res 2K step (`max_raw_t=0.96`, `final_step_size_scale=0.70`). Maximum detail on complex action & multi-ref ensembles.
  - **`1+1 Draft (2 steps — Ultra-Fast)`**: 1 low-res + 1 high-res step for rapid iteration.
- **`resolution_preset`**: Pick **Portrait 2K (`1440×2560 ← 768×1344`)**, **Landscape 1080p (`1920×1088 ← 1344×768`)**, **Landscape 2K (`2560×1440 ← 1344×768`)**, **Portrait 1080p (`1088×1920 ← 768×1344`)**, **Square 2K (`1440×1440 ← 768×768`)**, or choose **`Custom`** and type **any mod-32 `low_res_width / low_res_height` and `high_res_width / high_res_height`**!
- **`frames`**: Automatically snaps to MiniMax H3's exact `17k + 5` temporal grid (`73`=3.0s, `124`=5.2s, `192`=8.0s, `243`=10.1s, `362`=15.1s at 24 fps).

### Included Nodes
- **`Load DWD UltraFrame Adapter` (`DWDUltraFrameLoader`)**: Loads `DWD_Ultraframe.safetensors` (`524` tensors: `INT8 ConvRot` DiT + pure `FP16` `SolH3DWDHead`), sets native `MiniMaxH3SigmaShift (12.0 / 6.0)`, and configures fast `BlockSparseAttention("0, 1")` in one node.
- **`DWD UltraFrame Setup (2+1 / 3+1 + Resolution)` (`DWDUltraFrameConfig`)**: All-in-one schedule & resolution planner outputting synced `low_width, low_height, high_width, high_height, frames, sigmas_stage1, sigmas_stage2`.
- **`DWD UltraFrame Decode (Zero 5B VAE)` (`DWDUltraFrameDecode`)**: Decodes RGB video frames directly from `SolH3DWDHead` — completely bypassing MiniMax H3's 5B Video VAE decode.
- **`DWD UltraFrame 6-Section Prompt Helper` (`DWDUltraFramePromptHelper`)**: Optional structured Context-IR prompt formatter for dialogue (`<d>[English] ... </d>`), soundscapes, and camera choreography.
- *(Advanced / Legacy compatibility nodes also included under `DWD UltraFrame/Advanced`: `DWDUnifiedAdapterLoader`, `DWDDecodePerfected`, `DWDSplitSigmaSchedule`, `DWDDeSeam3DLoader`, `DWDDeSeam3DRefine`.)*

---

## Technical Deep-Dive & Honest Notes

Read the complete phase-by-phase engineering chronicle — including our `BF16` half-ULP stall fix, the `MixedPrecisionOps.Linear._apply` autograd detachment discovery, why synthetic sharpening losses (`rsharp`, `GAN`, `FFT`, `contrast`) deep-fry skin while **0% synthetic pure real-4K DMD2 + DINOv2/VGG16** won our 16-scene double-blind audit **19 / 32 (`8/16` unanimous `2–0` sweeps, `0` DQs)** — in [**`TECHNICAL_REPORT.md`**](TECHNICAL_REPORT.md).

### Known Trade-offs & Upcoming Roadmap
- **Sparse Attention (`sol-attn`)**: Using `dense_blocks = "0, 1"` maximizes speed (matching our training distribution). On rare high-contrast edges or flat skies, switching `dense_blocks` to `"0, 1, 48, 49"` or `sparse_start_percent` to `0.25` in `DWDUltraFrameLoader` trades ~4–8% render time for extra spatial smoothness.
- **Audio & Next-Gen Upscaling Roadmap**: Native `shift_audio = 6.0` preserves crisp MiniMax H3 dialogue lip-sync and sound effects; on very quiet scenes a faint high-frequency floor can occasionally appear (an Audio-DMD2 polish pass and multi-tile 4K/8K upscaling suite are planned next).

---

## Credits & Acknowledgments

- **MiniMax** — for open-sourcing **MiniMax H3 (`ref2va` / `fl2va`)**.
- **LakonLab / Hansheng Chen** ([Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3) & [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow)) — for pioneering `pi-H3` Decoder-Free Diffusion (`DWD`), `SolH3DWDHead`, and `ComfyUI-piFlow`.
- **ComfyOrg** ([ComfyUI](https://github.com/comfyanonymous/ComfyUI) & [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)) — for ComfyUI v0.46, `BlockSparseAttention`, quantized packaging, and `h3_upscaler_lms_v0.1.safetensors`.
- **Singularity Maintainers** — for `Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8`.
- **Pom (Peter O'Malley), MatlowAI, Ashmotv & the [Banodoco](https://banodoco.ai/) Community** — for open-source video tooling, community testing, and research inspiration.
- **Real Multi-Domain Datasets** (zero AI-generated training clips): [APRIL-AIGC/UltraVideo](https://huggingface.co/datasets/APRIL-AIGC/UltraVideo), [Blender Open Movies](https://studio.blender.org/films/), and [Sakugabooru](https://huggingface.co/datasets/trojblue/sakugabooru2025).

## License

Released under **GNU AGPL-3.0-or-later** (see [`LICENSE`](LICENSE)), consistent with `ComfyUI-piFlow` and MiniMax H3 DWD derivatives.
