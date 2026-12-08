# ComfyUI-DWD-UltraFrame

**Fast 3-Step (`2+1`) & 4-Step (`3+1`) 1080p/2K Audio-Video for MiniMax H3 — Standalone ComfyUI Node Pack (Zero 5B Video VAE Decode)**

[![Comfy Registry](https://img.shields.io/badge/Comfy%20Registry-comfyui--dwd--ultraframe-00C49A)](https://registry.comfy.org/publishers/relic-studios/nodes/comfyui-dwd-ultraframe)
[![Hugging Face Model](https://img.shields.io/badge/HuggingFace-Relic--Studios%2FDWD--UltraFrame-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Relic-Studios/DWD-UltraFrame)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL%203.0-blue.svg)](LICENSE)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-v0.46%2B%20Standalone-brightgreen)](https://github.com/comfyanonymous/ComfyUI)

`DWD UltraFrame` is a `2.55 GiB` drop-in adapter ([`DWD_Ultraframe.safetensors`](https://huggingface.co/Relic-Studios/DWD-UltraFrame)) and standalone ComfyUI node pack for **stock MiniMax H3 Ref2VA**. It decodes 1080p and 2K synchronized audio-video directly from DiT hidden states (`SolH3DWDHead`) with no 5B Video VAE decode and no external custom-node dependencies.

- **Works across T2V, I2V, F2L & 1–9 Image Multi-Ref (`R2V`)**: Distilled directly from MiniMax H3 `Ref2VA` so character identity holds across multi-reference shots.
- **Clean 2K Detail (`-96%` to `-100%` Speckle)**: Pure real-4K mode-seeking DMD2 + Audio-DMD2 with zero synthetic sharpening and zero `16×16` grid seams.
- **100% Standalone & RTX 3090–5090 Ready**: No `ComfyUI-piFlow` or extra pip packages required. Pure-T2V workflows need **zero 5B Video VAE** (`78s` warm on RTX 3090 24 GB; `45–158s` on RTX 5090 32 GB).

![DWD UltraFrame Multi-Genre 2K Showcase](assets/DWD_UltraFrame_GenreShowcase_8Grid.jpg)

---

## Quick Start (ComfyUI `v0.46+`)

### 1. Drag & Drop a Workflow (Recommended)
Every JSON in [`example_workflows/`](example_workflows/) supports **1-click Install Missing Custom Nodes** and **1-click Download Missing Models**:

- [**`01` T2V `2+1 / 3+1` (2K, Zero Video VAE)**](https://raw.githubusercontent.com/Relic-Studios/ComfyUI-DWD-UltraFrame/main/example_workflows/01_DWD_UltraFrame_T2V_2plus1_3plus1.json)
- [**`02` Multi-Ref `R2V` (1–9 Images)**](https://raw.githubusercontent.com/Relic-Studios/ComfyUI-DWD-UltraFrame/main/example_workflows/02_DWD_UltraFrame_R2V_MultiRef_2plus1_3plus1.json)
- [**`03` Image-to-Video `I2V`**](https://raw.githubusercontent.com/Relic-Studios/ComfyUI-DWD-UltraFrame/main/example_workflows/03_DWD_UltraFrame_I2V_StartFrame_2plus1_3plus1.json)
- [**`04` First-to-Last Frame `F2L`**](https://raw.githubusercontent.com/Relic-Studios/ComfyUI-DWD-UltraFrame/main/example_workflows/04_DWD_UltraFrame_F2L_FirstToLast_2plus1_3plus1.json)
- [**`05` RTX 3090 / 24 GB Starter (`1080p`, Zero Video VAE)**](https://raw.githubusercontent.com/Relic-Studios/ComfyUI-DWD-UltraFrame/main/example_workflows/05_DWD_UltraFrame_RTX3090_24GB_Starter.json)
- [**`06` Photorealism (`Realism Dense10` + Realism Slider)**](https://raw.githubusercontent.com/Relic-Studios/ComfyUI-DWD-UltraFrame/main/example_workflows/06_DWD_UltraFrame_Photoreal_Dense10_RealismSlider.json)
- [**`07` Zero-VAE-Encode Video + Audio Extend (`17f` Aligned)**](https://raw.githubusercontent.com/Relic-Studios/ComfyUI-DWD-UltraFrame/main/example_workflows/07_DWD_UltraFrame_VideoExtend_ZeroVAEEncode.json)

### 2. Or Install via CLI & Verified Downloader
```bash
comfy node install comfyui-dwd-ultraframe

# Download & verify models (flattens HF subfolders & blocks 0-byte 404s):
cd ComfyUI/custom_nodes/ComfyUI-DWD-UltraFrame
python download_models.py --comfy ../.. --all            # 32 GB+ GPUs (INT8 text encoder)
python download_models.py --comfy ../.. --all --rtx3090  # 24 GB GPUs (NVFP4 AWQ text encoder)
```

<details>
<summary><b>Manual Model Links, SHA-256 &amp; External <code>extra_model_paths.yaml</code> Setup</b></summary>

| File | Size | Folder inside `ComfyUI/models/` | Direct Link |
| :--- | :---: | :--- | :--- |
| **`DWD_Ultraframe.safetensors`** | `2.55 GiB` | `models/loras/` | [Download](https://huggingface.co/Relic-Studios/DWD-UltraFrame/resolve/main/DWD_Ultraframe.safetensors) |
| **`minimax_h3_ref2va_pruned_int8_convrot.safetensors`** | `19.5 GiB` | `models/diffusion_models/` | [Download](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) |
| **`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`** *(32 GB+)* | `25.3 GiB` | `models/text_encoders/` | [Download](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors) |
| **`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`** *(24 GB)* | `14.6 GiB` | `models/text_encoders/` | [Download](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) |
| **`minimax_h3_audio_vae_fp32.safetensors`** | `577 MiB` | `models/vae/` | [Download](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) |
| **`h3_upscaler_lms_v0.1.safetensors`** *(HF `latent_upscaler/`)* | `659 MiB` | `models/latent_upscale_models/` | [Download](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/resolve/main/latent_upscaler/h3_upscaler_lms_v0.1.safetensors) |
| **`minimax_h3_video_vae_fp16.safetensors`** *(R2V/I2V/F2L or optional 5B decode only — not needed for T2V)* | `4.85 GiB` | `models/vae/` | [Download](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors) |

- **SHA-256 (`DWD_Ultraframe.safetensors`):** `037677e5c852617980ff188f781745bac0bd95de836ab8dd8884032451167bda`
- **Other downloader flags:** `python download_models.py --comfy ../..` (adapter only), `--upscaler` (adapter + upscaler), `--models-dir /path/to/models` (custom shared folder).
- **`extra_model_paths.yaml`:** `v1.2.1+` auto-discovers sibling `latent_upscale_models/` (and nested `latent_upscaler/`) directories at startup. You can also add `latent_upscale_models: latent_upscale_models` explicitly in `extra_model_paths.yaml`.

</details>

---

## Live Video Demos *(Playable Inline with Audio)*

### 56-Second Continuous Zero-VAE-Encode Extend (`768×1344`, 24 fps + Stereo Audio)
One unbroken **56.2-second** multi-segment Extend chain rendered at **`768×1344`** using [`07_DWD_UltraFrame_VideoExtend_ZeroVAEEncode.json`](example_workflows/07_DWD_UltraFrame_VideoExtend_ZeroVAEEncode.json) with zero 5B Video VAE re-encoding ([full 15.6 MiB file](assets/DWD_UltraFrame_Extend_56s_Demo.mp4)):

https://github.com/user-attachments/assets/32444697-1079-4d1c-accd-0513f2ec84b7

### Side-by-Side `DWD UltraFrame` vs. Base `pi-H3` *(Real Timing + `3×` Zoom)*

**15s Forest Continuous (`1088×1920 × 362f` — Zero Speckle vs. Base Speckle Swarm)**

https://github.com/user-attachments/assets/6f51747d-7f60-4d96-bc39-5e1039905882

**5s 5-Ref Cyber Heist `R2V` (`1440×2560` — Ref2VA Multi-Ref Distillation)**

https://github.com/user-attachments/assets/3c15d020-3886-4b52-9f58-a67ec2169759

<details>
<summary><b>Watch 4 More Side-by-Side Videos (Noir Dialogue, Shrine I2V, F2L, MAPPA Sakuga)</b></summary>

**8s Neo-Noir Dialogue (`1440×2560 × 192f` — Clean 35mm Skin & Droplets)**

https://github.com/user-attachments/assets/7abe028c-d87b-4c1b-adc7-0c6f0c69e9b4

**8s Shrine Maiden `I2V` (`1440×2560` — Locked Identity vs. Face Meltdown)**

https://github.com/user-attachments/assets/6b360f83-9f60-4eae-a428-b3c9659541a5

**5s Autumn→Winter `F2L` (`1440×2560` — Clean Twigs vs. Screen-Door Mesh)**

https://github.com/user-attachments/assets/ac9cc2fe-dcf4-4c3e-b663-b566a7287f4e

**5s MAPPA Sakuga Duel (`1440×2560` — Clean Cel Linework, `0.0 ppm`)**

https://github.com/user-attachments/assets/a4336c2a-08bb-4782-a31b-87dac94a65e2

</details>

<details>
<summary><b>View Static 1:1 Native-Pixel Macro Zoom Crops</b></summary>

| 15s Forest (`1088×1920`) — Zero Speckle | 8s Noir Dialogue (`1440×2560`) — Clean Skin |
| :---: | :---: |
| ![Forest 1:1 Zoom](assets/ZoomBoard_C6_T2V_15s_Forest_1to1.png) | ![Noir 1:1 Zoom](assets/ZoomBoard_C2_T2V_Noir_8s_1to1.png) |

| 8s Shrine I2V (`1440×2560`) — Locked Identity | 5s Autumn→Winter F2L (`1440×2560`) — Zero Mesh |
| :---: | :---: |
| ![Shrine I2V 1:1 Zoom](assets/ZoomBoard_C3_I2V_ShrineMaiden_8s_1to1.png) | ![Shrine F2L 1:1 Zoom](assets/ZoomBoard_C4_F2L_Shrine_5s_1to1.png) |

| 5s MAPPA Sakuga (`1440×2560`) — Clean Linework | 5s 5-Ref Cyber Heist R2V (`1440×2560`) |
| :---: | :---: |
| ![Sakuga 1:1 Zoom](assets/ZoomBoard_C1_T2V_Sakuga_5s_1to1.png) | ![Cyber5 R2V 1:1 Zoom](assets/ZoomBoard_C5_R2V5_CyberHeist_5s_1to1.png) |

</details>

---

## GPU Support & Benchmarks

| GPU | VRAM | Recommended Stack | Typical Speed (`2+1 Fast`) |
| :--- | :---: | :--- | :--- |
| **RTX 3090 / 3090 Ti** | `24 GB` (`SM86`) | `int8` UNet + `nvfp4_awq` CLIP · `RTX 3090` presets (auto dense fallback) | **`78.0 s` warm / `106.6 s` cold** (`1080p × 124f`, zero tiled-VAE cliff) |
| **RTX 4090** | `24 GB` (`SM89`) | `int8` UNet + `nvfp4_awq` CLIP · `1080p` / `2K` + `sol-attn` | Native sparse acceleration |
| **RTX 5090** | `32 GB` (`SM120`) | `int8` UNet + `int8` CLIP · Full `2K` up to `15s` (`362f`) | **`45.6 s`** (5s 1080p) · **`68.1 s`** (5s 2K) · **`157.9 s`** (15s 1080p) |
| **RTX PRO 6000 / H100** | `80–96+ GB` | `bf16` or `int8` UNet · `3+1 Cinema` 2K `362f` + 9-ref R2V | Zero CPU offload |

<details>
<summary><b>Full RTX 5090 (9-Scene) &amp; RTX 3090 (vs. 5B VAE) Benchmark Tables</b></summary>

### RTX 5090 (32 GB, `BlockSparseAttention("0, 1")`, End-to-End)

| Scene | Modality & Spec | `2+1 Fast` | `3+1 Cinema` | Base `pi-H3` 4-Step | Speckle (`ppm`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **15s Forest Continuous** | T2V `1088×1920 × 362f` | **`157.9 s`** | `181.6 s` | `179.3 s` (DQ) | `15.1 → 0.0` (`-100%`) |
| **8s Neo-Noir Dialogue** | T2V `1440×2560 × 192f` | **`116.5 s`** | `126.9 s` | `125.6 s` | `9.9 → 0.0` (`-100%`) |
| **8s Anime Shrine I2V** | I2V `1440×2560 × 192f` | **`131.7 s`** | `142.3 s` | `139.8 s` (DQ) | `48.3 → 1.9` (`-96.1%`) |
| **5s Autumn→Winter F2L** | F2L `1440×2560 × 124f` | **`98.0 s`** | `102.8 s` | `102.1 s` | `556.3 → 5.0` (`-99.1%`) |
| **5s 5-Ref Cyber Heist** | R2V `1440×2560 × 124f` | **`140.8 s`** | `149.3 s` | `149.7 s` | `577.3 → 0.0` (`-100%`) |
| **5s MAPPA Sakuga Duel** | T2V `1440×2560 × 124f` | **`68.1 s`** | `75.1 s` | `74.7 s` | `38.5 → 0.0` (`-100%`) |
| **5s F1 Monaco Wet** | T2V `1920×1088 × 124f` | **`45.6 s`** | — | — | `0.0 ppm` |
| **8s Ghibli Bakery** | T2V `1920×1088 × 192f` | **`75.8 s`** | — | — | `0.0 ppm` |
| **8s Dune 2K** | T2V `2560×1440 × 192f` | — | **`129.2 s`** | — | `0.0 ppm` |

### Community-Verified RTX 3090 (24 GB, `1920×1088 × 124f`, Same Stage-2 Latents)
Measured by [@yanbangqing-beep](https://github.com/yanbangqing-beep/h3-3090-bench) ([#1](https://github.com/Relic-Studios/ComfyUI-DWD-UltraFrame/issues/1)). Reproduce on your GPU with [`scripts/bench/run-dwd.py`](scripts/bench/run-dwd.py) and [`scripts/bench/fidelity.py`](scripts/bench/fidelity.py):

| Mode | `DWDUltraFrameDecode` (Warm) | 5B `VAEDecode` (Warm) | PSNR vs. 5B VAE | Sharpness (`DWD/5B`) | Mean Luma Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`2+1 Fast`** | **`78.0 s`** *(steady)* | `84.6–87.5 s` resident / **`156.1 s`** tiled cliff | **`29.25–29.41 dB`** | `~0.53×` | `+5.8 to +6.3` |
| **`3+1 Cinema`** | **`87.0 s`** *(steady)* | `84.0–86.5 s` resident | **`29.01–29.67 dB`** | `~0.53×` | `+5.5 to +6.2` |
| **`1+1 Draft`** | `93.1 s` | `87.0 s` | `27.29–27.33 dB` | `~0.35×` | `+6.7 to +7.3` |

</details>

---

## Key Features & Controls

- **One Control Node (`DWDUltraFrameConfig`)**: Switch between **`2+1 Fast`** (3 steps), **`3+1 Cinema`** (4 steps), and **`1+1 Draft`** (2 steps), pick any 2K / 1080p / RTX 3090 / Custom mod-32 resolution, and auto-snap frame counts to H3's `17k + 5` grid (`73`, `124`, `192`, `243`, `362`).
- **Zero-VAE-Encode Video & Audio Extend (`07_Extend`)**: `DWDUltraFrameExtendSplice`, `SaveLatent`, `LoadLatent`, and `JoinExtension` carry Stage-1 `denoised_output` with exact `17`-frame (`5`-token) causal VAE block alignment — no re-encoding, no seam color shift, plus optional loop closure (see the **56s `768×1344` Extend Demo** above).
- **Zero-Plastic Photorealism (`06_Photoreal`)**: Use `attention_preset = Realism Dense10` in `DWDUltraFrameLoader` and/or drop [`[MMH3] Realism Slider V1`](https://civitai.com/models/3014078/mmh3-realism-slider) (`strength = 1.2–1.5`, zero speed overhead) after the loader to eliminate waxy skin glare while keeping pores crisp.

![Photorealism Dense10 + MMH3 Realism Slider Comparison](assets/Realism_Dense10_Slider_Comparison.jpg)

---

## Trade-offs & Roadmap

- **`SolH3DWDHead` vs. 5B VAE Decode**: Direct decoding finishes in `<1 s` (no tiled-VAE cliff on 24 GB GPUs) and sits around **`~29.3 dB`** PSNR vs. the 5B VAE (`~0.53×` sharpness std, `+5.5–6.3` luma lift). Because Stage 2 still emits standard H3 latents, you can **draft fast with `DWDUltraFrameDecode` and swap in `VAEDecode` (`minimax_h3_video_vae_fp16`)** on a locked hero seed for full 5B-VAE micro-texture.
- **Next Training Milestone**: A dedicated `SolH3DWDHead` alignment pass against 5B-VAE decoded real-4K targets (calibrating out the flat `+6/255` DC luma offset and closing the fine-texture gap with `0%` synthetic sharpening) is planned next.
- **Engineering Deep Dive**: See [**`TECHNICAL_REPORT.md`**](TECHNICAL_REPORT.md) for the full Ref2VA distillation chronicle, `BF16` half-ULP fix, `MixedPrecisionOps` autograd fix, Audio-DMD2 pass, and double-blind audit results.

---

## Credits & License

Built on open work by **MiniMax** (`MiniMax H3`), **LakonLab / Hansheng Chen** (`pi-H3`, `SolH3DWDHead`, `ComfyUI-piFlow`), **ComfyOrg** (`ComfyUI v0.46`, quantized weights), **Alissonerdx & LBH-123-AI** (`h3_upscaler_lms_v0.1`), **[@yanbangqing-beep](https://github.com/yanbangqing-beep/h3-3090-bench)** (RTX 3090 benchmarks & `scripts/bench/`), **alcaitiff / thevegit0** (`MMH3 Realism Slider V1`), and the **[Banodoco](https://banodoco.ai/)** community. Trained on real video datasets ([UltraVideo](https://huggingface.co/datasets/APRIL-AIGC/UltraVideo), [Blender Open Movies](https://studio.blender.org/films/), [Sakugabooru](https://huggingface.co/datasets/trojblue/sakugabooru2025)).

Released under **GNU AGPL-3.0-or-later** ([`LICENSE`](LICENSE)).
