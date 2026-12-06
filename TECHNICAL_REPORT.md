# DWD UltraFrame — Technical Report & Phase-by-Phase Engineering Chronicle

**Model Artifact:** `DWD_Ultraframe.safetensors` (`2.55 GB`, `524` tensors, `12` INT8 ConvRot layers + pure `FP16` `SolH3DWDHead`, `0` non-finite tensors)  
**SHA-256:** `037677e5c852617980ff188f781745bac0bd95de836ab8dd8884032451167bda`  
**ComfyUI Pack:** [`Relic-Studios/ComfyUI-DWD-UltraFrame`](https://github.com/Relic-Studios/ComfyUI-DWD-UltraFrame)  
**Model Weights:** [`Relic-Studios/DWD-UltraFrame`](https://huggingface.co/Relic-Studios/DWD-UltraFrame)

---

## Executive Summary

Decoder-Free Diffusion (`DWD`), pioneered by LakonLab's `pi-H3`, removes the multi-billion-parameter 3D Video VAE decode bottleneck by mapping final MiniMax H3 DiT hidden states directly to RGB pixels through a lightweight neural decoder head (`SolH3DWDHead`). While dramatically faster than full VAE decode, deploying stock `pi-H3` 2-step and 4-step DWD adapters at 1080p/2K (`1440×2560`, `1920×1088`, `2560×1440`) across diverse production modalities (`T2V`, `I2V`, `F2L`, and multi-reference `R2V`) exposed six persistent failure modes:

1. **Lack of `Ref2VA` (multi-reference) compatibility**: Official `pi-H3` was distilled from the T2V/FL2V branch rather than `Ref2VA`, causing severe identity drift, reference leakage, and speckle explosions (`577–607 ppm`) on multi-reference `R2V` scenes.
2. **Glittering high-frequency speckle & diagonal micro-crackle** (`15–758 ppm` on forests, F2L foliage, I2V anime, and 5-reference cyberpunk scenes).
3. **Visible `16×16` and `32×32` DWD patch-boundary seams** across smooth gradients, backlit hair, dark skies, and 3D CGI surfaces.
4. **Temporal `4-frame` block shimmer** across MiniMax H3's `1 + 4k` frame boundary (`first_frame_proj_out` vs `proj_out`).
5. **Train-test sparse-attention mismatch** when dense-trained adapters are run under fast `BlockSparseAttention("0, 1")`.
6. **Catastrophic structural meltdowns** on stock `pi-H3` 2-step/4-step under demanding 8s I2V and 5s F2L trajectories.

**`DWD UltraFrame`** — distilled directly from the **official stock MiniMax H3 `Ref2VA` teacher** (`minimax_h3_ref2va_pruned_int8_convrot` / `bf16`) — resolves all six failures in a single portable **`2.55 GiB`** adapter requiring **zero 5B Video VAE decode**, **zero post-processing (`deseam_strength = 0.0`)**, and **zero external custom-node dependencies** (`ComfyUI-DWD-UltraFrame` v1.1 runs 100% standalone on ComfyUI `v0.46+`, supporting RTX 3090 24 GB through RTX PRO 6000).

---

## 1. Architecture & Three-Zone Mixed-Precision Packaging

`DWD UltraFrame` targets the 50-block MiniMax H3 `ref2va` audio-video DiT (`hidden = 5376`) and organizes its `524` tensors into three functionally distinct zones:

| Zone | Target Modules | Precision in Release | Role |
| :--- | :--- | :---: | :--- |
| **Zone 1** | Attention & MLP LoRA adapters (`blocks.0..45`) | `FP16 / BF16` | Fast `2+1` & `3+1` flow trajectory compression, motion coherence, multi-ref identity |
| **Zone 2** | Full linear weights & `adaln_proj` (`blocks.46..49`) | **`INT8 ConvRot`** (`12` layers, `groupsize=256`) | High-frequency texture reconstruction, seam alignment, latent-to-hidden transition |
| **Zone 3B** | **`SolH3DWDHead`** (`dwd_norm_out`, `feature_expand`, `blocks`, `first_frame_proj_out`, `proj_out`) | **Pure `FP16`** | Direct hidden-to-RGB pixel decoding — keeping `SolH3DWDHead` in pure `FP16` eliminates INT8 pixel-head quantization noise without bloating total file size (`2.55 GB`) |

All `final_layer.audio_out` parameters are strictly frozen (`0` leaked critic or `audio_out` overwrite keys).

---

## 2. Phase-by-Phase Engineering Journey

Every major decision in `DWD UltraFrame` was driven by controlled ablations, forensic tensor audits, and **independently shuffled 2-judge double-blind visual evaluations** (never relying on single-metric heuristics or unblinded inspection).

### Phase 0 & Phase 1 — Infrastructure & Critical Numerical Bug Fixes (`8× H200` → `1× RTX PRO 6000 Blackwell`)

Before quality could move forward, forensic gradient audits uncovered three silent blockers in standard BF16 DiT/DWD training:

1. **`BF16` Half-ULP Optimizer Stalling → `FP32MasterAdamW`**: Updating `589M` `SolH3DWDHead` parameters directly in `BF16` at $\eta \in [10^{-5}, 3\times 10^{-5}]$ caused step deltas to round to zero below `BF16`'s half-ULP floor. Maintaining `FP32` master weights and Adam moments in host RAM via `FP32MasterAdamW` restored exact convergence with zero NaNs (`f_skips = 0`).
2. **The `MixedPrecisionOps.Linear._apply` Autograd Detachment Bug**: Forensic parameter diffs revealed `0.00%` weight movement across all `589M` `SolH3DWDHead` Linear weights despite being passed to the optimizer. Tracing isolated ComfyUI's `MixedPrecisionOps.Linear._apply()`, which replaces `.weight`/`.bias` with detached tensors whenever `.to(device, dtype)` is invoked dynamically inside `forward()`. Removing that redundant `.to()` call immediately restored full gradient flow (`dwd_proj_out_grad_max: 0.000000 → 0.937500`, `missing_grad_count = 0`).
3. **Why Naive Pixel `L1 + PatchGAN` Fails**: Early `L1 + PatchGAN` runs softened optical micro-detail (`laplacian -41%` to `-61%`) while injecting adversarial grit. Switching to **Mode-Seeking DMD2** (Yin et al., NeurIPS 2024 Eq. 6–7) removed posterior-mean regression blur completely.

### Phase 2 — `PureG60`, `Zero-Speckle`, & `Zero-Grid` Foundations

- Training `SolH3DWDHead` on **22-frame cross-block windows** directly supervised MiniMax H3's `1 + 4k` temporal transition (`first_frame_proj_out` vs `proj_out`), eliminating 4-frame flicker.
- Replacing BF16 chunked-`GroupNorm` 3D upscalers with ComfyUI's native `FP16` **`h3_upscaler_lms_v0.1.safetensors`** eliminated horizontal chest-barcode resonance and saved ~10 seconds per 2K clip.
- **100% Real Multi-Domain Data (Zero Synthetic AI Training Clips)**: Curated `404` native `1080p/4K` clips across real camera footage ([UltraVideo](https://huggingface.co/datasets/APRIL-AIGC/UltraVideo)), 3D CGI ([Blender Open Movies](https://studio.blender.org/films/)), and high-FPS 2D anime ([Sakugabooru](https://huggingface.co/datasets/trojblue/sakugabooru2025)), paired with `100` multi-ref/dialogue/I2V/F2L auxiliary sequences — preventing domain collapse onto dark noir.

| 3× Dark-Sky Zero-Grid Proof | 4× Zero-Speckle Macro Proof |
| :---: | :---: |
| ![Zero Grid 3x Dark Sky](assets/fig_zerogrid_3x_darksky.jpg) | ![Zero Speckle 4x Macro](assets/fig_zerospeckle_4x_macro.jpg) |

### Phase 3 — Adapting Directly to Fast `BlockSparseAttention("0, 1")` (`Exp1B → Exp1C → Exp1D`)

To match or beat Base `pi-H3`'s wall-clock speed on consumer GPUs without post-processing (`deseam = 0.0`), we trained **natively inside ComfyUI's exact production `BlockSparseAttention("0, 1")`** across a `50/50` mix of exact **`fast_2p1`** (3-step) and **`fast_3p1`** (4-step) schedules (`c_no_grad = 46` in Stage 2 so pixel supervision updates `blocks.46..49` + `SolH3DWDHead` without blurring Stage-1 motion).

Each iteration was gated by a **16-Scene Multi-Genre Gauntlet** (`01_Noir`, `02_Cyber5_R2V5`, `03_Sakuga`, `04_Long8s_192f`, `05_Shrine_F2L`, `06_ShrineMaiden_I2V`, `07_CoastalDlg_3Ref`, `08_PortraitECU`, `09_Ghibli`, `10_Pixar_3D`, `11_SnowBlizzard`, `12_Underwater`, `13_Hands_Macro`, `14_DaylightStreet_Dlg`, `15_DarkAnime_NeonRain`, `16_StopMotion_Clay`) scored by **two independent double-blind judges (`32` votes)** inspecting full-motion video plus `1:1 FG` and `1:1 BG` native-pixel crops:

1. **`Exp1B_BalancedDMD2` (Step 40 → 70 → 100) — Catching Synthetic Sharpening Deep-Fry**:
   - Balancing Stage-1 DMD2 (`81.4%` grad) cleared `10_Pixar` `grid_16px`, **but** stacked synthetic sharpening terms (`l_rsharp = 0.15`, `l_gan = 0.045`, `l_contrast = 0.45`, `l_fft = 0.25`) caused compounding skin deep-frying and `5×` speckle growth (`05_Shrine spk: 63 → 138 → 314`).
2. **`Exp1C_OrganicClean` (Step 40) — Killing `rsharp` & `GAN`**:
   - Zeroing `rsharp = 0` and `gan = 0` immediately eliminated skin frying and cut training speckle `3.2×`, proving that synthetic sharpening heuristics were the direct culprit.
3. **`Exp1D_PureReal4K` (Step 40 → Step 70 → Step 100) — The `0%` Synthetic Breakthrough**:
   - We zeroed **every** synthetic perceptual/sharpening term (`rsharp = gan = fft = contrast = bokeh = bright = mfloor = 0.0`) and trained strictly on **Pure Real-4K Ground-Truth Supervision** (`58.4%` grad: `DINOv2-ViT-S = 150`, `VGG16 = 55`, `Charbonnier RGB = 1.20`) + **Architectural Guards** (`41.6%` grad: `seam = 2.0`, `spk = 2.0`, `xblk = 0.55`) + **Stage-1 Pure Mode-Seeking DMD2** (`dmd_weight = 30.0`, `H3_Cinematic_V2.0 = 0.28` live-action only, pure BF16 teacher on anime/CGI).
   - **`Exp1D_Step70` (Shipped as `DWD UltraFrame v1.0`) — Double-Blind Landslide**:
     - Won **`19 / 32` (`59.4%`)** blind votes against `Exp1B_Step40`, `Exp1C_Step40`, and `Exp1D_Step40` with **`8 / 16` unanimous `2–0` sweeps**, **`0` DQs**, **`0 / 32` `over_sharpen` flags**, and `75.0%` (`12/16`) exact 4-way inter-judge agreement.
     - Reduced speckle to **`0.0 ppm` on `12 / 16` scenes** (and slashed `05_Shrine_F2L` speckle by **`-99.2%`**, `180.8 → 1.5 ppm`, and diagonal crackle by **`-96.5%`**, `354 → 12.3 ppm`).
   - **Why We Stopped at `Step 70` Instead of `Step 100`**: A follow-up 32-vote blind audit comparing `Step 70` vs `Step 100` confirmed `Step 100` reduced `grid_16px` further on `10_Pixar` and `15_DarkAnime`, **but** began over-crisping sunlit human pores on `08_PortraitECU_Day` (`2–0` over-sharpen flag by both judges), whereas **`Exp1D_Step70`** retained #1 overall organic 35mm skin/look wins (`11/32` vs `Step 100`'s `7/32`) with zero skin over-sharpening.

### Phase 4 — Audio-DMD2 & Stage-2 `blocks.46..49` Audio Preservation (`Exp1E_AudioDMD2_sa6` — Released as `DWD_Ultraframe.safetensors`)

Because MiniMax H3 is a single-stream joint-token MMDiT (audio and video share all `blocks.0..45` LoRAs and `blocks.46..49` weights), diagnosing high-frequency audio floor drift uncovered two exact causes:
1. Earlier `Micro 2` real-4K pixel steps unfroze shared `blocks.46..49` with `0%` audio supervision while feeding pure Gaussian noise into the audio stream.
2. Earlier Stage-1 audio supervision used weak posterior-mean MSE (`audio_weight = 0.05`) instead of score matching, while discarding the fake critic's already-computed audio velocity `af`.

Controlled A/B human listening tests (`shift_audio = 6.0` vs `3.0` vs Stage-1 passthrough) confirmed that MiniMax H3 `pi-Flow`'s native **`shift_audio = 6.0`** sounds cleanest and preserves full acoustic presence. Starting directly from pure **`Exp1D_Step70`**, we ran **`Exp1E_AudioDMD2_sa6`** (`20` student steps after 6-step critic warmup at native `shift_audio = 6.0`):
- **True Audio DMD2 (`a_x0_fake - a_x0_real`)** across `Micro 0 / 1 / 3` at **zero extra forward passes**, balanced via Step-1 gradient audit to **`22.6%`** of Stage-1 LoRA gradient (`0%` blurry posterior-mean MSE).
- **Stage-2 `Micro 2` Real-Teacher Audio Velocity Lock (`blocks.46..49`)**, alternating quiet-floor and active-soundscape Stage-2 handoffs (`26.5%` of `blocks.46..49` tail gradient) — reducing Stage-2 audio velocity error **`C_s2aud` by `-67%` to `-81%`** (`0.208 → 0.039–0.069`) and restoring `10_Pixar` `>12 kHz` energy (`-43%`) directly back to `StockINT8` levels (`0.067% == 0.067%`), while preserving `Exp1D_Step70`'s organic real-4K visuals (`vgg=38, dino=105, seam=2.4, spk=2.2`, `C_spk = 0.0001–0.0006`).
- Packaged as the single official release adapter **`DWD_Ultraframe.safetensors`** (`2.55 GiB`, `524` tensors, `12` INT8 ConvRot layers + pure `FP16` `SolH3DWDHead`).

---

## 3. Flagship Head-to-Head vs. Official Base `pi-H3` (Single RTX 5090)

Across all 6 production flagship benchmarks (`C1..C6`, identical prompts/seeds, live RTX 5090 wall clock):

| Flagship | Resolution × Frames | `DWD UltraFrame 2+1` | `DWD UltraFrame 3+1` | Base `pi-H3` 2-Step | Base `pi-H3` 4-Step | Key Visual Difference (1:1 Macro) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`C6_15s_Forest`** | `1088×1920 × 362f` (`15.1s`) | **`157.9 s`** (`spk 0.0`) | `181.6 s` (`spk 0.0`) | `136.9 s` (`spk 0.4`) | `179.3 s` (`spk 15.1` DQ) | Zero speckle vs. Base 4-Step glittering swarm + fried bark |
| **`C2_Noir_8s`** | `1440×2560 × 192f` (`8.0s`) | **`116.5 s`** (`spk 0.0`) | `126.9 s` (`spk 0.0`) | `106.8 s` (`spk 18.3` DQ) | `125.6 s` (`spk 9.9`) | Natural 35mm wet skin & droplets vs. fried cyan brim |
| **`C3_ShrineI2V_8s`** | `1440×2560 × 192f` (`8.0s`) | **`131.7 s`** (`spk 3.3`) | `142.3 s` (`spk 1.9`) | `121.4 s` (`spk 161.7`) | `139.8 s` (`spk 48.3` DQ) | Clean locked anime identity vs. Base 4-Step face meltdown |
| **`C4_ShrineF2L_5s`** | `1440×2560 × 124f` (`5.2s`) | **`98.0 s`** (`spk 5.3`) | `102.8 s` (`spk 5.0`) | `90.8 s` (`spk 758.3` DQ) | `102.1 s` (`spk 556.3`) | Seamless autumn→winter twigs vs. screen-door mesh |
| **`C5_Cyber5_5s`** | `1440×2560 × 124f` (5 Refs) | **`140.8 s`** (`spk 0.1`) | `149.3 s` (`spk 0.0`) | `141.2 s` (`spk 606.7`) | `149.7 s` (`spk 577.3`) | `-99.98%` speckle & `-99.0%` diagonal crackle reduction |
| **`C1_Sakuga_5s`** | `1440×2560 × 124f` (`5.2s`) | **`68.1 s`** (`spk 0.0`) | `75.1 s` (`spk 0.0`) | `64.7 s` (`spk 0.0`) | `74.7 s` (`spk 38.5`) | Razor-clean cel lines & `0.0` speckle/crackle |

---

## 4. Exact Production Schedules (`2+1` & `3+1`)

`ComfyUI-DWD-UltraFrame`'s `DWDUltraFrameConfig` node computes the exact bit-for-bit `pi-Flow` shifted sigma schedules used during training and evaluation (`shift_video = 12.0`, `shift_audio = 6.0`):

- **`2+1 Fast` (3 steps — Recommended Flagship):**
  - `steps = 3`, `split_step = 2`, `max_raw_t = 0.96`, `final_step_size_scale = 0.45`
  - Stage 1 (Low-Res, e.g. `768×1344`): `sigmas = [0.996540, 0.940435, 0.719800]`
  - Stage 2 (High-Res, e.g. `1440×2560` via `h3_upscaler_lms_v0.1`): `sigmas = [0.719800, 0.000000]`
- **`3+1 Cinema` (4 steps — Max Quality):**
  - `steps = 4`, `split_step = 3`, `max_raw_t = 0.96`, `final_step_size_scale = 0.70`
  - Stage 1 (Low-Res): `sigmas = [0.996540, 0.965603, 0.904489, 0.727010]`
  - Stage 2 (High-Res): `sigmas = [0.727010, 0.000000]`
- **`1+1 Draft` (2 steps — Ultra-Fast):**
  - `steps = 2`, `split_step = 1`, `max_raw_t = 0.93`, `final_step_size_scale = 0.85`
  - Stage 1: `sigmas = [0.993767, 0.899531]` → Stage 2: `sigmas = [0.899531, 0.000000]`

---

## 5. Open Challenges & Next Releases (v1.1 Roadmap)

1. **Extended Audio-DMD2 & Multi-Seed Audio Polish**: `DWD_Ultraframe.safetensors` ships with our first 20-step `shift_audio = 6.0` Audio-DMD2 + Stage-2 `blocks.46..49` audio velocity lock pass (`Exp1E_sa6_Step26`, cutting `C_s2aud` by `-67%` to `-81%`); a longer Audio-DMD2 pass with pure BF16 audio teacher decoupling (disabling `CinV2` on audio tokens) is planned for v1.1.
2. **Sparse-Attention Boundary Tuning**: `DWDUltraFrameLoader` exposes `dense_blocks`, `sparse_tau`, and `sparse_start_percent` directly so users can trade +4–8% render time (`dense_blocks = "0, 1, 48, 49"`, `sparse_start_percent = 0.25`) to suppress rare `sol-attn` edge seams on flat skies.
3. **Next-Gen Multi-Tile 4K/8K Upscaling**: Dedicated tiled latent & style-sink upscaling workflows are planned as a separate expansion module on top of `ComfyUI-DWD-UltraFrame`.
