# PAI EdgeSPAN v1 — Technical Architecture & Scientific Benchmark (Public Release)

**PAI EdgeSPAN v1** is a complete 20-model family of real-time neural video and game super-resolution (`2x`) and restoration (`1x`) networks engineered for **anti-ringing (zero-halo) fidelity, temporal stability, and ultra-low GPU latency** across `mpv` GLSL shaders, WebGL 2, and ONNX Runtime / TensorRT.

> **Scope & Framing Note:** EdgeSPAN v1 is designed for **real-time video playback and interactive 2D/3D games**, where ringing halos, edge overshoot, and frame-to-frame shimmer degrade viewing quality. Objective metrics (`PSNR`, `SSIM`, `Halo`) naturally favor faithful anti-ringing reconstruction over synthetic texture hallucination; users seeking invented micro-textures on still photographs may still prefer heavyweight GANs, while EdgeSPAN targets clean, artifact-free real-time motion at up to **100–820+ FPS at 4K** in `mpv`.

## 1. Licensing (Split Code vs. Model Weights)

| Component | License | Commercial Use |
|---|---|---|
| **WebGL 2 Engine & RPG Maker MZ Plugin Code** (`rpgmaker-webgl2-kit/*.js`) | **MIT License** | Permitted (including commercial indie games on Steam / itch.io) |
| **Pretrained Model Weights & Shaders** (`.onnx`, `.glsl`, embedded FP16 weights) | **CC-BY-NC-4.0** | Non-commercial free; commercial media players, IPTV apps, upscalers, and video tools require a commercial license |
| **Additional Indie Game Grant** *(bundled WebGL 2 kit weights only)* | **Supplemental Grant** (alongside `CC-BY-NC-4.0`) | Free to bundle in commercial indie games earning under \$50,000 USD annual gross revenue with credit to **PAI Studio** |

---

## 2. Complete 20-Model Inventory (Desktop `mpv` GLSL + ONNX Opset 16)

All 20 checkpoints are verified with `strict=True`, `Model Soup = True`, zero NaN/Inf weights, and PyTorch-to-ONNX opset 16 numerical parity **`<= 4.17e-07`**.

| Model Name (Real & Anime) | Task | Target Hardware | Architecture Variant | Fused Params | GFLOPs @1080p | WebGL 2 | mpv GLSL | ONNX/TRT |
|---|---|---|---|---:|---:|:---:|:---:|:---:|
| `2x_EdgeSPAN_Max_*_v1` | 2x SR | High-End GPU | 64ch Deep RepConv + DySample | 920,237 | 2,662.9G | No (>48ch) | No (>16 tex)* | Yes |
| `2x_EdgeSPAN_Ultra_*_v1` | 2x SR | Mid/High GPU | 32ch+48ch Pyramid + DySample | 263,717 | 609.9G | Yes | Yes | Yes |
| `2x_EdgeSPAN_High_*_v1` | 2x SR | Mid GPU | 32ch+32ch Pyramid + DySample | 133,413 | 393.4G | Yes | Yes | Yes |
| `2x_EdgeSPAN_Balanced_*_v1` | 2x SR | Entry GPU / Laptop | 24ch Full-Res RepConv | 24,296 | 99.9G | Yes | Yes | Yes |
| `2x_EdgeSPAN_Lite_*_v1` | 2x SR | Weak iGPU / Handheld | 16ch Plain3x3 (Ultra-Light) | 4,869 | 20.0G | Yes | Yes | Yes |
| `2x_EdgeSPAN_Nano_*_v1` | 2x SR | Legacy iGPU / Low-Power | 12ch Ultra-Cool | 1,865 | 7.6G | Yes | Yes | Yes |
| `1x_EdgeSPAN_RestoreHigh_*_v1` | 1x Restore | Mid/High GPU | 32ch Pyramid RepConv | 185,573 | 430.2G | Yes | Yes | Yes |
| `1x_EdgeSPAN_RestoreBalanced_*_v1` | 1x Restore | Entry GPU / Laptop | 24ch Full-Res RepConv | 23,829 | 97.9G | Yes | Yes | Yes |
| `1x_EdgeSPAN_RestoreLite_*_v1` | 1x Restore | Weak iGPU / Handheld | 16ch Plain3x3 (Ultra-Light) | 2,626 | 10.7G | Yes | Yes | Yes |
| `1x_EdgeSPAN_RestoreNano_*_v1` | 1x Restore | Legacy iGPU / Low-Power | 12ch Ultra-Cool | 1,442 | 5.9G | Yes | Yes | Yes |

*(Note: All 20 models are released in desktop `ONNX opset 16` and 18 working `mpv GLSL` shaders under `CC-BY-NC-4.0`. Pre-optimized Android NNAPI FP16 packages, the `3-Teacher MTKD` training pipeline, and the upcoming `EdgeSPAN v2` generation remain proprietary to PAI Studio.)*

---

## 3. WebGL 2 Engine (`PAI_EdgeSPAN_v1.0.0_3DCG_WebGL2_Kit`)

Validated on real-world **RPG Maker MZ / NW.js** titles across **25 monitor, DPI (100%–225%), and aspect-ratio test cases**:

- **Pure WebGL 2 (Zero WebGPU):** Runs natively on ANGLE D3D11 with immutable `gl.texStorage2D` (`RGBA16F`), Pre-baked FBOs, Uniform Buffer Objects (UBOs), and 4-MRT draw buffers.
- **Deterministic Frame Pacing:** No static-frame skipping or artificial FPS caps.
- **Adaptive Present Stage (`ResizeObserver` + `devicePixelContentBoxSize`):**
  - **2K (1440p) display:** `1:1` direct neural output (zero extra filter).
  - **4K (2160p) display:** Single-pass **AMD FSR 1.0 EASU** (12-tap edge-adaptive upsampling with anti-ringing clamp).
  - **1080p (FHD) display:** **Rotated-Grid 4x SSAA** downsampler for shimmer-free edges.
- **NW.js Windows Important Note:** Keep default ANGLE D3D11 in `package.json`. Do **not** combine `--use-angle=vulkan` with `--enable-zero-copy` on Windows NW.js (causes blank white/black DirectComposition swapchain).

---

## 4. Real GPU Head-to-Head Benchmark (NVIDIA GeForce RTX 5070 Ti)

### 4.1 `mpv` GLSL (`--vo=gpu-next`) Head-to-Head — EdgeSPAN v1 vs. ArtCNN (RTX 5070 Ti)

| Model | 720p → 1440p (ms / FPS) | 1080p → 4K (ms / FPS) | Notes |
|---|---:|---:|---|
| **`2x_EdgeSPAN_Nano_v1`** | **0.49 ms / 2,028.4 FPS** | **1.26 ms / 796.5 FPS** | 2.39x faster than `ArtCNN_C4F16`, +0.87 dB |
| **`2x_EdgeSPAN_Lite_v1`** | **0.93 ms / 1,074.6 FPS** | **2.01 ms / 498.6 FPS** | 1.50x faster than `ArtCNN_C4F16`, +0.91 dB |
| **`2x_EdgeSPAN_Balanced_v1`** | **3.04 ms / 328.6 FPS** | **5.90 ms / 169.4 FPS** | 2.79x faster than `ArtCNN_C4F32`, +1.07 dB |
| **`2x_EdgeSPAN_High_v1`** | **4.08 ms / 245.2 FPS** | **9.36 ms / 106.9 FPS** | 1.76x faster than `ArtCNN_C4F32`, +1.24 dB |
| **`2x_EdgeSPAN_Ultra_v1`** | **4.09 ms / 244.3 FPS** | **9.49 ms / 105.3 FPS** | **1.73x faster than `ArtCNN_C4F32`, +1.46 dB, 6.4x less Halo** |
| **`1x_EdgeSPAN_RestoreNano_v1`** | — | **0.61 ms / 1,650.2 FPS** *(1080p)* | Ultra-light 1x restore |
| **`1x_EdgeSPAN_RestoreLite_v1`** | — | **0.96 ms / 1,042.6 FPS** *(1080p)* | 1x restore (>1,000 FPS) |
| **`1x_EdgeSPAN_RestoreBalanced_v1`** | — | **5.72 ms / 174.9 FPS** *(1080p)* | Desktop 1x restore |
| **`1x_EdgeSPAN_RestoreHigh_v1`** | — | **9.68 ms / 103.3 FPS** *(1080p)* | #1 `1x Real` PSNR (>100 FPS) |
| `ArtCNN_C4F16` *(Market)* | 1.03 ms / 973.0 FPS | 3.01 ms / 332.3 FPS | Official ArtCNN GLSL |
| `ArtCNN_C4F32` *(Market)* | 6.99 ms / 143.0 FPS | 16.45 ms / 60.8 FPS | Official ArtCNN GLSL |

### 4.2 Tensor Core GPU FP16 (`channels_last` NHWC + `torch.compile`) Head-to-Head (RTX 5070 Ti)

*Driver `621.47` | CUDA `13.0` | PyTorch `2.14.1+cu130` (`NHWC` + `torch.compile(mode="reduce-overhead")`). Switching from `NCHW` to `NHWC` Tensor Cores sped up `Ultra 720p` by **2.24x** (`36.13 ms → 16.11 ms`).*

| Model | 720p → 1440p (ms / FPS) | VRAM (720p) | 1080p → 4K (ms / FPS) | VRAM (1080p) |
|---|---:|---:|---:|---:|
| **`2x_EdgeSPAN_Nano_v1`** | **0.73 ms / 1,376.4 FPS** | 162 MB | **1.96 ms / 509.1 FPS** | 365 MB |
| **`2x_EdgeSPAN_Lite_v1`** | **0.84 ms / 1,188.1 FPS** | 125 MB | **2.33 ms / 430.1 FPS** | 282 MB |
| **`2x_EdgeSPAN_Balanced_v1`** | **3.90 ms / 256.4 FPS** | 223 MB | **9.06 ms / 110.4 FPS** | 502 MB |
| **`2x_EdgeSPAN_High_v1`** | **12.25 ms / 81.6 FPS** | 724 MB | **28.84 ms / 34.7 FPS** | 1,626 MB |
| **`2x_EdgeSPAN_Ultra_v1`** | **16.11 ms / 62.1 FPS** | 724 MB | **38.54 ms / 25.9 FPS** | 1,626 MB |
| **`2x_EdgeSPAN_Max_v1`** | **37.38 ms / 26.7 FPS** | 1,399 MB | **87.01 ms / 11.5 FPS** | 3,147 MB |
| `2x_AnimeJaNai_HD_V3_Compact` *(Market)* | 20.46 ms / 48.9 FPS | 237 MB | 46.87 ms / 21.3 FPS | 531 MB |
| `2xLiveActionV1_SPAN` *(Market)* | 23.73 ms / 42.1 FPS | 625 MB | 51.15 ms / 19.6 FPS | 1,349 MB |

> *Note on `Max` (`64ch`) in `mpv`: Current v1 single-pass GLSL exceeds `libplacebo`'s 16-texture binding cap (`>16 tex`); use `Ultra` (**9.49 ms / 105.3 FPS at 4K**) in `mpv`, or run `Max` via Tensor Core FP16 (`37.38 ms / 26.7 FPS` at `720p→1440p`) / TensorRT.*

---

## 5. Complete 4-Track Scientific Benchmark (20 EdgeSPAN v1 vs. 22 Market Models)

*\*CPU Median (ms) is measured on identical CPU ONNX Runtime solely as an architecture-neutral relative complexity metric (e.g., `2x_EdgeSPAN_Max_Anime_v1` is **18.5x faster** than `AnimeSharpV4_RCAN` and `1x_EdgeSPAN_RestoreHigh_Real_v1` is **55.4x faster** than `1xDeJPG_OmniSR`).*

### 5.1 Track 1 — `2x Real` Super-Resolution
| Model Name | Origin | Fused Params | Avg PSNR (dB) | Avg SSIM | Avg ESR | Avg Halo ↓ | Q1 Clean PSNR | Q2 Stream PSNR | Q3 Heavy PSNR | CPU Median (ms)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic_2x (Baseline) | Baseline | 0 | 28.535 | 0.8280 | 0.923 | 0.0330 | 30.139 | 28.371 | 27.095 | 0.2 |
| **2x_EdgeSPAN_Nano_Real_v1** | EdgeSPAN | 1,865 | 28.927 | 0.8405 | 0.900 | 0.0410 | 30.638 | 28.781 | 27.361 | 4.1 |
| **2x_EdgeSPAN_Lite_Real_v1** | EdgeSPAN | 4,869 | 28.962 | 0.8415 | 0.896 | 0.0450 | 30.685 | 28.817 | 27.385 | 3.6 |
| **2x_EdgeSPAN_Balanced_Real_v1** | EdgeSPAN | 24,296 | 29.116 | 0.8452 | 0.899 | 0.0610 | 30.901 | 28.970 | 27.477 | 11.8 |
| **2x_EdgeSPAN_High_Real_v1** | EdgeSPAN | 133,413 | 29.281 | 0.8487 | 0.887 | 0.0650 | 31.124 | 29.145 | 27.573 | 45.3 |
| **2x_EdgeSPAN_Ultra_Real_v1** | EdgeSPAN | 263,717 | 29.506 | 0.8547 | 0.866 | 0.0540 | 31.330 | 29.351 | 27.837 | 50.5 |
| **2x_EdgeSPAN_Max_Real_v1** | EdgeSPAN | 920,237 | 29.937 | 0.8649 | 0.840 | 0.0400 | 31.797 | 29.724 | 28.289 | 131.4 |
| ArtCNN_C4F16 (Market) | Market | 12,342 | 28.055 | 0.8251 | 1.064 | 0.2970 | 29.917 | 27.706 | 26.541 | 3.1 |
| ArtCNN_C4F32 (Market) | Market | 47,718 | 28.044 | 0.8262 | 1.070 | 0.3480 | 29.953 | 27.642 | 26.538 | 6.8 |
| ArtCNN_R8F64 (Market) | Market | 926,150 | 27.988 | 0.8280 | 1.072 | 0.4380 | 29.828 | 27.632 | 26.504 | 98.9 |
| 2xNomosUni_span_multijpg (Market) | Market | 2,221,140 | 26.900 | 0.8433 | 0.939 | 0.2570 | 28.080 | 26.766 | 25.853 | 117.0 |
| 2xLiveActionV1_SPAN (Market) | Market | 2,221,140 | 28.260 | 0.8353 | 0.955 | 0.2420 | 29.349 | 28.242 | 27.189 | 117.2 |
| ArtCNN_R16F96 (Market) | Market | 4,073,382 | 28.027 | 0.8297 | 1.081 | 0.4970 | 29.853 | 27.686 | 26.543 | 420.5 |
| SwinIR-S_x2 (Market ViT) | Market | 910,152 | 25.235 | 0.7727 | 1.292 | 1.3890 | 25.506 | 25.234 | 24.964 | 1322.7 |
| SwinIR-M_x2 (Market ViT) | Market | 11,752,487 | 24.787 | 0.7571 | 1.322 | 1.4750 | 24.788 | 24.873 | 24.700 | 4482.5 |
| 2xNomosUni_esrgan_multijpg (Market) | Market | 16,703,171 | 28.235 | 0.8358 | 0.866 | 0.0930 | 29.801 | 28.081 | 26.823 | 751.7 |
| RealESRGAN_x2plus (Market) | Market | 16,703,171 | 26.864 | 0.7996 | 0.899 | 0.3220 | 27.382 | 26.986 | 26.225 | 762.9 |

#### Track 1 Per-Condition SSIM & Halo
| Model Name | Q1 Clean SSIM | Q2 Stream SSIM | Q3 Heavy SSIM | Q1 Clean Halo ↓ | Q2 Stream Halo ↓ | Q3 Heavy Halo ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Bicubic_2x (Baseline) | 0.8881 | 0.8223 | 0.7735 | 0.0150 | 0.0310 | 0.0540 |
| **2x_EdgeSPAN_Nano_Real_v1** | 0.8985 | 0.8369 | 0.7860 | 0.0150 | 0.0390 | 0.0700 |
| **2x_EdgeSPAN_Lite_Real_v1** | 0.8988 | 0.8380 | 0.7877 | 0.0170 | 0.0410 | 0.0760 |
| **2x_EdgeSPAN_Balanced_Real_v1** | 0.9020 | 0.8423 | 0.7912 | 0.0350 | 0.0590 | 0.0890 |
| **2x_EdgeSPAN_High_Real_v1** | 0.9036 | 0.8465 | 0.7960 | 0.0330 | 0.0580 | 0.1030 |
| **2x_EdgeSPAN_Ultra_Real_v1** | 0.9067 | 0.8516 | 0.8057 | 0.0280 | 0.0500 | 0.0850 |
| **2x_EdgeSPAN_Max_Real_v1** | 0.9162 | 0.8612 | 0.8172 | 0.0230 | 0.0430 | 0.0550 |
| ArtCNN_C4F16 (Market) | 0.8983 | 0.8133 | 0.7636 | 0.2770 | 0.3120 | 0.3010 |
| ArtCNN_C4F32 (Market) | 0.9010 | 0.8132 | 0.7643 | 0.3480 | 0.3680 | 0.3280 |
| ArtCNN_R8F64 (Market) | 0.9041 | 0.8160 | 0.7639 | 0.4920 | 0.4380 | 0.3850 |
| 2xNomosUni_span_multijpg (Market) | 0.8989 | 0.8386 | 0.7924 | 0.1970 | 0.2690 | 0.3060 |
| 2xLiveActionV1_SPAN (Market) | 0.8829 | 0.8357 | 0.7874 | 0.3400 | 0.2370 | 0.1480 |
| ArtCNN_R16F96 (Market) | 0.9062 | 0.8179 | 0.7651 | 0.6020 | 0.4970 | 0.3930 |
| SwinIR-S_x2 (Market ViT) | 0.8209 | 0.7656 | 0.7317 | 2.0040 | 1.2080 | 0.9560 |
| SwinIR-M_x2 (Market ViT) | 0.7919 | 0.7561 | 0.7234 | 2.1060 | 1.3060 | 1.0130 |
| 2xNomosUni_esrgan_multijpg (Market) | 0.8869 | 0.8350 | 0.7855 | 0.0720 | 0.0890 | 0.1170 |
| RealESRGAN_x2plus (Market) | 0.8212 | 0.8017 | 0.7759 | 0.3120 | 0.2950 | 0.3580 |

### 5.2 Track 2 — `2x Anime` Super-Resolution
| Model Name | Origin | Fused Params | Avg PSNR (dB) | Avg SSIM | Avg ESR | Avg Halo ↓ | Q1 Clean PSNR | Q2 Stream PSNR | Q3 Heavy PSNR | CPU Median (ms)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic_2x (Baseline) | Baseline | 0 | 24.799 | 0.7553 | 0.941 | 0.0430 | 26.084 | 24.696 | 23.616 | 0.3 |
| **2x_EdgeSPAN_Nano_Anime_v1** | EdgeSPAN | 1,865 | 25.719 | 0.7717 | 0.900 | 0.0710 | 27.223 | 25.656 | 24.279 | 4.2 |
| **2x_EdgeSPAN_Lite_Anime_v1** | EdgeSPAN | 4,869 | 25.886 | 0.7735 | 0.895 | 0.0880 | 27.451 | 25.826 | 24.381 | 4.7 |
| **2x_EdgeSPAN_Balanced_Anime_v1** | EdgeSPAN | 24,296 | 26.188 | 0.7758 | 0.912 | 0.1230 | 27.847 | 26.172 | 24.544 | 13.4 |
| **2x_EdgeSPAN_High_Anime_v1** | EdgeSPAN | 133,413 | 26.396 | 0.7777 | 0.896 | 0.1090 | 28.059 | 26.415 | 24.714 | 38.2 |
| **2x_EdgeSPAN_Ultra_Anime_v1** | EdgeSPAN | 263,717 | 26.586 | 0.7826 | 0.900 | 0.1110 | 28.426 | 26.526 | 24.805 | 45.2 |
| **2x_EdgeSPAN_Max_Anime_v1** | EdgeSPAN | 920,237 | 27.053 | 0.7882 | 0.889 | 0.0950 | 29.147 | 26.856 | 25.157 | 119.8 |
| ArtCNN_C4F16 (Market) | Market | 12,342 | 24.879 | 0.7522 | 1.097 | 0.3410 | 26.850 | 24.458 | 23.329 | 2.9 |
| AnimeJaNai_V3_SuperUltraCompact (Market) | Market | 45,156 | 24.666 | 0.7403 | 0.820 | 0.0350 | 25.429 | 24.708 | 23.862 | 17.9 |
| Ani4Kv2_G6i2_Compact (Market) | Market | 600,652 | 24.300 | 0.7026 | 0.659 | 0.0630 | 25.363 | 24.140 | 23.397 | 88.9 |
| AnimeJaNai_V3_UltraCompact (Market) | Market | 304,716 | 24.441 | 0.7452 | 0.958 | 0.0930 | 25.589 | 24.192 | 23.542 | 46.6 |
| AnimeJaNai_V3_Compact (Market) | Market | 600,652 | 24.226 | 0.7380 | 0.973 | 0.1340 | 25.065 | 23.995 | 23.619 | 86.3 |
| AnimeJaNai_V3Sharp1_Compact (Market) | Market | 600,652 | 23.728 | 0.7262 | 1.131 | 0.4750 | 24.846 | 23.488 | 22.850 | 84.5 |
| AnimeSharpV2_MoSR_Sharp (Market) | Market | 4,315,296 | 25.332 | 0.7444 | 0.759 | 0.0400 | 26.867 | 25.144 | 23.985 | 771.9 |
| AnimeSharpV4_Fast_RCAN_PU (Market) | Market | 15,597,539 | 26.766 | 0.7769 | 0.882 | 0.0580 | 28.874 | 26.460 | 24.965 | 640.5 |
| AnimeSharpV4_RCAN (Market) | Market | 15,444,643 | 26.776 | 0.7733 | 0.827 | 0.0560 | 28.309 | 26.746 | 25.273 | 2216.6 |

#### Track 2 Per-Condition SSIM & Halo
| Model Name | Q1 Clean SSIM | Q2 Stream SSIM | Q3 Heavy SSIM | Q1 Clean Halo ↓ | Q2 Stream Halo ↓ | Q3 Heavy Halo ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Bicubic_2x (Baseline) | 0.8151 | 0.7517 | 0.6992 | 0.0260 | 0.0450 | 0.0580 |
| **2x_EdgeSPAN_Nano_Anime_v1** | 0.8210 | 0.7733 | 0.7208 | 0.0530 | 0.0730 | 0.0860 |
| **2x_EdgeSPAN_Lite_Anime_v1** | 0.8212 | 0.7760 | 0.7233 | 0.0730 | 0.0900 | 0.1000 |
| **2x_EdgeSPAN_Balanced_Anime_v1** | 0.8198 | 0.7805 | 0.7270 | 0.1120 | 0.1250 | 0.1320 |
| **2x_EdgeSPAN_High_Anime_v1** | 0.8182 | 0.7824 | 0.7325 | 0.0990 | 0.1070 | 0.1210 |
| **2x_EdgeSPAN_Ultra_Anime_v1** | 0.8262 | 0.7856 | 0.7361 | 0.0970 | 0.1080 | 0.1280 |
| **2x_EdgeSPAN_Max_Anime_v1** | 0.8319 | 0.7895 | 0.7433 | 0.1000 | 0.0940 | 0.0900 |
| ArtCNN_C4F16 (Market) | 0.8268 | 0.7409 | 0.6890 | 0.3390 | 0.3720 | 0.3130 |
| AnimeJaNai_V3_SuperUltraCompact (Market) | 0.7735 | 0.7406 | 0.7069 | 0.0310 | 0.0290 | 0.0450 |
| Ani4Kv2_G6i2_Compact (Market) | 0.7304 | 0.7004 | 0.6771 | 0.0350 | 0.0910 | 0.0640 |
| AnimeJaNai_V3_UltraCompact (Market) | 0.7952 | 0.7389 | 0.7014 | 0.0540 | 0.1220 | 0.1020 |
| AnimeJaNai_V3_Compact (Market) | 0.7776 | 0.7309 | 0.7056 | 0.1330 | 0.1820 | 0.0870 |
| AnimeJaNai_V3Sharp1_Compact (Market) | 0.7735 | 0.7171 | 0.6879 | 0.4120 | 0.5350 | 0.4790 |
| AnimeSharpV2_MoSR_Sharp (Market) | 0.7921 | 0.7451 | 0.6959 | 0.0200 | 0.0490 | 0.0500 |
| AnimeSharpV4_Fast_RCAN_PU (Market) | 0.8197 | 0.7800 | 0.7309 | 0.0340 | 0.0630 | 0.0780 |
| AnimeSharpV4_RCAN (Market) | 0.8038 | 0.7789 | 0.7372 | 0.0620 | 0.0490 | 0.0580 |

### 5.3 Track 3 — `1x Real` Restoration
| Model Name | Origin | Fused Params | Avg PSNR (dB) | Avg SSIM | Avg ESR | Avg Halo ↓ | Q1 Mild Q85 PSNR | Q2 Stream Q55 PSNR | Q3 Heavy Q30 PSNR | CPU Median (ms)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Degraded_Input (Baseline) | Baseline | 0 | 33.896 | 0.9195 | 0.956 | 0.0490 | 38.099 | 32.392 | 31.198 | 0.1 |
| **1x_EdgeSPAN_RestoreNano_Real_v1** | EdgeSPAN | 1,442 | 34.382 | 0.9280 | 0.900 | 0.0230 | 38.318 | 32.695 | 32.133 | 6.3 |
| **1x_EdgeSPAN_RestoreLite_Real_v1** | EdgeSPAN | 2,626 | 34.513 | 0.9288 | 0.900 | 0.0210 | 38.446 | 32.823 | 32.271 | 7.4 |
| **1x_EdgeSPAN_RestoreBalanced_Real_v1** | EdgeSPAN | 23,829 | 34.673 | 0.9314 | 0.893 | 0.0180 | 38.321 | 33.109 | 32.589 | 39.2 |
| **1x_EdgeSPAN_RestoreHigh_Real_v1** | EdgeSPAN | 185,573 | 34.729 | 0.9323 | 0.895 | 0.0180 | 38.381 | 33.160 | 32.646 | 90.8 |
| 1x-WB-Denoise (Market) | Market | 150,275 | 28.882 | 0.9046 | 1.029 | 0.4590 | 29.575 | 28.931 | 28.140 | 94.5 |
| 1xDeJPG_OmniSR (Market) | Market | 779,411 | 34.468 | 0.9211 | 0.942 | 0.0430 | 38.678 | 32.966 | 31.759 | 5034.4 |
| 1x-ITF-SkinDiffDetail-Lite (Market) | Market | 5,002,659 | 31.000 | 0.8833 | 1.114 | 0.2660 | 32.683 | 31.282 | 29.036 | 3113.3 |
| 1xDeJPG_realplksr_otf (Market) | Market | 7,363,715 | 31.652 | 0.9112 | 1.013 | 0.2850 | 33.140 | 31.627 | 30.190 | 6256.9 |

#### Track 3 Per-Condition SSIM & Halo
| Model Name | Q1 Mild Q85 SSIM | Q2 Stream Q55 SSIM | Q3 Heavy Q30 SSIM | Q1 Mild Q85 Halo ↓ | Q2 Stream Q55 Halo ↓ | Q3 Heavy Q30 Halo ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Degraded_Input (Baseline) | 0.9633 | 0.9124 | 0.8829 | 0.0400 | 0.0050 | 0.1030 |
| **1x_EdgeSPAN_RestoreNano_Real_v1** | 0.9648 | 0.9165 | 0.9026 | 0.0120 | 0.0010 | 0.0550 |
| **1x_EdgeSPAN_RestoreLite_Real_v1** | 0.9648 | 0.9178 | 0.9039 | 0.0110 | 0.0010 | 0.0520 |
| **1x_EdgeSPAN_RestoreBalanced_Real_v1** | 0.9643 | 0.9211 | 0.9089 | 0.0100 | 0.0010 | 0.0430 |
| **1x_EdgeSPAN_RestoreHigh_Real_v1** | 0.9648 | 0.9219 | 0.9101 | 0.0110 | 0.0010 | 0.0430 |
| 1x-WB-Denoise (Market) | 0.9311 | 0.8977 | 0.8851 | 0.5670 | 0.2460 | 0.5630 |
| 1xDeJPG_OmniSR (Market) | 0.9633 | 0.9142 | 0.8859 | 0.0300 | 0.0030 | 0.0950 |
| 1x-ITF-SkinDiffDetail-Lite (Market) | 0.9228 | 0.8899 | 0.8372 | 0.3710 | 0.0630 | 0.3640 |
| 1xDeJPG_realplksr_otf (Market) | 0.9400 | 0.9113 | 0.8823 | 0.3750 | 0.1630 | 0.3170 |

### 5.4 Track 4 — `1x Anime` Restoration
| Model Name | Origin | Fused Params | Avg PSNR (dB) | Avg SSIM | Avg ESR | Avg Halo ↓ | Q1 Mild Q85 PSNR | Q2 Stream Q55 PSNR | Q3 Heavy Q30 PSNR | CPU Median (ms)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Degraded_Input (Baseline) | Baseline | 0 | 31.635 | 0.9264 | 0.963 | 0.0610 | 37.084 | 29.245 | 28.577 | 0.0 |
| **1x_EdgeSPAN_RestoreNano_Anime_v1** | EdgeSPAN | 1,442 | 31.583 | 0.9234 | 0.897 | 0.0250 | 35.602 | 29.489 | 29.657 | 8.1 |
| **1x_EdgeSPAN_RestoreLite_Anime_v1** | EdgeSPAN | 2,626 | 31.622 | 0.9221 | 0.896 | 0.0210 | 35.475 | 29.575 | 29.817 | 9.5 |
| **1x_EdgeSPAN_RestoreBalanced_Anime_v1** | EdgeSPAN | 23,829 | 31.874 | 0.9259 | 0.908 | 0.0220 | 35.437 | 29.921 | 30.265 | 45.9 |
| **1x_EdgeSPAN_RestoreHigh_Anime_v1** | EdgeSPAN | 185,573 | 32.102 | 0.9300 | 0.914 | 0.0220 | 35.885 | 30.054 | 30.368 | 96.7 |
| 1x-WB-Denoise (Market) | Market | 150,275 | 26.415 | 0.9083 | 1.072 | 0.4570 | 27.618 | 26.045 | 25.582 | 96.3 |
| 1xDeJPG_OmniSR (Market) | Market | 779,411 | 32.574 | 0.9323 | 0.945 | 0.0460 | 38.172 | 29.981 | 29.569 | 5027.3 |
| 1xDeJPG_realplksr_otf (Market) | Market | 7,363,715 | 28.234 | 0.9069 | 1.088 | 0.8310 | 30.673 | 27.345 | 26.685 | 6124.0 |

#### Track 4 Per-Condition SSIM & Halo
| Model Name | Q1 Mild Q85 SSIM | Q2 Stream Q55 SSIM | Q3 Heavy Q30 SSIM | Q1 Mild Q85 Halo ↓ | Q2 Stream Q55 Halo ↓ | Q3 Heavy Q30 Halo ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Degraded_Input (Baseline) | 0.9801 | 0.9059 | 0.8932 | 0.0510 | 0.0050 | 0.1280 |
| **1x_EdgeSPAN_RestoreNano_Anime_v1** | 0.9691 | 0.8934 | 0.9078 | 0.0210 | 0.0030 | 0.0520 |
| **1x_EdgeSPAN_RestoreLite_Anime_v1** | 0.9658 | 0.8921 | 0.9084 | 0.0160 | 0.0020 | 0.0460 |
| **1x_EdgeSPAN_RestoreBalanced_Anime_v1** | 0.9651 | 0.8974 | 0.9153 | 0.0190 | 0.0010 | 0.0450 |
| **1x_EdgeSPAN_RestoreHigh_Anime_v1** | 0.9701 | 0.9021 | 0.9178 | 0.0190 | 0.0010 | 0.0460 |
| 1x-WB-Denoise (Market) | 0.9519 | 0.8821 | 0.8909 | 0.5830 | 0.2420 | 0.5450 |
| 1xDeJPG_OmniSR (Market) | 0.9837 | 0.9086 | 0.9046 | 0.0410 | 0.0020 | 0.0950 |
| 1xDeJPG_realplksr_otf (Market) | 0.9540 | 0.8874 | 0.8794 | 0.7990 | 0.8470 | 0.8460 |

---

## 6. Known Limitations & EdgeSPAN v2 Roadmap

1. **`1x Anime` Series on Clean/Mild Sources (`Q1 Mild Q85`):** The entire `1x Anime` v1 series is designed specifically for compressed streams (`Q2 Stream Q55` / `Q3 Heavy Q30`) where it removes blocking and mosquito noise cleanly. On clean or lightly compressed sources (`Q1 Mild Q85`, `37.084 dB` baseline), all `1x Anime` models score slightly below the raw input (e.g., `35.602 dB` for `RestoreNano`, `35.475 dB` for `RestoreLite`, `36.322 dB` for `RestoreHigh`), so there is no need to enable `1x Anime` on already-clean sources; v2 adds clean-frame identity gating.
2. **Conservative Texture Hallucination (`ESR ~0.84–0.91`):** Intentional anti-ringing design for video/game temporal stability; v2 will add an optional bounded-halo `v2-Crisp` profile (`ESR ~0.97–1.02`, `Halo < 0.08`).
3. **`Max` (64ch) Runtime Ceiling:** Excluded from WebGL 2 (`>48ch` 4-MRT register limit) and currently exceeds `mpv`/`libplacebo`'s 16-texture-per-pass binding cap; recommended for ONNX Runtime / TensorRT until multi-pass GLSL splitting ships in v1.1/v2.
