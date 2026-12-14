<div align="center">

![PAI EdgeSPAN v1 Banner](assets/banner_edgespan_v1.png)

**English** | [Persian (FA)](docs/fa/README.md) | [Full Technical Docs](docs/PAI_EdgeSPAN_v1_Public_GitHub_Docs.md)

[![HF Realistic](https://img.shields.io/badge/HF_Realistic-10_Models-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/P-AI-Studio/PAI-EdgeSPAN-v1-Realistic)
[![HF Anime](https://img.shields.io/badge/HF_Anime-10_Models-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/P-AI-Studio/PAI-EdgeSPAN-v1-Anime)
[![Realistic Demo](https://img.shields.io/badge/Live_Demo-Realistic-00B4D8?style=for-the-badge&logo=huggingface&logoColor=fff)](https://huggingface.co/spaces/P-AI-Studio/PAI-EdgeSPAN-v1-Realistic-Demo)
[![Anime Demo](https://img.shields.io/badge/Live_Demo-Anime-6366F1?style=for-the-badge&logo=huggingface&logoColor=fff)](https://huggingface.co/spaces/P-AI-Studio/PAI-EdgeSPAN-v1-Anime-Demo)
[![GitHub](https://img.shields.io/badge/GitHub-P--AI--Studio%2FPAI--EdgeSPAN-181717?style=for-the-badge&logo=github)](https://github.com/P-AI-Studio/PAI-EdgeSPAN)
[![Release](https://img.shields.io/badge/Release-v1.0.0-00B4D8?style=for-the-badge)](https://github.com/P-AI-Studio/PAI-EdgeSPAN/releases/tag/v1.0.0)
[![License](https://img.shields.io/badge/License-MIT_%2B_CC--BY--NC--4.0-purple?style=for-the-badge)](LICENSE)

</div>

# PAI EdgeSPAN v1

A 20-model family of real-time **2x Super-Resolution** and **1x Compression Restoration** networks for live video playback and 2D/3D games — engineered for anti-ringing clarity, temporal stability, and **105–796 FPS at 4K (`2x`) / 1,650 FPS at 1080p (`1x`)** across `mpv` GLSL, WebGL 2, and ONNX Runtime / TensorRT.

<div align="center">

![PAI EdgeSPAN v1 Live Split-Screen Demo](assets/demos/edgespan_v1_live_slider_demo.gif)

*Live split-screen preview: Bicubic 2x (Left) vs. EdgeSPAN Ultra v1 (Right)*

</div>

## Which Model Should I Pick?

| Hardware / Use Case | `2x` Upscale | `1x` Restore | 4K `mpv` (RTX 5070 Ti) |
| --- | --- | --- | ---: |
| **Max Quality (ONNX / TensorRT)** | `2x_EdgeSPAN_Max_*_v1` (`920K`) | `1x_EdgeSPAN_RestoreHigh_*_v1` (`185K`) | ONNX / TRT |
| **High-End GPU / Best `mpv` GLSL** | `2x_EdgeSPAN_Ultra_*_v1` (`263K`) | `1x_EdgeSPAN_RestoreHigh_*_v1` (`185K`) | **9.49 ms** (`105 FPS`) |
| **Mid-Range GPU / RPG Maker MZ** | `2x_EdgeSPAN_High_*_v1` (`133K`) | `1x_EdgeSPAN_RestoreBalanced_*_v1` (`24K`) | **9.36 ms** (`107 FPS`) |
| **Fast Desktop / 1440p 240Hz+** | `2x_EdgeSPAN_Balanced_*_v1` (`24K`) | `1x_EdgeSPAN_RestoreBalanced_*_v1` (`24K`) | **5.90 ms** (`169 FPS`) |
| **Laptops / iGPU / Steam Deck** | `2x_EdgeSPAN_Lite_*_v1` / `Nano` (`1.8K–4.8K`) | `1x_EdgeSPAN_RestoreLite_*_v1` / `Nano` | **1.26–2.01 ms** (`498–796 FPS`) |

![PAI EdgeSPAN v1 Pareto Quality vs Size](assets/charts/edgespan_v1_pareto_quality_vs_speed.png)

## Part 1: Realistic Series (`2x Real` & `1x Real Restore`)

### `2x Real` Super-Resolution — All 6 Models (200% Zoom)

> **#1** `2x_EdgeSPAN_Max_Real_v1`: **29.937 dB** PSNR · **0.8649** SSIM · **0.0400** Halo &nbsp;|&nbsp; **#2** `Ultra`: **29.506 dB** · **9.49 ms @4K** (`6.4x` less Halo than `ArtCNN_C4F32`)

![All 6 EdgeSPAN 2x Real Models Side-by-Side](assets/comparisons/01_All_Models_2x_Real.png)

<details>
<summary><b>View 2x Real Rival Comparisons & Full 13-Model Benchmark Table</b></summary>
<br>

![2x Real Max vs NomosUni ESRGAN](assets/comparisons/rival_01_Compare_2x_Real_Max_vs_NomosUniESRGAN.png)
![2x Real Ultra vs LiveActionV1 SPAN](assets/comparisons/rival_02_Compare_2x_Real_Ultra_vs_LiveActionSPAN.png)

| Rank | Model Name | Params | Avg PSNR ↑ | Avg SSIM ↑ | Avg Halo ↓ | CPU Median (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **#1** | **`2x_EdgeSPAN_Max_Real_v1`** | 920,237 | **29.937 dB** | **0.8649** | **0.0400** | 131.4 |
| **#2** | **`2x_EdgeSPAN_Ultra_Real_v1`** | 263,717 | **29.506 dB** | **0.8547** | 0.0540 | 50.5 |
| **#3** | **`2x_EdgeSPAN_High_Real_v1`** | 133,413 | **29.281 dB** | **0.8487** | 0.0650 | 45.3 |
| **#4** | **`2x_EdgeSPAN_Balanced_Real_v1`** | 24,296 | **29.116 dB** | **0.8452** | 0.0610 | 11.8 |
| **#5** | **`2x_EdgeSPAN_Lite_Real_v1`** | 4,869 | **28.962 dB** | **0.8415** | 0.0450 | 3.6 |
| **#6** | **`2x_EdgeSPAN_Nano_Real_v1`** | 1,865 | **28.927 dB** | **0.8405** | 0.0410 | 4.1 |
| 7 | `Bicubic_2x` *(Baseline)* | 0 | 28.535 dB | 0.8280 | 0.0330 | 0.2 |
| 8 | `2xLiveActionV1_SPAN` *(Market)* | 2,221,140 | 28.260 dB | 0.8353 | 0.2420 | 117.2 |
| 9 | `2xNomosUni_esrgan_multijpg` *(Market)* | 16,703,171 | 28.235 dB | 0.8358 | 0.0930 | 751.7 |
| 10 | `ArtCNN_C4F16` *(Market)* | 12,342 | 28.055 dB | 0.8251 | 0.2970 | 3.1 |
| 11 | `ArtCNN_C4F32` *(Market)* | 47,718 | 28.044 dB | 0.8262 | 0.3480 | 6.8 |
| 12 | `ArtCNN_R16F96` *(Market)* | 4,073,382 | 28.027 dB | 0.8297 | 0.4970 | 420.5 |
| 13 | `RealESRGAN_x2plus` *(Market)* | 16,703,171 | 26.864 dB | 0.7996 | 0.3220 | 762.9 |

</details>

### `1x Real` Compression Restoration — All 4 Models (200% Zoom)

> **#1** `1x_EdgeSPAN_RestoreHigh_Real_v1`: **34.729 dB** PSNR · **0.9323** SSIM · **0.0180** Halo · **9.68 ms @1080p** (`55x` faster CPU than `1xDeJPG_OmniSR`)

![All 4 EdgeSPAN 1x Real Restoration Models Side-by-Side](assets/comparisons/03_All_Models_1x_Real_Restore.png)

<details>
<summary><b>View 1x Real Rival Comparison & Full 7-Model Benchmark Table</b></summary>
<br>

![1x Real RestoreHigh vs OmniSR](assets/comparisons/rival_04_Compare_1x_Real_RestoreHigh_vs_OmniSR.png)

| Rank | Model Name | Params | Avg PSNR ↑ | Avg SSIM ↑ | Avg Halo ↓ | CPU Median (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **#1** | **`1x_EdgeSPAN_RestoreHigh_Real_v1`** | 185,573 | **34.729 dB** | **0.9323** | **0.0180** | 90.8 |
| **#2** | **`1x_EdgeSPAN_RestoreBalanced_Real_v1`** | 23,829 | **34.673 dB** | **0.9314** | **0.0180** | 39.2 |
| **#3** | **`1x_EdgeSPAN_RestoreLite_Real_v1`** | 2,626 | **34.513 dB** | **0.9288** | 0.0210 | 7.4 |
| 4 | `1xDeJPG_OmniSR` *(Market)* | 779,411 | 34.468 dB | 0.9211 | 0.0430 | 5,034.4 |
| **#5** | **`1x_EdgeSPAN_RestoreNano_Real_v1`** | 1,442 | **34.382 dB** | **0.9280** | 0.0230 | 6.3 |
| 6 | `Degraded_Input` *(Baseline)* | 0 | 33.896 dB | 0.9195 | 0.0490 | 0.1 |
| 7 | `1xDeJPG_realplksr_otf` *(Market)* | 7,363,715 | 31.652 dB | 0.9112 | 0.2850 | 6,256.9 |

</details>

## Part 2: Anime Series (`2x Anime` & `1x Anime Restore`)

### `2x Anime` Super-Resolution — All 6 Models (200% Zoom)

> **#1** `2x_EdgeSPAN_Max_Anime_v1`: **27.053 dB** PSNR · **0.7882** SSIM (`16.8x` smaller & `18.5x` faster CPU than `AnimeSharpV4_RCAN`)

![All 6 EdgeSPAN 2x Anime Models Side-by-Side](assets/comparisons/02_All_Models_2x_Anime.png)

<details>
<summary><b>View 2x Anime Rival Comparison & Full 12-Model Benchmark Table</b></summary>
<br>

![2x Anime Max vs AnimeSharpV4 RCAN](assets/comparisons/rival_03_Compare_2x_Anime_Max_vs_AnimeSharpV4.png)

| Rank | Model Name | Params | Avg PSNR ↑ | Avg SSIM ↑ | Avg Halo ↓ | CPU Median (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **#1** | **`2x_EdgeSPAN_Max_Anime_v1`** | 920,237 | **27.053 dB** | **0.7882** | 0.0950 | 119.8 |
| 2 | `AnimeSharpV4_RCAN` *(Market)* | 15,444,643 | 26.776 dB | 0.7733 | 0.0560 | 2,216.6 |
| 3 | `AnimeSharpV4_Fast_RCAN_PU` *(Market)* | 15,597,539 | 26.766 dB | 0.7769 | 0.0580 | 640.5 |
| **#4** | **`2x_EdgeSPAN_Ultra_Anime_v1`** | 263,717 | **26.586 dB** | **0.7826** | 0.1110 | 45.2 |
| **#5** | **`2x_EdgeSPAN_High_Anime_v1`** | 133,413 | **26.396 dB** | **0.7777** | 0.1090 | 38.2 |
| **#6** | **`2x_EdgeSPAN_Balanced_Anime_v1`** | 24,296 | **26.188 dB** | **0.7758** | 0.1230 | 13.4 |
| **#7** | **`2x_EdgeSPAN_Lite_Anime_v1`** | 4,869 | **25.886 dB** | **0.7735** | 0.0880 | 4.7 |
| **#8** | **`2x_EdgeSPAN_Nano_Anime_v1`** | 1,865 | **25.719 dB** | **0.7717** | 0.0710 | 4.2 |
| 9 | `AnimeSharpV2_MoSR_Sharp` *(Market)* | 4,315,296 | 25.332 dB | 0.7444 | 0.0400 | 771.9 |
| 10 | `ArtCNN_C4F16` *(Market)* | 12,342 | 24.879 dB | 0.7522 | 0.3410 | 2.9 |
| 11 | `AnimeJaNai_V3_SuperUltraCompact` *(Market)* | 45,156 | 24.666 dB | 0.7403 | 0.0350 | 17.9 |
| 12 | `AnimeJaNai_V3_Compact` *(Market)* | 600,652 | 24.226 dB | 0.7380 | 0.1340 | 86.3 |

</details>

### `1x Anime` Compression Restoration — All 4 Models (200% Zoom)

> `1x_EdgeSPAN_RestoreHigh_Anime_v1`: **32.102 dB** PSNR · **0.9300** SSIM · **0.0220** Halo (`2.1x` less Halo & `52x` faster CPU than `1xDeJPG_OmniSR`)

![All 4 EdgeSPAN 1x Anime Restoration Models Side-by-Side](assets/comparisons/04_All_Models_1x_Anime_Restore.png)

<details>
<summary><b>View 1x Anime Rival Comparison & Full 7-Model Benchmark Table</b></summary>
<br>

![1x Anime RestoreHigh vs OmniSR](assets/comparisons/rival_05_Compare_1x_Anime_RestoreHigh_vs_OmniSR.png)

| Rank | Model Name | Params | Avg PSNR ↑ | Avg SSIM ↑ | Avg Halo ↓ | CPU Median (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `1xDeJPG_OmniSR` *(Market)* | 779,411 | **32.574 dB** | **0.9323** | 0.0460 | 5,027.3 |
| **#2** | **`1x_EdgeSPAN_RestoreHigh_Anime_v1`** | 185,573 | **32.102 dB** | **0.9300** | **0.0220** | 96.7 |
| **#3** | **`1x_EdgeSPAN_RestoreBalanced_Anime_v1`** | 23,829 | **31.874 dB** | **0.9259** | **0.0220** | 45.9 |
| 4 | `Degraded_Input` *(Baseline)* | 0 | 31.635 dB | 0.9264 | 0.0610 | 0.0 |
| **#5** | **`1x_EdgeSPAN_RestoreLite_Anime_v1`** | 2,626 | 31.622 dB | 0.9221 | **0.0210** | 9.5 |
| **#6** | **`1x_EdgeSPAN_RestoreNano_Anime_v1`** | 1,442 | 31.583 dB | 0.9234 | 0.0250 | 8.1 |
| 7 | `1xDeJPG_realplksr_otf` *(Market)* | 7,363,715 | 28.234 dB | 0.9069 | 0.8310 | 6,124.0 |

</details>

## GPU Speed (`mpv` GLSL & TensorRT / ONNX)

Measured on **NVIDIA GeForce RTX 5070 Ti** (`mpv --vo=gpu-next`):

| Model | 720p → 1440p | 1080p → 4K | vs. ArtCNN |
| --- | ---: | ---: | --- |
| **`2x_EdgeSPAN_Nano_v1`** | **0.49 ms** (`2,028 FPS`) | **1.26 ms** (`796 FPS`) | **2.39x faster** than `ArtCNN_C4F16` |
| **`2x_EdgeSPAN_Lite_v1`** | **0.93 ms** (`1,075 FPS`) | **2.01 ms** (`499 FPS`) | **1.50x faster** than `ArtCNN_C4F16` |
| `ArtCNN_C4F16` *(Market)* | 1.03 ms (`973 FPS`) | 3.01 ms (`332 FPS`) | Official ArtCNN GLSL |
| **`2x_EdgeSPAN_Balanced_v1`** | **3.04 ms** (`329 FPS`) | **5.90 ms** (`169 FPS`) | **2.79x faster** than `ArtCNN_C4F32` |
| **`2x_EdgeSPAN_High_v1`** | **4.08 ms** (`245 FPS`) | **9.36 ms** (`107 FPS`) | **1.76x faster** than `ArtCNN_C4F32` |
| **`2x_EdgeSPAN_Ultra_v1`** | **4.09 ms** (`244 FPS`) | **9.49 ms** (`105 FPS`) | **1.73x faster** than `ArtCNN_C4F32` |
| `ArtCNN_C4F32` *(Market)* | 6.99 ms (`143 FPS`) | 16.45 ms (`61 FPS`) | Official ArtCNN GLSL |

<details>
<summary><b>View 1x Restoration Frametimes, Multi-GPU 60 FPS Tier Estimates & Tensor Core FP16 Benchmarks</b></summary>
<br>

#### `mpv` GLSL (`1x` Restoration at `1080p → 1080p`)

| Model | 1080p → 1080p (ms / FPS) | Notes |
| --- | ---: | --- |
| **`1x_EdgeSPAN_RestoreNano_v1`** | **0.61 ms / 1,650.2 FPS** | Ultra-light 1x restore |
| **`1x_EdgeSPAN_RestoreLite_v1`** | **0.96 ms / 1,042.6 FPS** | >1,000 FPS 1x restore |
| **`1x_EdgeSPAN_RestoreBalanced_v1`** | **5.72 ms / 174.9 FPS** | Desktop 1x restore |
| **`1x_EdgeSPAN_RestoreHigh_v1`** | **9.68 ms / 103.3 FPS** | #1 `1x Real` PSNR (>100 FPS) |

#### Estimated Multi-GPU 60 FPS Compatibility ([Submit your GPU benchmark](https://github.com/P-AI-Studio/PAI-EdgeSPAN/issues/new?template=gpu_benchmark.md))

| GPU Class | 720p → 1440p (60 FPS) | 1080p → 4K (60 FPS) | Recommended Default |
| --- | --- | --- | --- |
| **RTX 5070 Ti / 4080 / 4090 / RX 7900 XTX** | All (`Ultra` @ 244 FPS) | All (`Ultra` @ 105 FPS) | `Ultra` |
| **RTX 4060 / 3060 / RX 6600 XT / Arc A770** | `Ultra` / `High` | `Balanced` / `High` | `High` (`1440p`) / `Balanced` (`4K`) |
| **GTX 1660 / RTX 2060 / RX 6600** | `Balanced` / `High` | `Lite` / `Balanced` | `Balanced` |
| **Laptops / AMD 780M iGPU / Steam Deck / Apple Silicon** | `Lite` / `Nano` | `Nano` (`1.26 ms` on 5070 Ti) | `Nano` / `Lite` |

#### Tensor Core GPU FP16 (`channels_last` NHWC + `torch.compile`, CUDA 13.0)

| Model | 720p → 1440p (ms / FPS) | VRAM (720p) | 1080p → 4K (ms / FPS) | VRAM (1080p) |
| --- | ---: | ---: | ---: | ---: |
| **`2x_EdgeSPAN_Nano_v1`** | **0.73 ms / 1,376.4 FPS** | 162 MB | **1.96 ms / 509.1 FPS** | 365 MB |
| **`2x_EdgeSPAN_Lite_v1`** | **0.84 ms / 1,188.1 FPS** | 125 MB | **2.33 ms / 430.1 FPS** | 282 MB |
| **`2x_EdgeSPAN_Balanced_v1`** | **3.90 ms / 256.4 FPS** | 223 MB | **9.06 ms / 110.4 FPS** | 502 MB |
| **`2x_EdgeSPAN_High_v1`** | **12.25 ms / 81.6 FPS** | 724 MB | **28.84 ms / 34.7 FPS** | 1,626 MB |
| **`2x_EdgeSPAN_Ultra_v1`** | **16.11 ms / 62.1 FPS** | 724 MB | **38.54 ms / 25.9 FPS** | 1,626 MB |
| `2x_AnimeJaNai_HD_V3_Compact` *(Market)* | 20.46 ms / 48.9 FPS | 237 MB | 46.87 ms / 21.3 FPS | 531 MB |
| `2xLiveActionV1_SPAN` *(Market)* | 23.73 ms / 42.1 FPS | 625 MB | 51.15 ms / 19.6 FPS | 1,349 MB |
| **`2x_EdgeSPAN_Max_v1`** | **37.38 ms / 26.7 FPS** | 1,399 MB | **87.01 ms / 11.5 FPS** | 3,147 MB |

</details>

## Quick Start

### Python (`onnxruntime` + Hugging Face Hub)

```python
import cv2, numpy as np, onnxruntime as ort
from huggingface_hub import hf_hub_download

model_path = hf_hub_download("P-AI-Studio/PAI-EdgeSPAN-v1-Realistic", "onnx/2x-real/2x_EdgeSPAN_Ultra_Real_v1_op16.onnx")
sess = ort.InferenceSession(model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
img = cv2.cvtColor(cv2.imread("input.png"), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
out = sess.run(None, {sess.get_inputs()[0].name: np.transpose(img, (2, 0, 1))[None, ...]})[0][0]
cv2.imwrite("output_2x.png", cv2.cvtColor((np.clip(np.transpose(out, (1, 2, 0)), 0, 1) * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
```

### `mpv` GLSL & RPG Maker MZ (WebGL 2)

```ini
# mpv.conf (copy desired .glsl from mpv-shaders/ into mpv's shaders/ folder)
vo=gpu-next
glsl-shaders="~~/shaders/2x_EdgeSPAN_Ultra_Real_v1.glsl"
```

<details>
<summary><b>Optional `mpv` Hotkeys (`input.conf`), RPG Maker MZ WebGL 2 Setup & Known Issues</b></summary>
<br>

- **`mpv` `input.conf` live toggle:**
  ```ini
  CTRL+1 no-osd change-list glsl-shaders set "~~/shaders/2x_EdgeSPAN_Nano_Real_v1.glsl"; show-text "EdgeSPAN: Nano Real"
  CTRL+2 no-osd change-list glsl-shaders set "~~/shaders/2x_EdgeSPAN_Balanced_Real_v1.glsl"; show-text "EdgeSPAN: Balanced Real"
  CTRL+3 no-osd change-list glsl-shaders set "~~/shaders/2x_EdgeSPAN_Ultra_Real_v1.glsl"; show-text "EdgeSPAN: Ultra Real"
  CTRL+4 no-osd change-list glsl-shaders set "~~/shaders/2x_EdgeSPAN_Ultra_Anime_v1.glsl"; show-text "EdgeSPAN: Ultra Anime"
  CTRL+0 no-osd change-list glsl-shaders clr ""; show-text "EdgeSPAN: OFF"
  ```
- **RPG Maker MZ / NW.js (`rpgmaker-webgl2-kit/`):** Copy the 5 `.js` files into `js/plugins/`, enable the plugin, and keep default ANGLE D3D11 flags on Windows (do **not** combine `--use-angle=vulkan` + `--enable-zero-copy`).
- **Known limits:** `Max` (`64ch`) exceeds `mpv`/`libplacebo`'s 16-texture limit in single-pass GLSL (use `Ultra` in `mpv` or `Max` in ONNX/TRT; multi-pass `Max` GLSL is planned for `v2`). `1x Anime` targets compressed streams (`Q2`/`Q3`).

</details>

## License

- **Code (`rpgmaker-webgl2-kit/*.js`):** [MIT License](LICENSE-CODE).
- **Pretrained weights & shaders (`.onnx`, `.glsl`):** [CC-BY-NC-4.0](LICENSE) for non-commercial use.
- **Indie Game Grant (bundled WebGL 2 kit weights):** Free for commercial indie games under \$50,000 USD annual gross revenue with credit to **P.AI Studio**. Commercial players, IPTV apps, and studios above that threshold require a commercial license.
