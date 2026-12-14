**English** | [فارسی](README.fa.md)

# PAI EdgeSPAN v1

A 20-model family of real-time neural super-resolution (`2x`) and compression restoration (`1x`) networks for **video playback and interactive 2D/3D games**, engineered for zero-halo fidelity, temporal stability, and **100–820+ FPS at 4K** in `mpv` GLSL, WebGL 2, and ONNX Runtime / TensorRT.

> **Scope note:** EdgeSPAN v1 targets live video and real-time games where edge halos and frame-to-frame shimmer hurt viewing quality. Objective metrics (`PSNR`, `SSIM`, `Halo`) naturally favor faithful reconstruction over synthetic texture hallucination; if you want invented micro-texture on still photos, heavyweight GANs remain a different tool for a different job.

## Highlights (4-Track Benchmark Summary)

Evaluated across 3 degradation levels (`Q1` clean/mild, `Q2` stream compression, `Q3` heavy compression + noise). Full 20-model tables & methodology: [English Docs](docs/PAI_EdgeSPAN_v1_Public_GitHub_Docs.md) | [مستندات فارسی](docs/PAI_EdgeSPAN_v1_Public_GitHub_Docs.fa.md).

| Track | Top EdgeSPAN v1 Model | Params | Avg PSNR | Avg SSIM | Avg Halo ↓ | Reference Market Model | Ref Params | Ref PSNR | Speedup (CPU) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `2x Real` | `2x_EdgeSPAN_Max_Real_v1` | 920,237 | **29.937 dB** | **0.8649** | **0.0400** | `2xNomosUni_esrgan_multijpg` | 16,703,171 | 28.235 dB | **5.7x faster** |
| `2x Anime` | `2x_EdgeSPAN_Max_Anime_v1` | 920,237 | **27.053 dB** | **0.7882** | 0.0950 | `AnimeSharpV4_RCAN` | 15,444,643 | 26.776 dB | **18.5x faster** |
| `1x Real` | `1x_EdgeSPAN_RestoreHigh_Real_v1` | 185,573 | **34.729 dB** | **0.9323** | **0.0180** | `1xDeJPG_OmniSR` | 779,411 | 34.468 dB | **55.4x faster** |
| `1x Anime` | `1x_EdgeSPAN_RestoreHigh_Anime_v1` | 185,573 | 32.102 dB | 0.9300 | **0.0220** | `1xDeJPG_OmniSR` | 779,411 | **32.574 dB** | **52.0x faster** |

### `mpv` GLSL (`--vo=gpu-next`) Head-to-Head — EdgeSPAN v1 vs. ArtCNN (RTX 5070 Ti)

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

### Tensor Core GPU FP16 (`channels_last` NHWC + `torch.compile`) Head-to-Head (RTX 5070 Ti)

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

## Repository Layout

- `mpv-shaders/` — 18 ready-to-use GLSL hooks (`//!HOOK MAIN`) from ultra-light `Nano` (`1.22 ms` at 4K — ideal for laptops/iGPUs) up to `Ultra` (`9.62 ms` at 4K).
- `rpgmaker-webgl2-kit/` — Readable source for the pure WebGL 2 upscaling engine (`Balanced`, `High`, `Ultra`) and RPG Maker MZ / NW.js integration.
- `docs/` — Technical architecture, export constraints, and full 4-track benchmark report (English & Persian).

## Quick Start

### `mpv`

Copy the desired `.glsl` shader from `mpv-shaders/` into your `mpv` `shaders/` directory and add it to `mpv.conf`:

```ini
vo=gpu-next
glsl-shaders="~~/shaders/2x_EdgeSPAN_Ultra_Real_v1.glsl"
```

*(For integrated GPUs / laptops / Steam Deck, start with `2x_EdgeSPAN_Nano_*_v1.glsl` or `2x_EdgeSPAN_Lite_*_v1.glsl`.)*

### RPG Maker MZ / NW.js (WebGL 2 Kit v1.0.0)

1. Copy the scripts from `rpgmaker-webgl2-kit/` into your project's `js/plugins/` folder and enable the plugin in Plugin Manager.
2. In the in-game Options menu, cycle `AI Upscaler` (`Off` → `Balanced` → `High` → `Ultra`). Output automatically adapts via `devicePixelContentBoxSize`: `1:1` at `1440p`, single-pass **AMD FSR 1.0 EASU** at `4K`, and **Rotated-Grid 4x SSAA** at `1080p`.
3. Keep default ANGLE D3D11 flags in `package.json` on Windows. Do **not** combine `--use-angle=vulkan` with `--enable-zero-copy` (causes a blank DirectComposition swapchain on NW.js).

## Known Issues & Roadmap (v1.1 / v2)

- **NW.js Vulkan flag:** Combining `--use-angle=vulkan` and `--enable-zero-copy` on Windows produces a blank window; use default ANGLE D3D11.
- **`Max` (`64ch`) in `mpv`:** Current v1 single-pass GLSL exceeds `libplacebo`'s 16-texture binding limit (`>16 tex`); use `Ultra` (`9.62 ms` at 4K) in `mpv` or run `Max` via ONNX/TensorRT.
- **`1x Anime` on clean sources:** Designed for compressed streams (`Q2`/`Q3`); no need to enable on clean Blu-ray sources.
- **v2 Roadmap (PAI Studio):** Multi-pass `Max` GLSL (`<=16 tex`), optional bounded-halo `v2-Crisp` profile, and clean-frame identity gating on `1x Anime`.

## License

- **Code (`rpgmaker-webgl2-kit/*.js`):** [MIT License](LICENSE-CODE).
- **Pretrained weights & shaders (`.onnx`, `.glsl`, embedded FP16 weights):** [CC-BY-NC-4.0](LICENSE) for non-commercial use.
- **Additional Indie Game Grant (bundled WebGL 2 kit weights only):** Free to bundle inside commercial indie games earning under \$50,000 USD in annual gross revenue with credit to **PAI Studio**. Commercial media players, IPTV apps, upscalers, video tools, and studios above that threshold require a separate commercial license.
