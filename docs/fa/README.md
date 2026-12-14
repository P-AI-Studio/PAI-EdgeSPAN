<div align="center">

![بنر PAI EdgeSPAN v1](../../assets/banner_edgespan_v1.png)

[English](../../README.md) | [Hugging Face (Realistic)](https://huggingface.co/P-AI-Studio/PAI-EdgeSPAN-v1-Realistic) | [Hugging Face (Anime)](https://huggingface.co/P-AI-Studio/PAI-EdgeSPAN-v1-Anime) | **فارسی**

</div>

# PAI EdgeSPAN v1

خانواده ۲۰ مدله شبکه‌های عصبی Real-Time برای افزایش وضوح (`2x`) و بازسازی فشرده‌سازی (`1x`) در **پخش ویدیو و بازی‌های دوبعدی/سه‌بعدی**؛ مهندسی‌شده برای حذف هاله لبه‌ها (Zero-Halo)، پایداری بین‌فریمی و سرعت **۱۰۵ تا ۷۹۶ فریم بر ثانیه در 4K (`2x`) و ۱٬۶۵۰ فریم بر ثانیه در 1080p (`1x`)** در `mpv` GLSL، `WebGL 2` و `ONNX Runtime / TensorRT`.

> **دامنه کاربرد:** EdgeSPAN v1 برای ویدیوی زنده و بازی‌های Real-Time ساخته شده است؛ جایی که هاله لبه‌ها و لرزش بین‌فریمی کیفیت را تخریب می‌کنند. برای تولید بافت خیالی روی عکس ثابت، مدل‌های سنگین GAN ابزار متفاوتی هستند.

## راهنمای انتخاب سریع مدل

| کاربرد / سخت‌افزار | مدل پیشنهادی `2x` | مدل پیشنهادی `1x` | زمان فریم 4K در `mpv` (RTX 5070 Ti) |
| --- | --- | --- | ---: |
| **حداکثر کیفیت (آفلاین / TensorRT / ONNX)** | `2x_EdgeSPAN_Max_*_v1` (`920K`) | `1x_EdgeSPAN_RestoreHigh_*_v1` (`185K`) | ONNX / TRT |
| **بهترین کیفیت Real-Time در `mpv`** | `2x_EdgeSPAN_Ultra_*_v1` (`263K`) | `1x_EdgeSPAN_RestoreHigh_*_v1` (`185K`) | **9.49 ms** (`105.3 FPS`) |
| **کارت گرافیک میان‌رده / کیت RPG Maker MZ** | `2x_EdgeSPAN_High_*_v1` (`133K`) | `1x_EdgeSPAN_RestoreBalanced_*_v1` (`23.8K`) | **9.36 ms** (`106.9 FPS`) |
| **دسکتاپ سریع و خنک / 1440p با نرخ بالا** | `2x_EdgeSPAN_Balanced_*_v1` (`24K`) | `1x_EdgeSPAN_RestoreBalanced_*_v1` (`23.8K`) | **5.90 ms** (`169.4 FPS`) |
| **لپ‌تاپ / گرافیک مجتمع (iGPU) / Steam Deck** | `2x_EdgeSPAN_Lite_*_v1` / `Nano` | `1x_EdgeSPAN_RestoreLite_*_v1` / `Nano` | **1.26–2.01 ms** (`498–796 FPS`) |

## نمودار کیفیت در برابر اندازه مدل (Pareto)

![نمودار پارتو PAI EdgeSPAN v1](../../assets/charts/edgespan_v1_pareto_quality_vs_speed.png)

## نتایج بنچمارک و مقایسه‌های تصویری (مرتب‌شده بر اساس کیفیت)

مستندات کامل فنی و جداول تمام شرایط تست (`Q1`، `Q2`، `Q3`): [مستندات کامل فارسی](PAI_EdgeSPAN_v1_Public_GitHub_Docs.md) | [English Docs](../PAI_EdgeSPAN_v1_Public_GitHub_Docs.md).

### ترک ۱: افزایش وضوح `2x Real` (مرتب‌شده بر اساس میانگین PSNR)

![مقایسه هر ۶ مدل 2x Real کنار هم](../../assets/comparisons/01_All_Models_2x_Real.png)

| رتبه | نام مدل | پارامتر | میانگین PSNR ↑ | میانگین SSIM ↑ | میانگین Halo ↓ | میانه CPU (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **#1** | **`2x_EdgeSPAN_Max_Real_v1`** | 920,237 | **29.937 dB** | **0.8649** | **0.0400** | 131.4 |
| **#2** | **`2x_EdgeSPAN_Ultra_Real_v1`** | 263,717 | **29.506 dB** | **0.8547** | 0.0540 | 50.5 |
| **#3** | **`2x_EdgeSPAN_High_Real_v1`** | 133,413 | **29.281 dB** | **0.8487** | 0.0650 | 45.3 |
| **#4** | **`2x_EdgeSPAN_Balanced_Real_v1`** | 24,296 | **29.116 dB** | **0.8452** | 0.0610 | 11.8 |
| **#5** | **`2x_EdgeSPAN_Lite_Real_v1`** | 4,869 | **28.962 dB** | **0.8415** | 0.0450 | 3.6 |
| **#6** | **`2x_EdgeSPAN_Nano_Real_v1`** | 1,865 | **28.927 dB** | **0.8405** | 0.0410 | 4.1 |
| 7 | `Bicubic_2x` *(پایه)* | 0 | 28.535 dB | 0.8280 | 0.0330 | 0.2 |
| 8 | `2xLiveActionV1_SPAN` *(بازار)* | 2,221,140 | 28.260 dB | 0.8353 | 0.2420 | 117.2 |
| 9 | `2xNomosUni_esrgan_multijpg` *(بازار)* | 16,703,171 | 28.235 dB | 0.8358 | 0.0930 | 751.7 |

### ترک ۲: افزایش وضوح `2x Anime` (مرتب‌شده بر اساس میانگین PSNR)

![مقایسه هر ۶ مدل 2x Anime کنار هم](../../assets/comparisons/02_All_Models_2x_Anime.png)

| رتبه | نام مدل | پارامتر | میانگین PSNR ↑ | میانگین SSIM ↑ | میانگین Halo ↓ | میانه CPU (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **#1** | **`2x_EdgeSPAN_Max_Anime_v1`** | 920,237 | **27.053 dB** | **0.7882** | 0.0950 | 119.8 |
| 2 | `AnimeSharpV4_RCAN` *(بازار)* | 15,444,643 | 26.776 dB | 0.7733 | 0.0560 | 2,216.6 |
| 3 | `AnimeSharpV4_Fast_RCAN_PU` *(بازار)* | 15,597,539 | 26.766 dB | 0.7769 | 0.0580 | 640.5 |
| **#4** | **`2x_EdgeSPAN_Ultra_Anime_v1`** | 263,717 | **26.586 dB** | **0.7826** | 0.1110 | 45.2 |
| **#5** | **`2x_EdgeSPAN_High_Anime_v1`** | 133,413 | **26.396 dB** | **0.7777** | 0.1090 | 38.2 |
| **#6** | **`2x_EdgeSPAN_Balanced_Anime_v1`** | 24,296 | **26.188 dB** | **0.7758** | 0.1230 | 13.4 |
| **#7** | **`2x_EdgeSPAN_Lite_Anime_v1`** | 4,869 | **25.886 dB** | **0.7735** | 0.0880 | 4.7 |
| **#8** | **`2x_EdgeSPAN_Nano_Anime_v1`** | 1,865 | **25.719 dB** | **0.7717** | 0.0710 | 4.2 |

### ترک ۳: بازسازی `1x Real` (مرتب‌شده بر اساس میانگین PSNR)

![مقایسه هر ۴ مدل 1x Real کنار هم](../../assets/comparisons/03_All_Models_1x_Real_Restore.png)

| رتبه | نام مدل | پارامتر | میانگین PSNR ↑ | میانگین SSIM ↑ | میانگین Halo ↓ | میانه CPU (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **#1** | **`1x_EdgeSPAN_RestoreHigh_Real_v1`** | 185,573 | **34.729 dB** | **0.9323** | **0.0180** | 90.8 |
| **#2** | **`1x_EdgeSPAN_RestoreBalanced_Real_v1`** | 23,829 | **34.673 dB** | **0.9314** | **0.0180** | 39.2 |
| **#3** | **`1x_EdgeSPAN_RestoreLite_Real_v1`** | 2,626 | **34.513 dB** | **0.9288** | 0.0210 | 7.4 |
| 4 | `1xDeJPG_OmniSR` *(بازار)* | 779,411 | 34.468 dB | 0.9211 | 0.0430 | 5,034.4 |
| **#5** | **`1x_EdgeSPAN_RestoreNano_Real_v1`** | 1,442 | **34.382 dB** | **0.9280** | 0.0230 | 6.3 |

### ترک ۴: بازسازی `1x Anime` (مرتب‌شده بر اساس میانگین PSNR)

![مقایسه هر ۴ مدل 1x Anime کنار هم](../../assets/comparisons/04_All_Models_1x_Anime_Restore.png)

| رتبه | نام مدل | پارامتر | میانگین PSNR ↑ | میانگین SSIM ↑ | میانگین Halo ↓ | میانه CPU (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `1xDeJPG_OmniSR` *(بازار)* | 779,411 | **32.574 dB** | **0.9323** | 0.0460 | 5,027.3 |
| **#2** | **`1x_EdgeSPAN_RestoreHigh_Anime_v1`** | 185,573 | **32.102 dB** | **0.9300** | **0.0220** | 96.7 |
| **#3** | **`1x_EdgeSPAN_RestoreBalanced_Anime_v1`** | 23,829 | **31.874 dB** | **0.9259** | **0.0220** | 45.9 |
| 4 | `Degraded_Input` *(ورودی خام)* | 0 | 31.635 dB | 0.9264 | 0.0610 | 0.0 |
| **#5** | **`1x_EdgeSPAN_RestoreLite_Anime_v1`** | 2,626 | 31.622 dB | 0.9221 | **0.0210** | 9.5 |
| **#6** | **`1x_EdgeSPAN_RestoreNano_Anime_v1`** | 1,442 | 31.583 dB | 0.9234 | 0.0250 | 8.1 |

## لایسنس

- **کد (`rpgmaker-webgl2-kit/*.js`):** [MIT License](../../LICENSE-CODE).
- **وزن‌ها و شیدرها (`.onnx`، `.glsl`، وزن‌های FP16):** [CC-BY-NC-4.0](../../LICENSE) برای استفاده غیرتجاری.
- **مجوز تکمیلی بازی‌سازهای مستقل (فقط وزن‌های داخل کیت WebGL 2):** استفاده رایگان در بازی‌های مستقل تجاری با درآمد ناخالص سالانه زیر $50,000 USD با ذکر نام **PAI Studio** در Credits.
