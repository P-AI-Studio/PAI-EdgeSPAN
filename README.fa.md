[English](README.md) | **فارسی**

# PAI EdgeSPAN v1

خانواده ۲۰ مدلی شبکه‌های عصبی Real-Time برای افزایش وضوح (`2x`) و بازسازی فشرده‌سازی (`1x`) در **پخش ویدیو و بازی‌های دوبعدی/سه‌بعدی**؛ مهندسی‌شده برای حذف هاله لبه‌ها (Zero-Halo)، پایداری بین‌فریمی و سرعت **۱۰۰ تا ۸۲۰+ فریم بر ثانیه در 4K** روی `mpv` GLSL، `WebGL 2` و `ONNX Runtime / TensorRT`.

> **توضیح دامنه کاربرد:** EdgeSPAN v1 برای ویدیوهای زنده و بازی‌های Real-Time ساخته شده است؛ جایی که هاله لبه‌ها و لرزش بین‌فریمی تصویر را خراب می‌کنند. معیارهای عینی (`PSNR`، `SSIM`، `Halo`) بازسازی وفادار را بر ساخت بافت مصنوعی ترجیح می‌دهند؛ برای تولید بافت خیالی روی عکس‌های ثابت، مدل‌های سنگین GAN ابزار متفاوتی هستند.

## خلاصه بنچمارک ۴ ترک

ارزیابی‌شده در ۳ سطح تخریب (`Q1` تمیز/ملایم، `Q2` فشرده‌سازی استریم، `Q3` فشرده‌سازی سنگین + نویز). جداول کامل ۲۰ مدل: [مستندات فارسی](docs/PAI_EdgeSPAN_v1_Public_GitHub_Docs.fa.md) | [English Docs](docs/PAI_EdgeSPAN_v1_Public_GitHub_Docs.md).

| ترک | برترین مدل EdgeSPAN v1 | پارامتر | میانگین PSNR | میانگین SSIM | میانگین Halo ↓ | مدل مرجع بازار | پارامتر مرجع | PSNR مرجع | سرعت نسبی (CPU) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `2x Real` | `2x_EdgeSPAN_Max_Real_v1` | 920,237 | **29.937 dB** | **0.8649** | **0.0400** | `2xNomosUni_esrgan_multijpg` | 16,703,171 | 28.235 dB | **5.7x سریع‌تر** |
| `2x Anime` | `2x_EdgeSPAN_Max_Anime_v1` | 920,237 | **27.053 dB** | **0.7882** | 0.0950 | `AnimeSharpV4_RCAN` | 15,444,643 | 26.776 dB | **18.5x سریع‌تر** |
| `1x Real` | `1x_EdgeSPAN_RestoreHigh_Real_v1` | 185,573 | **34.729 dB** | **0.9323** | **0.0180** | `1xDeJPG_OmniSR` | 779,411 | 34.468 dB | **55.4x سریع‌تر** |
| `1x Anime` | `1x_EdgeSPAN_RestoreHigh_Anime_v1` | 185,573 | 32.102 dB | 0.9300 | **0.0220** | `1xDeJPG_OmniSR` | 779,411 | **32.574 dB** | **52.0x سریع‌تر** |

### مقایسه مستقیم `mpv` GLSL (`--vo=gpu-next`) — EdgeSPAN v1 در برابر ArtCNN (روی RTX 5070 Ti)

| مدل | 720p → 1440p (ms / FPS) | 1080p → 4K (ms / FPS) | نتیجه مقایسه |
|---|---:|---:|---|
| **`2x_EdgeSPAN_Nano_v1`** | **0.49 ms / 2,028.4 FPS** | **1.26 ms / 796.5 FPS** | ۲.۳۹ برابر سریع‌تر از `ArtCNN_C4F16` با +0.87 dB کیفیت بالاتر |
| **`2x_EdgeSPAN_Lite_v1`** | **0.93 ms / 1,074.6 FPS** | **2.01 ms / 498.6 FPS** | ۱.۵۰ برابر سریع‌تر از `ArtCNN_C4F16` با +0.91 dB کیفیت بالاتر |
| **`2x_EdgeSPAN_Balanced_v1`** | **3.04 ms / 328.6 FPS** | **5.90 ms / 169.4 FPS** | ۲.۷۹ برابر سریع‌تر از `ArtCNN_C4F32` با +1.07 dB کیفیت بالاتر |
| **`2x_EdgeSPAN_High_v1`** | **4.08 ms / 245.2 FPS** | **9.36 ms / 106.9 FPS** | ۱.۷۶ برابر سریع‌تر از `ArtCNN_C4F32` با +1.24 dB کیفیت بالاتر |
| **`2x_EdgeSPAN_Ultra_v1`** | **4.09 ms / 244.3 FPS** | **9.49 ms / 105.3 FPS** | **۱.۷۳ برابر سریع‌تر از `ArtCNN_C4F32` با +1.46 dB و ۶.۴ برابر Halo کمتر** |
| **`1x_EdgeSPAN_RestoreNano_v1`** | — | **0.61 ms / 1,650.2 FPS** *(1080p)* | بازسازی فوق‌سبک 1x |
| **`1x_EdgeSPAN_RestoreLite_v1`** | — | **0.96 ms / 1,042.6 FPS** *(1080p)* | بازسازی 1x بالای ۱۰۰۰ فریم |
| **`1x_EdgeSPAN_RestoreBalanced_v1`** | — | **5.72 ms / 174.9 FPS** *(1080p)* | بازسازی دسکتاپ 1x |
| **`1x_EdgeSPAN_RestoreHigh_v1`** | — | **9.68 ms / 103.3 FPS** *(1080p)* | رتبه ۱ `1x Real` (بالای ۱۰۰ فریم) |
| `ArtCNN_C4F16` *(بازار)* | 1.03 ms / 973.0 FPS | 3.01 ms / 332.3 FPS | شیدر رسمی ArtCNN |
| `ArtCNN_C4F32` *(بازار)* | 6.99 ms / 143.0 FPS | 16.45 ms / 60.8 FPS | شیدر رسمی ArtCNN |

### مقایسه مستقیم Tensor Core GPU FP16 (`channels_last` NHWC + `torch.compile`) روی RTX 5070 Ti

*درایور `621.47` | CUDA `13.0` | PyTorch `2.14.1+cu130` (`NHWC` + `torch.compile(mode="reduce-overhead")`). فعال‌سازی چیدمان `NHWC` به‌تنهایی سرعت `Ultra 720p` را **۲.۲۴ برابر** افزایش داد (`36.13 ms → 16.11 ms`).*

| مدل | 720p → 1440p (ms / FPS) | VRAM (720p) | 1080p → 4K (ms / FPS) | VRAM (1080p) |
|---|---:|---:|---:|---:|
| **`2x_EdgeSPAN_Nano_v1`** | **0.73 ms / 1,376.4 FPS** | 162 MB | **1.96 ms / 509.1 FPS** | 365 MB |
| **`2x_EdgeSPAN_Lite_v1`** | **0.84 ms / 1,188.1 FPS** | 125 MB | **2.33 ms / 430.1 FPS** | 282 MB |
| **`2x_EdgeSPAN_Balanced_v1`** | **3.90 ms / 256.4 FPS** | 223 MB | **9.06 ms / 110.4 FPS** | 502 MB |
| **`2x_EdgeSPAN_High_v1`** | **12.25 ms / 81.6 FPS** | 724 MB | **28.84 ms / 34.7 FPS** | 1,626 MB |
| **`2x_EdgeSPAN_Ultra_v1`** | **16.11 ms / 62.1 FPS** | 724 MB | **38.54 ms / 25.9 FPS** | 1,626 MB |
| **`2x_EdgeSPAN_Max_v1`** | **37.38 ms / 26.7 FPS** | 1,399 MB | **87.01 ms / 11.5 FPS** | 3,147 MB |
| `2x_AnimeJaNai_HD_V3_Compact` *(بازار)* | 20.46 ms / 48.9 FPS | 237 MB | 46.87 ms / 21.3 FPS | 531 MB |
| `2xLiveActionV1_SPAN` *(بازار)* | 23.73 ms / 42.1 FPS | 625 MB | 51.15 ms / 19.6 FPS | 1,349 MB |

## ساختار مخزن

- `mpv-shaders/` — ۱۸ شیدر آماده GLSL (`//!HOOK MAIN`) از `Nano` فوق‌سبک (`1.22 ms` در 4K — عالی برای لپ‌تاپ و iGPU) تا `Ultra` (`9.62 ms` در 4K).
- `rpgmaker-webgl2-kit/` — کد باز و خوانای موتور WebGL 2 خالص (`Balanced`، `High`، `Ultra`) و یکپارچه‌سازی RPG Maker MZ / NW.js.
- `docs/` — معماری فنی، محدودیت‌های خروجی و گزارش کامل بنچمارک ۴ ترک (انگلیسی و فارسی).

## شروع سریع

### `mpv`

فایل `.glsl` دلخواه را از `mpv-shaders/` در پوشه `shaders/` برنامه `mpv` کپی کنید و در `mpv.conf` اضافه نمایید:

```ini
vo=gpu-next
glsl-shaders="~~/shaders/2x_EdgeSPAN_Ultra_Real_v1.glsl"
```

*(برای لپ‌تاپ‌ها، گرافیک‌های مجتمع Intel/AMD یا Steam Deck از `2x_EdgeSPAN_Nano_*_v1.glsl` یا `2x_EdgeSPAN_Lite_*_v1.glsl` شروع کنید.)*

### RPG Maker MZ / NW.js (کیت WebGL 2 نسخه v1.0.0)

1. اسکریپت‌های پوشه `rpgmaker-webgl2-kit/` را در مسیر `js/plugins/` پروژه کپی کرده و در Plugin Manager فعال کنید.
2. در منوی Options بازی، گزینه `AI Upscaler` را بین `Off` → `Balanced` → `High` → `Ultra` تغییر دهید. خروجی به‌طور خودکار با `devicePixelContentBoxSize` تطبیق می‌یابد: `1:1` در `1440p`، شیدر تک‌پس **AMD FSR 1.0 EASU** در `4K` و **Rotated-Grid 4x SSAA** در `1080p`.
3. در ویندوز فلگ پیش‌فرض ANGLE D3D11 را در `package.json` نگه دارید و `--use-angle=vulkan` را با `--enable-zero-copy` ترکیب نکنید.

## موارد شناخته‌شده و نقشه راه (v1.1 / v2)

- **فلگ Vulkan در NW.js:** ترکیب `--use-angle=vulkan` با `--enable-zero-copy` در ویندوز باعث صفحه سفید/سیاه می‌شود؛ از ANGLE D3D11 پیش‌فرض استفاده کنید.
- **مدل `Max` (۶۴ کانال) در `mpv`:** نسخه تک‌پاسه فعلی بیش از ۱۶ بافت دارد و از سقف `libplacebo` عبور می‌کند؛ در `mpv` از `Ultra` (`9.62 ms` در 4K) استفاده کنید یا `Max` را با ONNX/TensorRT اجرا نمایید.
- **سری `1x Anime` روی سورس تمیز:** مخصوص استریم‌های فشرده (`Q2`/`Q3`) است و روی سورس‌های کاملاً تمیز نیازی به فعال کردن آن نیست.
- **نقشه راه v2:** تفکیک چندپاسه GLSL برای `Max` (`<=16 tex`)، پروفایل اختیاری `v2-Crisp` و بهبود `1x Anime` روی فریم‌های تمیز.

## لایسنس

- **کد (`rpgmaker-webgl2-kit/*.js`):** [MIT License](LICENSE-CODE).
- **وزن‌ها و شیدرها (`.onnx`، `.glsl`، وزن‌های FP16):** [CC-BY-NC-4.0](LICENSE) برای استفاده غیرتجاری.
- **مجوز تکمیلی بازی‌سازهای مستقل (فقط وزن‌های داخل کیت WebGL 2):** استفاده رایگان در بازی‌های مستقل تجاری با درآمد ناخالص سالانه زیر \$50,000 USD با ذکر نام **PAI Studio** در Credits. پلیرها، اپ‌های IPTV، آپ‌اسکیلرها، ابزارهای ویدیویی تجاری و استودیوهای بالاتر از این سقف نیازمند لایسنس تجاری جداگانه هستند.
