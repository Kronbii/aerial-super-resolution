# Phase 2 benchmark, real pairs: 0.5 m input to 0.4, 0.3, 0.2 and 0.1 m

`python -m satsr.finerun --data real --split val`, 2026-12-14T12:18:53Z, code 33f772e4d7, 660fbd6d9c+dirty, 7b040c77eb+dirty, 7b3eaaa307+dirty, ac459179b8+dirty.

**Data.** 6 tiles of 60 m from 1 satellite images in 1 events (texas_flood). Input: Maxar Open Data Program, 'visual' product (pan-sharpened RGB, 8-bit); only WorldView-2 and GeoEye-1, whose native resolution is 0.4-0.55 m, so the input is close to a true 0.5 m image, area-averaged to 0.5 m. Reference: NOAA Emergency Response Imagery (public domain), 15 cm or 7.5 cm, 8-bit RGB, area-averaged onto the input's grid at each target. A target is scored only where the aerial image is at least 1.3x finer than it.

**How it is measured.** Registration: the input is located in the aerial image (shrunk to 0.5 m) by normalised cross-correlation over +-25 m, refined to sub-pixel at 0.25 m; tiles whose correlation peak is under min_ncc are dropped. This depends only on the input and the aerial image, never on any method's output. Colour: each band of the reference is mapped onto the input's colours (quantile matching on the reference shrunk to 0.5 m, then the same mapping applied at every target), so methods are judged on detail, not on the two cameras' colour processing. Local alignment: the two images still disagree by metres in places (roofs lean differently from different view angles), so every measure is taken against the reference warped onto the input's local geometry: shifts found in 8 m patches (search +-4 m) between the bicubic enlargement of the input and the reference, then smoothed. The warp depends on the input and the reference only, never on a method's output. **PSNR, unaligned** is against the reference as cut. PSNR and SSIM: higher is better. LPIPS: lower is better. **Sharp.**: output edge strength over the reference's (1.00 is right, below is soft, above is over-sharpened). **Invented / Lost**: fine detail in the output with none near it in the reference, and the reverse, per 100 detail pixels of the reference (lower is better). **Consist.**: PSNR of the output taken back to 0.5 m against the input. **Gain**: PSNR difference to bicubic, averaged per satellite image first; the interval resamples satellite images, so it counts satellite images, not tiles, as independent.

**Caveats.** Days to weeks between the two images (debris, cars, vegetation, shadows from a different sun position); different viewing angles (tall objects lean differently). Both affect every method alike, so they lower absolute scores and widen intervals but do not favour a method.

None of these replaces looking at the images: see the review pack (AUDIT.md, part 3).

## 0.5 m → 0.4 m (x1.25), 6 tiles

| Method | Runs at | PSNR | PSNR, unaligned | SSIM | LPIPS ↓ | Sharp. | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by satellite image) | Satellite images better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 19.20 | 18.27 | 0.4661 | 0.3282 | 0.72 | 1.0 | 9.4 | 32.3 | +0.26 [+nan, +nan] | 1/1 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 19.02 | 18.06 | 0.4631 | 0.3962 | 0.70 | 0.7 | 11.8 | 38.9 | +0.07 [+nan, +nan] | 1/1 |
| SwinIR-M, classical (DF2K) | x2 | 18.99 | 18.02 | 0.4628 | 0.3992 | 0.71 | 0.7 | 13.2 | 40.2 | +0.04 [+nan, +nan] | 1/1 |
| DAT (DF2K) | x2 | 18.99 | 18.02 | 0.4628 | 0.3990 | 0.71 | 0.7 | 13.2 | 40.2 | +0.04 [+nan, +nan] | 1/1 |
| IMDN, DIV2K weights (off the shelf) | x2 | 18.99 | 18.02 | 0.4630 | 0.4001 | 0.70 | 0.7 | 13.5 | 40.2 | +0.04 [+nan, +nan] | 1/1 |
| HAT, ImageNet-pretrained | x2 | 18.99 | 18.02 | 0.4628 | 0.4003 | 0.71 | 0.7 | 13.3 | 40.2 | +0.04 [+nan, +nan] | 1/1 |
| HAT-L, ImageNet-pretrained | x2 | 18.98 | 18.02 | 0.4627 | 0.3997 | 0.71 | 0.7 | 13.3 | 40.2 | +0.04 [+nan, +nan] | 1/1 |
| Lanczos-4 (OpenCV) | target size | 18.96 | 18.00 | 0.4624 | 0.4077 | 0.72 | 0.7 | 13.0 | 41.0 | +0.02 [+nan, +nan] | 1/1 |
| Bicubic (OpenCV) | target size | 18.95 | 17.98 | 0.4624 | 0.4154 | 0.72 | 0.7 | 14.0 | 41.3 | - | - |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 18.94 | 17.97 | 0.4637 | 0.3806 | 0.72 | 0.8 | 11.1 | 41.1 | -0.00 [+nan, +nan] | 0/1 |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 18.93 | 17.97 | 0.4593 | 0.3799 | 0.73 | 0.8 | 9.4 | 42.1 | -0.02 [+nan, +nan] | 0/1 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 18.85 | 17.89 | 0.4606 | 0.3769 | 0.73 | 0.9 | 10.1 | 39.3 | -0.09 [+nan, +nan] | 0/1 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x2 | 18.82 | 17.86 | 0.4523 | 0.3620 | 0.78 | 1.0 | 5.7 | 45.3 | -0.13 [+nan, +nan] | 0/1 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 18.79 | 17.84 | 0.4513 | 0.3548 | 0.79 | 1.0 | 5.8 | 44.6 | -0.15 [+nan, +nan] | 0/1 |
| Real-ESRGAN x2plus / x4plus | x2 | 18.63 | 17.71 | 0.4534 | 0.3340 | 0.75 | 1.1 | 13.5 | 35.3 | -0.31 [+nan, +nan] | 0/1 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 18.61 | 17.65 | 0.4558 | 0.3420 | 0.82 | 1.2 | 13.8 | 39.8 | -0.34 [+nan, +nan] | 0/1 |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 18.52 | 17.58 | 0.4500 | 0.3344 | 0.86 | 1.3 | 10.9 | 39.9 | -0.42 [+nan, +nan] | 0/1 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 18.52 | 17.59 | 0.4412 | 0.3201 | 0.89 | 1.3 | 5.3 | 43.3 | -0.42 [+nan, +nan] | 0/1 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 18.51 | 17.56 | 0.4540 | 0.3475 | 0.84 | 1.2 | 13.9 | 38.9 | -0.44 [+nan, +nan] | 0/1 |

## 0.5 m → 0.3 m (x1.67), 6 tiles

| Method | Runs at | PSNR | PSNR, unaligned | SSIM | LPIPS ↓ | Sharp. | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by satellite image) | Satellite images better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 18.96 | 18.05 | 0.4434 | 0.4069 | 0.65 | 0.7 | 20.7 | 32.4 | +0.22 [+nan, +nan] | 1/1 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 18.79 | 17.86 | 0.4413 | 0.4874 | 0.62 | 0.4 | 29.3 | 39.3 | +0.05 [+nan, +nan] | 1/1 |
| SwinIR-M, classical (DF2K) | x2 | 18.76 | 17.82 | 0.4416 | 0.4976 | 0.62 | 0.4 | 33.3 | 40.7 | +0.02 [+nan, +nan] | 1/1 |
| IMDN, DIV2K weights (off the shelf) | x2 | 18.76 | 17.82 | 0.4416 | 0.4974 | 0.62 | 0.4 | 33.5 | 40.7 | +0.02 [+nan, +nan] | 1/1 |
| DAT (DF2K) | x2 | 18.76 | 17.82 | 0.4415 | 0.4965 | 0.62 | 0.4 | 32.9 | 40.7 | +0.02 [+nan, +nan] | 1/1 |
| HAT, ImageNet-pretrained | x2 | 18.76 | 17.82 | 0.4415 | 0.4974 | 0.62 | 0.4 | 33.4 | 40.7 | +0.02 [+nan, +nan] | 1/1 |
| HAT-L, ImageNet-pretrained | x2 | 18.76 | 17.82 | 0.4414 | 0.4955 | 0.62 | 0.4 | 32.6 | 40.7 | +0.02 [+nan, +nan] | 1/1 |
| Lanczos-4 (OpenCV) | target size | 18.76 | 17.82 | 0.4423 | 0.5158 | 0.62 | 0.4 | 36.7 | 40.8 | +0.02 [+nan, +nan] | 1/1 |
| Bicubic (OpenCV) | target size | 18.74 | 17.80 | 0.4424 | 0.5137 | 0.62 | 0.4 | 37.2 | 41.1 | - | - |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 18.73 | 17.79 | 0.4389 | 0.4875 | 0.64 | 0.5 | 28.5 | 42.1 | -0.02 [+nan, +nan] | 0/1 |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 18.72 | 17.78 | 0.4423 | 0.4508 | 0.64 | 0.5 | 23.1 | 41.7 | -0.02 [+nan, +nan] | 0/1 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 18.64 | 17.69 | 0.4382 | 0.4625 | 0.65 | 0.5 | 24.9 | 39.7 | -0.10 [+nan, +nan] | 0/1 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x2 | 18.60 | 17.67 | 0.4289 | 0.4629 | 0.71 | 0.6 | 17.2 | 46.6 | -0.14 [+nan, +nan] | 0/1 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 18.57 | 17.64 | 0.4277 | 0.4453 | 0.71 | 0.7 | 16.3 | 45.6 | -0.17 [+nan, +nan] | 0/1 |
| Real-ESRGAN x2plus / x4plus | x2 | 18.40 | 17.51 | 0.4305 | 0.4022 | 0.68 | 0.8 | 22.3 | 35.3 | -0.34 [+nan, +nan] | 0/1 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 18.39 | 17.45 | 0.4352 | 0.4284 | 0.73 | 0.8 | 28.1 | 39.7 | -0.36 [+nan, +nan] | 0/1 |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 18.30 | 17.37 | 0.4293 | 0.4224 | 0.77 | 1.0 | 24.5 | 39.7 | -0.45 [+nan, +nan] | 0/1 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 18.29 | 17.38 | 0.4172 | 0.4074 | 0.82 | 1.0 | 14.2 | 43.2 | -0.45 [+nan, +nan] | 0/1 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 18.29 | 17.36 | 0.4334 | 0.4347 | 0.76 | 0.9 | 27.5 | 38.7 | -0.45 [+nan, +nan] | 0/1 |

## 0.5 m → 0.2 m (x2.5), 6 tiles

| Method | Runs at | PSNR | PSNR, unaligned | SSIM | LPIPS ↓ | Sharp. | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by satellite image) | Satellite images better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 18.74 | 17.84 | 0.4301 | 0.4716 | 0.54 | 0.4 | 46.9 | 32.4 | +0.20 [+nan, +nan] | 1/1 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 18.57 | 17.67 | 0.4282 | 0.5779 | 0.50 | 0.1 | 65.6 | 40.0 | +0.03 [+nan, +nan] | 1/1 |
| Lanczos-4 (OpenCV) | target size | 18.56 | 17.64 | 0.4317 | 0.6429 | 0.49 | 0.1 | 79.6 | 41.4 | +0.02 [+nan, +nan] | 1/1 |
| IMDN, DIV2K weights (off the shelf) | x3 | 18.54 | 17.63 | 0.4294 | 0.6110 | 0.50 | 0.1 | 74.2 | 42.0 | +0.00 [+nan, +nan] | 1/1 |
| HAT-L, ImageNet-pretrained | x4 | 18.54 | 17.63 | 0.4293 | 0.6134 | 0.50 | 0.1 | 73.7 | 42.2 | +0.00 [+nan, +nan] | 1/1 |
| DAT (DF2K) | x4 | 18.54 | 17.63 | 0.4292 | 0.6125 | 0.50 | 0.1 | 73.6 | 42.2 | +0.00 [+nan, +nan] | 1/1 |
| Bicubic (OpenCV) | target size | 18.54 | 17.63 | 0.4317 | 0.6409 | 0.49 | 0.1 | 77.5 | 41.6 | - | - |
| HAT, ImageNet-pretrained | x4 | 18.54 | 17.62 | 0.4293 | 0.6125 | 0.50 | 0.1 | 73.7 | 42.2 | -0.00 [+nan, +nan] | 0/1 |
| SwinIR-M, classical (DF2K) | x4 | 18.54 | 17.62 | 0.4293 | 0.6113 | 0.50 | 0.1 | 73.7 | 42.2 | -0.00 [+nan, +nan] | 0/1 |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 18.53 | 17.61 | 0.4281 | 0.6108 | 0.51 | 0.1 | 72.1 | 42.8 | -0.01 [+nan, +nan] | 0/1 |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 18.50 | 17.58 | 0.4296 | 0.5161 | 0.52 | 0.3 | 48.9 | 42.8 | -0.04 [+nan, +nan] | 0/1 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 18.43 | 17.51 | 0.4256 | 0.5657 | 0.53 | 0.2 | 62.1 | 40.4 | -0.11 [+nan, +nan] | 0/1 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 18.36 | 17.45 | 0.4143 | 0.5552 | 0.60 | 0.3 | 49.7 | 47.9 | -0.18 [+nan, +nan] | 0/1 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x4 | 18.35 | 17.44 | 0.4120 | 0.5685 | 0.61 | 0.3 | 50.2 | 53.8 | -0.19 [+nan, +nan] | 0/1 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 18.18 | 17.26 | 0.4236 | 0.5303 | 0.60 | 0.6 | 57.7 | 39.5 | -0.36 [+nan, +nan] | 0/1 |
| Real-ESRGAN x2plus / x4plus | x4 | 18.14 | 17.26 | 0.4152 | 0.4520 | 0.58 | 0.8 | 37.2 | 34.1 | -0.40 [+nan, +nan] | 0/1 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 18.09 | 17.17 | 0.4218 | 0.5352 | 0.62 | 0.7 | 56.5 | 38.4 | -0.45 [+nan, +nan] | 0/1 |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 18.09 | 17.17 | 0.4186 | 0.5187 | 0.63 | 0.8 | 54.5 | 39.2 | -0.45 [+nan, +nan] | 0/1 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 18.08 | 17.18 | 0.4041 | 0.5180 | 0.69 | 0.7 | 42.1 | 42.4 | -0.46 [+nan, +nan] | 0/1 |

## Methods

| Method | Family | Native scales | Parameters | Time per tile (ms, 240 px input, all native runs) | Source |
|:---|:---|:---:|---:|---:|:---|
| Bicubic (OpenCV) | interpolation | any | - | - | - |
| Lanczos-4 (OpenCV) | interpolation | any | - | - | - |
| IMDN, DIV2K weights (off the shelf) | regression CNN | x2, x3, x4 | x2: 694,404, x3: 703,059 | 8 | https://github.com/Zheng222/IMDN (checkpoints/IMDN_x*.pth) |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | regression CNN | x2, x4, x10 | x2: 694,404, x4: 715,176 | 8 | satsr/train.py |
| IMDN, fine-tuned on real satellite pairs (this repo) | regression CNN | x4, x10 | x4: 715,176 | 4 | satsr/train.py |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | regression CNN | x4, x10 | x4: 715,176 | 4 | satsr/train.py |
| LIIF, RDN encoder (DIV2K, continuous scale) | regression CNN, continuous scale | any | 22,320,835 | - | https://github.com/yinboc/liif |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | regression CNN | x4 | x4: 715,176 | 5 | satsr/train2.py |
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | regression CNN | x4 | x4: 715,176 | 6 | satsr/train2.py |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | regression CNN | x4 | x4: 715,176 | 5 | satsr/train2.py |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | regression transformer | x4 | x4: 20,772,507 | 460 | satsr/train2.py |
| SwinIR-M, classical (DF2K) | regression transformer | x2, x4, x8 | x2: 11,752,487, x4: 11,900,199 | 461 | https://github.com/JingyunLiang/SwinIR (v0.0 release) |
| SwinIR-M, real-world degradations, PSNR loss | regression transformer | x4 | x4: 11,715,559 | 217 | https://github.com/JingyunLiang/SwinIR (v0.0 release) |
| HAT, ImageNet-pretrained | regression transformer | x2, x4 | x2: 20,624,795, x4: 20,772,507 | 1150 | https://github.com/XPixelGroup/HAT |
| HAT-L, ImageNet-pretrained | regression transformer | x2, x4 | x2: 40,698,863, x4: 40,846,575 | 2331 | https://github.com/XPixelGroup/HAT |
| DAT (DF2K) | regression transformer | x2, x4 | x2: 14,654,339, x4: 14,802,051 | 938 | https://github.com/zhengchen1999/DAT |
| Real-ESRNet x4plus (no GAN loss) | regression CNN | x4 | x4: 16,697,987 | 93 | https://github.com/xinntao/Real-ESRGAN |
| Real-ESRGAN x2plus / x4plus | GAN | x2, x4 | x2: 16,703,171, x4: 16,697,987 | 123 | https://github.com/xinntao/Real-ESRGAN |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | GAN | x4 | x4: 16,697,987 | 93 | https://github.com/Tencent/Real-SR |

Timing: NVIDIA GeForce RTX 5050 Laptop GPU, float32, one tile at a time, median over the tiles after the first.
