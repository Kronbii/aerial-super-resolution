# Phase 2 benchmark, real pairs: 0.5 m input to 0.4, 0.3, 0.2 and 0.1 m

`python -m satsr.finerun --data real --split test`, 2026-12-22T14:46:24Z, code 33f772e4d7, 660fbd6d9c+dirty, 7b040c77eb+dirty, 9c80781158+dirty, ac459179b8+dirty.

**Data.** 65 tiles of 60 m from 17 satellite images in 2 events (helene, la_fires). Input: Maxar Open Data Program, 'visual' product (pan-sharpened RGB, 8-bit); only WorldView-2 and GeoEye-1, whose native resolution is 0.4-0.55 m, so the input is close to a true 0.5 m image, area-averaged to 0.5 m. Reference: NOAA Emergency Response Imagery (public domain), 15 cm or 7.5 cm, 8-bit RGB, area-averaged onto the input's grid at each target. A target is scored only where the aerial image is at least 1.3x finer than it.

**How it is measured.** Registration: the input is located in the aerial image (shrunk to 0.5 m) by normalised cross-correlation over +-25 m, refined to sub-pixel at 0.25 m; tiles whose correlation peak is under min_ncc are dropped. This depends only on the input and the aerial image, never on any method's output. Colour: each band of the reference is mapped onto the input's colours (quantile matching on the reference shrunk to 0.5 m, then the same mapping applied at every target), so methods are judged on detail, not on the two cameras' colour processing. Local alignment: the two images still disagree by metres in places (roofs lean differently from different view angles), so every measure is taken against the reference warped onto the input's local geometry: shifts found in 8 m patches (search +-4 m) between the bicubic enlargement of the input and the reference, then smoothed. The warp depends on the input and the reference only, never on a method's output. **PSNR, unaligned** is against the reference as cut. PSNR and SSIM: higher is better. LPIPS: lower is better. **Sharp.**: output edge strength over the reference's (1.00 is right, below is soft, above is over-sharpened). **True detail**, near / beyond: how well the fine detail matches the reference's, as a correlation per spatial frequency (1 the same, 0 unrelated), just below the input's sampling limit (0.3-0.5 cycles per input pixel) and just above it (0.5-0.8). A sharpening filter cannot raise it, so this is the measure of recovered detail. **Invented / Lost**: fine detail in the output with none near it in the reference, and the reverse, per 100 detail pixels of the reference (lower is better). These two respond to contrast: compare them with the sharpened-bicubic controls, which add no information. **Consist.**: PSNR of the output taken back to 0.5 m against the input. **Gain**: PSNR difference to bicubic, averaged per satellite image first; the interval is Student's t over satellite images, so it counts satellite images, not tiles, as independent.

**Caveats.** Days to weeks between the two images (debris, cars, vegetation, shadows from a different sun position); different viewing angles (tall objects lean differently). Both affect every method alike, so they lower absolute scores and widen intervals but do not favour a method.

None of these replaces looking at the images: see the review pack (AUDIT.md, part 3).

## 0.5 m → 0.4 m (x1.25), 65 tiles

| Method | Runs at | PSNR | PSNR, unaligned | SSIM | LPIPS ↓ | Sharp. | True detail, near | True detail, beyond | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by satellite image) | Satellite images better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 19.07 | 18.07 | 0.4687 | 0.3237 | 0.66 | 0.114 | 0.023 | 1.1 | 6.8 | 26.7 | +0.22 [+0.07, +0.37] | 13/17 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 18.88 | 17.77 | 0.4778 | 0.3435 | 0.81 | 0.103 | 0.008 | 1.4 | 4.5 | 36.5 | +0.06 [+0.05, +0.07] | 16/17 |
| SwinIR-M, classical (DF2K) | x2 | 18.86 | 17.75 | 0.4796 | 0.3522 | 0.81 | 0.105 | 0.015 | 1.3 | 5.4 | 37.0 | +0.05 [+0.04, +0.06] | 17/17 |
| DAT (DF2K) | x2 | 18.86 | 17.75 | 0.4796 | 0.3522 | 0.81 | 0.106 | 0.014 | 1.3 | 5.3 | 37.0 | +0.05 [+0.04, +0.06] | 17/17 |
| IMDN, DIV2K weights (off the shelf) | x2 | 18.86 | 17.75 | 0.4797 | 0.3527 | 0.81 | 0.106 | 0.016 | 1.3 | 5.5 | 37.0 | +0.05 [+0.04, +0.06] | 17/17 |
| HAT, ImageNet-pretrained | x2 | 18.86 | 17.75 | 0.4797 | 0.3532 | 0.81 | 0.106 | 0.014 | 1.3 | 5.4 | 37.0 | +0.05 [+0.04, +0.06] | 17/17 |
| HAT-L, ImageNet-pretrained | x2 | 18.86 | 17.75 | 0.4796 | 0.3527 | 0.81 | 0.106 | 0.015 | 1.3 | 5.3 | 37.1 | +0.05 [+0.04, +0.05] | 17/17 |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 18.84 | 17.72 | 0.4821 | 0.3586 | 0.82 | 0.112 | 0.016 | 1.3 | 5.6 | 37.0 | +0.03 [+0.02, +0.05] | 16/17 |
| Lanczos-4 (OpenCV) | target size | 18.83 | 17.72 | 0.4791 | 0.3662 | 0.82 | 0.104 | 0.007 | 1.3 | 5.3 | 37.7 | +0.02 [+0.02, +0.02] | 17/17 |
| Bicubic (OpenCV) | target size | 18.81 | 17.70 | 0.4794 | 0.3780 | 0.83 | 0.102 | 0.007 | 1.2 | 5.8 | 38.0 | - | - |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 18.77 | 17.66 | 0.4739 | 0.3304 | 0.85 | 0.105 | 0.012 | 1.7 | 3.7 | 39.0 | -0.05 [-0.06, -0.03] | 0/17 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 18.75 | 17.65 | 0.4761 | 0.3333 | 0.83 | 0.108 | 0.028 | 1.6 | 4.4 | 36.5 | -0.06 [-0.08, -0.03] | 0/17 |
| Bicubic + sharpening, mild (control) | target size | 18.66 | 17.55 | 0.4710 | 0.3529 | 0.89 | 0.102 | 0.007 | 1.7 | 2.7 | 41.3 | -0.16 [-0.18, -0.13] | 0/17 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x2 | 18.60 | 17.49 | 0.4638 | 0.3175 | 0.92 | 0.105 | 0.016 | 2.3 | 2.1 | 42.4 | -0.23 [-0.27, -0.18] | 0/17 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 18.57 | 17.47 | 0.4626 | 0.3129 | 0.92 | 0.108 | 0.021 | 2.4 | 2.3 | 42.3 | -0.25 [-0.30, -0.20] | 0/17 |
| Real-ESRGAN x2plus / x4plus | x2 | 18.53 | 17.46 | 0.4726 | 0.2840 | 0.83 | 0.114 | 0.014 | 1.4 | 7.9 | 32.5 | -0.30 [-0.37, -0.22] | 0/17 |
| Bicubic + sharpening, strong (control) | target size | 18.49 | 17.38 | 0.4608 | 0.3374 | 0.96 | 0.101 | 0.008 | 2.3 | 2.2 | 44.9 | -0.34 [-0.39, -0.29] | 0/17 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 18.41 | 17.30 | 0.4745 | 0.2909 | 0.94 | 0.119 | 0.024 | 1.6 | 8.0 | 37.6 | -0.42 [-0.50, -0.35] | 0/17 |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 18.37 | 17.26 | 0.4671 | 0.2890 | 0.96 | 0.119 | 0.029 | 2.2 | 6.0 | 38.3 | -0.45 [-0.50, -0.39] | 0/17 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 18.36 | 17.26 | 0.4597 | 0.2888 | 0.99 | 0.110 | 0.021 | 2.5 | 3.0 | 41.6 | -0.46 [-0.52, -0.39] | 0/17 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 18.34 | 17.23 | 0.4722 | 0.2998 | 0.95 | 0.118 | 0.026 | 1.8 | 8.4 | 37.1 | -0.48 [-0.55, -0.42] | 0/17 |

## 0.5 m → 0.3 m (x1.67), 65 tiles

| Method | Runs at | PSNR | PSNR, unaligned | SSIM | LPIPS ↓ | Sharp. | True detail, near | True detail, beyond | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by satellite image) | Satellite images better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 18.75 | 17.79 | 0.4393 | 0.3950 | 0.60 | 0.124 | 0.018 | 1.1 | 15.3 | 26.7 | +0.17 [+0.03, +0.31] | 12/17 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 18.57 | 17.51 | 0.4442 | 0.4441 | 0.74 | 0.111 | 0.005 | 1.3 | 11.9 | 36.9 | +0.03 [+0.01, +0.04] | 16/17 |
| Lanczos-4 (OpenCV) | target size | 18.56 | 17.49 | 0.4483 | 0.4862 | 0.73 | 0.113 | 0.005 | 0.9 | 17.0 | 37.6 | +0.02 [+0.02, +0.02] | 17/17 |
| SwinIR-M, classical (DF2K) | x2 | 18.56 | 17.50 | 0.4470 | 0.4603 | 0.73 | 0.115 | 0.006 | 1.1 | 14.9 | 37.5 | +0.02 [+0.01, +0.03] | 16/17 |
| DAT (DF2K) | x2 | 18.56 | 17.50 | 0.4469 | 0.4597 | 0.73 | 0.115 | 0.005 | 1.1 | 14.8 | 37.5 | +0.02 [+0.01, +0.03] | 16/17 |
| HAT, ImageNet-pretrained | x2 | 18.56 | 17.49 | 0.4470 | 0.4605 | 0.73 | 0.115 | 0.005 | 1.1 | 15.0 | 37.5 | +0.02 [+0.01, +0.03] | 16/17 |
| IMDN, DIV2K weights (off the shelf) | x2 | 18.56 | 17.49 | 0.4471 | 0.4591 | 0.73 | 0.116 | 0.008 | 1.1 | 15.2 | 37.5 | +0.02 [+0.01, +0.03] | 16/17 |
| HAT-L, ImageNet-pretrained | x2 | 18.56 | 17.49 | 0.4468 | 0.4589 | 0.73 | 0.115 | 0.005 | 1.1 | 14.7 | 37.6 | +0.02 [+0.01, +0.02] | 16/17 |
| Bicubic (OpenCV) | target size | 18.54 | 17.47 | 0.4486 | 0.4861 | 0.73 | 0.113 | 0.003 | 0.9 | 17.6 | 37.7 | - | - |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 18.54 | 17.46 | 0.4501 | 0.4338 | 0.74 | 0.124 | 0.014 | 1.2 | 12.1 | 37.4 | +0.00 [-0.01, +0.02] | 10/17 |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 18.50 | 17.44 | 0.4431 | 0.4466 | 0.76 | 0.115 | 0.010 | 1.4 | 12.2 | 38.9 | -0.04 [-0.06, -0.03] | 0/17 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 18.45 | 17.39 | 0.4422 | 0.4253 | 0.75 | 0.118 | 0.021 | 1.5 | 11.7 | 36.8 | -0.09 [-0.11, -0.06] | 0/17 |
| Bicubic + sharpening, mild (control) | target size | 18.37 | 17.30 | 0.4382 | 0.4487 | 0.81 | 0.112 | 0.004 | 1.6 | 10.8 | 41.6 | -0.17 [-0.20, -0.15] | 0/17 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x2 | 18.30 | 17.23 | 0.4290 | 0.4183 | 0.86 | 0.115 | 0.009 | 2.4 | 6.7 | 43.7 | -0.25 [-0.30, -0.21] | 0/17 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 18.27 | 17.20 | 0.4273 | 0.4019 | 0.87 | 0.117 | 0.018 | 2.6 | 6.7 | 43.4 | -0.28 [-0.34, -0.23] | 0/17 |
| Real-ESRGAN x2plus / x4plus | x2 | 18.23 | 17.20 | 0.4404 | 0.3470 | 0.78 | 0.128 | 0.008 | 1.8 | 13.4 | 32.6 | -0.33 [-0.40, -0.26] | 0/17 |
| Bicubic + sharpening, strong (control) | target size | 18.17 | 17.11 | 0.4249 | 0.4235 | 0.90 | 0.112 | 0.003 | 2.4 | 5.3 | 45.3 | -0.38 [-0.43, -0.33] | 0/17 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 18.11 | 17.04 | 0.4439 | 0.3739 | 0.86 | 0.134 | 0.024 | 1.9 | 16.1 | 37.8 | -0.45 [-0.52, -0.38] | 0/17 |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 18.06 | 16.99 | 0.4365 | 0.3693 | 0.89 | 0.135 | 0.025 | 2.5 | 14.0 | 38.4 | -0.48 [-0.53, -0.43] | 0/17 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 18.06 | 16.99 | 0.4266 | 0.3645 | 0.93 | 0.124 | 0.022 | 2.8 | 8.3 | 42.0 | -0.49 [-0.55, -0.43] | 0/17 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 18.04 | 16.97 | 0.4416 | 0.3829 | 0.87 | 0.134 | 0.025 | 2.1 | 16.7 | 37.2 | -0.51 [-0.57, -0.45] | 0/17 |

## 0.5 m → 0.2 m (x2.5), 65 tiles

| Method | Runs at | PSNR | PSNR, unaligned | SSIM | LPIPS ↓ | Sharp. | True detail, near | True detail, beyond | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by satellite image) | Satellite images better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 18.43 | 17.51 | 0.4220 | 0.4647 | 0.51 | 0.128 | 0.019 | 0.8 | 35.3 | 26.8 | +0.14 [+0.01, +0.27] | 12/17 |
| Lanczos-4 (OpenCV) | target size | 18.27 | 17.25 | 0.4278 | 0.6122 | 0.59 | 0.117 | 0.005 | 0.3 | 52.3 | 38.1 | +0.02 [+0.01, +0.02] | 17/17 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 18.26 | 17.24 | 0.4198 | 0.5452 | 0.63 | 0.116 | 0.004 | 0.7 | 34.2 | 37.7 | +0.00 [-0.02, +0.02] | 11/17 |
| Bicubic (OpenCV) | target size | 18.26 | 17.23 | 0.4281 | 0.6061 | 0.59 | 0.116 | 0.003 | 0.3 | 50.6 | 38.2 | - | - |
| IMDN, DIV2K weights (off the shelf) | x3 | 18.25 | 17.22 | 0.4242 | 0.5761 | 0.61 | 0.120 | 0.008 | 0.5 | 45.4 | 38.8 | -0.01 [-0.02, -0.00] | 5/17 |
| HAT, ImageNet-pretrained | x4 | 18.25 | 17.22 | 0.4240 | 0.5808 | 0.61 | 0.120 | 0.008 | 0.5 | 44.8 | 39.0 | -0.01 [-0.02, -0.00] | 3/17 |
| HAT-L, ImageNet-pretrained | x4 | 18.25 | 17.22 | 0.4240 | 0.5811 | 0.61 | 0.120 | 0.008 | 0.5 | 44.7 | 38.9 | -0.01 [-0.02, -0.00] | 4/17 |
| DAT (DF2K) | x4 | 18.24 | 17.22 | 0.4238 | 0.5792 | 0.61 | 0.120 | 0.008 | 0.5 | 44.8 | 39.0 | -0.01 [-0.02, -0.00] | 3/17 |
| SwinIR-M, classical (DF2K) | x4 | 18.24 | 17.21 | 0.4239 | 0.5771 | 0.61 | 0.120 | 0.007 | 0.5 | 44.8 | 39.0 | -0.02 [-0.02, -0.01] | 3/17 |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 18.23 | 17.20 | 0.4273 | 0.4896 | 0.61 | 0.128 | 0.016 | 0.8 | 28.8 | 38.3 | -0.02 [-0.04, -0.01] | 3/17 |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 18.22 | 17.19 | 0.4221 | 0.5793 | 0.63 | 0.119 | 0.007 | 0.6 | 42.5 | 39.6 | -0.04 [-0.05, -0.02] | 1/17 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 18.15 | 17.13 | 0.4184 | 0.5330 | 0.63 | 0.122 | 0.020 | 0.8 | 36.7 | 37.6 | -0.10 [-0.13, -0.08] | 0/17 |
| Bicubic + sharpening, mild (control) | target size | 18.10 | 17.07 | 0.4165 | 0.5614 | 0.67 | 0.116 | 0.004 | 0.8 | 33.0 | 42.5 | -0.16 [-0.18, -0.13] | 0/17 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 17.97 | 16.94 | 0.4013 | 0.5208 | 0.75 | 0.121 | 0.016 | 1.7 | 25.3 | 46.0 | -0.30 [-0.36, -0.24] | 0/17 |
| Bicubic + sharpening, strong (control) | target size | 17.91 | 16.88 | 0.4021 | 0.5324 | 0.76 | 0.116 | 0.004 | 1.5 | 20.1 | 46.2 | -0.35 [-0.40, -0.30] | 0/17 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x4 | 17.91 | 16.89 | 0.3973 | 0.5312 | 0.78 | 0.119 | 0.013 | 1.9 | 24.6 | 51.2 | -0.36 [-0.43, -0.29] | 0/17 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 17.82 | 16.78 | 0.4233 | 0.4751 | 0.72 | 0.135 | 0.022 | 1.8 | 36.6 | 37.8 | -0.45 [-0.52, -0.39] | 0/17 |
| Real-ESRGAN x2plus / x4plus | x4 | 17.77 | 16.79 | 0.4093 | 0.3937 | 0.70 | 0.135 | 0.016 | 2.7 | 20.8 | 31.6 | -0.51 [-0.59, -0.43] | 0/17 |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 17.76 | 16.72 | 0.4167 | 0.4624 | 0.74 | 0.139 | 0.025 | 2.3 | 35.2 | 38.3 | -0.49 [-0.55, -0.44] | 0/17 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 17.76 | 16.73 | 0.4041 | 0.4744 | 0.79 | 0.127 | 0.021 | 2.4 | 26.9 | 42.0 | -0.50 [-0.56, -0.44] | 0/17 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 17.75 | 16.71 | 0.4210 | 0.4797 | 0.73 | 0.136 | 0.024 | 1.9 | 37.7 | 37.1 | -0.51 [-0.57, -0.45] | 0/17 |

## 0.5 m → 0.1 m (x5), 36 tiles

| Method | Runs at | PSNR | PSNR, unaligned | SSIM | LPIPS ↓ | Sharp. | True detail, near | True detail, beyond | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by satellite image) | Satellite images better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 16.55 | 15.84 | 0.3749 | 0.5841 | 0.37 | 0.178 | 0.037 | 0.3 | 61.9 | 25.3 | +0.05 [-0.12, +0.21] | 6/12 |
| Lanczos-4 (OpenCV) | target size | 16.52 | 15.70 | 0.3825 | 0.7717 | 0.39 | 0.167 | 0.008 | 0.0 | 95.7 | 35.9 | +0.02 [+0.01, +0.02] | 12/12 |
| Bicubic (OpenCV) | target size | 16.50 | 15.68 | 0.3822 | 0.7714 | 0.39 | 0.166 | 0.003 | 0.0 | 94.1 | 36.0 | - | - |
| HAT, ImageNet-pretrained | x4 | 16.46 | 15.64 | 0.3766 | 0.7357 | 0.43 | 0.170 | 0.017 | 0.1 | 89.5 | 37.7 | -0.04 [-0.06, -0.02] | 1/12 |
| HAT-L, ImageNet-pretrained | x4 | 16.46 | 15.64 | 0.3765 | 0.7361 | 0.43 | 0.169 | 0.018 | 0.1 | 89.3 | 37.7 | -0.04 [-0.06, -0.02] | 1/12 |
| DAT (DF2K) | x4 | 16.46 | 15.64 | 0.3765 | 0.7328 | 0.43 | 0.170 | 0.017 | 0.1 | 89.2 | 37.7 | -0.04 [-0.06, -0.02] | 1/12 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 16.46 | 15.64 | 0.3652 | 0.6451 | 0.47 | 0.163 | 0.011 | 0.4 | 61.4 | 36.5 | -0.04 [-0.07, -0.01] | 3/12 |
| SwinIR-M, classical (DF2K) | x4 | 16.46 | 15.63 | 0.3766 | 0.7288 | 0.43 | 0.170 | 0.016 | 0.1 | 88.9 | 37.8 | -0.04 [-0.06, -0.02] | 1/12 |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 16.46 | 15.63 | 0.3770 | 0.7365 | 0.43 | 0.169 | 0.013 | 0.0 | 89.7 | 37.8 | -0.04 [-0.06, -0.02] | 1/12 |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 16.46 | 15.62 | 0.3792 | 0.6042 | 0.44 | 0.182 | 0.029 | 0.2 | 61.0 | 36.5 | -0.04 [-0.07, -0.02] | 0/12 |
| IMDN, DIV2K weights (off the shelf) | x4 | 16.46 | 15.63 | 0.3763 | 0.7241 | 0.43 | 0.169 | 0.017 | 0.1 | 88.6 | 37.8 | -0.04 [-0.06, -0.02] | 1/12 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 16.37 | 15.55 | 0.3694 | 0.6504 | 0.45 | 0.171 | 0.034 | 0.2 | 79.0 | 35.8 | -0.13 [-0.17, -0.09] | 0/12 |
| Bicubic + sharpening, mild (control) | target size | 16.35 | 15.51 | 0.3709 | 0.7316 | 0.46 | 0.166 | 0.003 | 0.1 | 81.0 | 40.8 | -0.15 [-0.18, -0.12] | 0/12 |
| Bicubic + sharpening, strong (control) | target size | 16.16 | 15.32 | 0.3566 | 0.7008 | 0.54 | 0.166 | 0.004 | 0.2 | 64.4 | 44.7 | -0.34 [-0.40, -0.27] | 0/12 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 16.14 | 15.31 | 0.3515 | 0.6393 | 0.55 | 0.172 | 0.030 | 0.5 | 66.0 | 46.7 | -0.36 [-0.45, -0.27] | 0/12 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x4 | 16.07 | 15.24 | 0.3471 | 0.6638 | 0.57 | 0.169 | 0.023 | 0.6 | 68.1 | 58.4 | -0.42 [-0.53, -0.32] | 0/12 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 15.98 | 15.13 | 0.3780 | 0.5977 | 0.51 | 0.193 | 0.041 | 1.0 | 68.2 | 35.7 | -0.52 [-0.60, -0.44] | 0/12 |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 15.97 | 15.11 | 0.3785 | 0.5955 | 0.50 | 0.195 | 0.047 | 1.4 | 65.9 | 36.6 | -0.53 [-0.62, -0.45] | 0/12 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 15.96 | 15.11 | 0.3660 | 0.6025 | 0.55 | 0.181 | 0.039 | 0.9 | 64.2 | 39.8 | -0.54 [-0.64, -0.45] | 0/12 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 15.94 | 15.09 | 0.3782 | 0.6062 | 0.50 | 0.192 | 0.041 | 1.1 | 69.5 | 35.1 | -0.56 [-0.65, -0.47] | 0/12 |
| Real-ESRGAN x2plus / x4plus | x4 | 15.85 | 15.06 | 0.3489 | 0.4664 | 0.61 | 0.192 | 0.038 | 3.4 | 32.2 | 30.5 | -0.65 [-0.75, -0.55] | 0/12 |

## Methods

| Method | Family | Native scales | Parameters | Time per tile (ms, 240 px input, all native runs) | Source |
|:---|:---|:---:|---:|---:|:---|
| Bicubic (OpenCV) | interpolation | any | - | - | - |
| Lanczos-4 (OpenCV) | interpolation | any | - | - | - |
| Bicubic + sharpening, mild (control) | interpolation | any | - | - | - |
| Bicubic + sharpening, strong (control) | interpolation | any | - | - | - |
| IMDN, DIV2K weights (off the shelf) | regression CNN | x2, x3, x4 | x2: 694,404, x3: 703,059, x4: 715,176 | 12 | https://github.com/Zheng222/IMDN (checkpoints/IMDN_x*.pth) |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | regression CNN | x2, x4, x10 | x2: 694,404, x4: 715,176 | 8 | satsr/train.py |
| IMDN, fine-tuned on real satellite pairs (this repo) | regression CNN | x4, x10 | x4: 715,176 | 4 | satsr/train.py |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | regression CNN | x4, x10 | x4: 715,176 | 4 | satsr/train.py |
| LIIF, RDN encoder (DIV2K, continuous scale) | regression CNN, continuous scale | any | 22,320,835 | - | https://github.com/yinboc/liif |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | regression CNN | x4 | x4: 715,176 | 4 | satsr/train2.py |
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | regression CNN | x4 | x4: 715,176 | 5 | satsr/train2.py |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | regression CNN | x4 | x4: 715,176 | 6 | satsr/train2.py |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | regression transformer | x4 | x4: 20,772,507 | 451 | satsr/train2.py |
| SwinIR-M, classical (DF2K) | regression transformer | x2, x4, x8 | x2: 11,752,487, x4: 11,900,199 | 455 | https://github.com/JingyunLiang/SwinIR (v0.0 release) |
| SwinIR-M, real-world degradations, PSNR loss | regression transformer | x4 | x4: 11,715,559 | 209 | https://github.com/JingyunLiang/SwinIR (v0.0 release) |
| HAT, ImageNet-pretrained | regression transformer | x2, x4 | x2: 20,624,795, x4: 20,772,507 | 1147 | https://github.com/XPixelGroup/HAT |
| HAT-L, ImageNet-pretrained | regression transformer | x2, x4 | x2: 40,698,863, x4: 40,846,575 | 2320 | https://github.com/XPixelGroup/HAT |
| DAT (DF2K) | regression transformer | x2, x4 | x2: 14,654,339, x4: 14,802,051 | 936 | https://github.com/zhengchen1999/DAT |
| Real-ESRNet x4plus (no GAN loss) | regression CNN | x4 | x4: 16,697,987 | 95 | https://github.com/xinntao/Real-ESRGAN |
| Real-ESRGAN x2plus / x4plus | GAN | x2, x4 | x2: 16,703,171, x4: 16,697,987 | 123 | https://github.com/xinntao/Real-ESRGAN |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | GAN | x4 | x4: 16,697,987 | 95 | https://github.com/Tencent/Real-SR |

Timing: NVIDIA GeForce RTX 5050 Laptop GPU, float32, one tile at a time, median over the tiles after the first.
