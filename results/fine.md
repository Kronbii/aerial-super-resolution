# Phase 2 benchmark: 0.5 m input to 0.4, 0.3, 0.2 and 0.1 m

`python -m satsr.finerun`, 2026-12-12T00:55:33Z. 31 tiles of 120 m from 8 places (antakya, douma, kahramanmaras, kanot, karakutuk, kotor, nahariya, rehovot), cut from OpenAerialMap drone and aerial mosaics (CC BY 4.0 (each item's own licence is recorded in the manifest)).

**How it is measured.** Ground truth is drone imagery at 0.05 m. The 0.5 m input and the reference at each target are that truth through the same sensor model (Gaussian PSF (sigma = 0.39 x scale HR px, total MTF 0.30 at LR Nyquist) then box average over each s x s block (cv2.INTER_AREA), uint8), so each reference is what that sensor would deliver at that pixel size. A method runs at its native x2 or x4, whichever is the smallest that reaches the target, and its output is resampled to the target grid: area average when shrinking, bicubic when enlarging. PSNR and SSIM: higher is better. LPIPS: lower is better. Gain is the mean per-tile PSNR difference to bicubic with its 95% confidence interval.

**Simulated inputs.** The 0.5 m inputs are simulated from drone imagery, not taken by a satellite; phase 1 showed that gains on simulated inputs can vanish on real ones, so these results rank methods and bound what is possible, and do not predict results on real 0.5 m imagery.

## 0.5 m → 0.4 m (x1.25)

| Method | Runs at | PSNR (dB) | SSIM | LPIPS ↓ | PSNR gain vs bicubic (95% CI) | Tiles better than bicubic |
|:---|:---:|---:|---:|---:|---:|---:|
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 40.41 | 0.9898 | 0.0053 | +4.23 ± 0.29 | 31/31 |
| HAT-L, ImageNet-pretrained | x2 | 38.52 | 0.9857 | 0.0155 | +2.33 ± 0.22 | 31/31 |
| HAT, ImageNet-pretrained | x2 | 38.48 | 0.9856 | 0.0156 | +2.30 ± 0.21 | 31/31 |
| DAT (DF2K) | x2 | 38.46 | 0.9855 | 0.0156 | +2.27 ± 0.21 | 31/31 |
| SwinIR-M, classical (DF2K) | x2 | 38.38 | 0.9853 | 0.0157 | +2.20 ± 0.20 | 31/31 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x2 | 38.29 | 0.9862 | 0.0097 | +2.10 ± 0.16 | 31/31 |
| IMDN, DIV2K weights (off the shelf) | x2 | 38.11 | 0.9844 | 0.0169 | +1.93 ± 0.18 | 31/31 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 37.55 | 0.9839 | 0.0114 | +1.37 ± 0.32 | 30/31 |
| Lanczos-4 (OpenCV) | target size | 36.98 | 0.9805 | 0.0439 | +0.79 ± 0.02 | 31/31 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 36.41 | 0.9793 | 0.0140 | +0.23 ± 0.28 | 19/31 |
| Bicubic (OpenCV) | target size | 36.18 | 0.9768 | 0.0672 | - | - |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 34.57 | 0.9739 | 0.0228 | -1.61 ± 0.19 | 0/31 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 33.69 | 0.9693 | 0.0322 | -2.50 ± 0.54 | 0/31 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 32.27 | 0.9611 | 0.0521 | -3.91 ± 0.50 | 0/31 |
| Real-ESRGAN x2plus / x4plus | x2 | 30.45 | 0.9242 | 0.0600 | -5.73 ± 0.39 | 0/31 |

## 0.5 m → 0.3 m (x1.67)

| Method | Runs at | PSNR (dB) | SSIM | LPIPS ↓ | PSNR gain vs bicubic (95% CI) | Tiles better than bicubic |
|:---|:---:|---:|---:|---:|---:|---:|
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x2 | 36.10 | 0.9711 | 0.0368 | +4.47 ± 0.32 | 31/31 |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 35.28 | 0.9654 | 0.0509 | +3.65 ± 0.25 | 31/31 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 35.10 | 0.9657 | 0.0373 | +3.47 ± 0.42 | 31/31 |
| HAT-L, ImageNet-pretrained | x2 | 33.93 | 0.9560 | 0.0781 | +2.30 ± 0.18 | 31/31 |
| HAT, ImageNet-pretrained | x2 | 33.90 | 0.9558 | 0.0783 | +2.27 ± 0.18 | 31/31 |
| DAT (DF2K) | x2 | 33.88 | 0.9555 | 0.0790 | +2.25 ± 0.17 | 31/31 |
| SwinIR-M, classical (DF2K) | x2 | 33.82 | 0.9550 | 0.0799 | +2.19 ± 0.17 | 31/31 |
| IMDN, DIV2K weights (off the shelf) | x2 | 33.58 | 0.9526 | 0.0868 | +1.95 ± 0.14 | 31/31 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 33.00 | 0.9486 | 0.0543 | +1.37 ± 0.21 | 31/31 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 32.45 | 0.9480 | 0.0656 | +0.82 ± 0.38 | 24/31 |
| Lanczos-4 (OpenCV) | target size | 32.03 | 0.9356 | 0.1697 | +0.40 ± 0.01 | 31/31 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 31.83 | 0.9421 | 0.0718 | +0.20 ± 0.14 | 24/31 |
| Bicubic (OpenCV) | target size | 31.63 | 0.9292 | 0.1634 | - | - |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 31.39 | 0.9387 | 0.0961 | -0.24 ± 0.43 | 15/31 |
| Real-ESRGAN x2plus / x4plus | x2 | 28.81 | 0.8719 | 0.1207 | -2.82 ± 0.29 | 0/31 |

## 0.5 m → 0.2 m (x2.5)

| Method | Runs at | PSNR (dB) | SSIM | LPIPS ↓ | PSNR gain vs bicubic (95% CI) | Tiles better than bicubic |
|:---|:---:|---:|---:|---:|---:|---:|
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x4 | 31.97 | 0.9182 | 0.1291 | +3.81 ± 0.33 | 31/31 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 31.24 | 0.9049 | 0.1606 | +3.08 ± 0.36 | 31/31 |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 30.56 | 0.8903 | 0.1920 | +2.40 ± 0.18 | 31/31 |
| HAT-L, ImageNet-pretrained | x4 | 30.37 | 0.8874 | 0.1958 | +2.21 ± 0.19 | 31/31 |
| HAT, ImageNet-pretrained | x4 | 30.34 | 0.8867 | 0.1964 | +2.18 ± 0.18 | 31/31 |
| DAT (DF2K) | x4 | 30.32 | 0.8865 | 0.1979 | +2.17 ± 0.18 | 31/31 |
| SwinIR-M, classical (DF2K) | x4 | 30.29 | 0.8856 | 0.1991 | +2.13 ± 0.17 | 31/31 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 29.97 | 0.8837 | 0.1855 | +1.81 ± 0.23 | 31/31 |
| IMDN, DIV2K weights (off the shelf) | x3 | 29.90 | 0.8768 | 0.2152 | +1.74 ± 0.12 | 31/31 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 29.55 | 0.8721 | 0.1569 | +1.40 ± 0.15 | 31/31 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 29.34 | 0.8730 | 0.2177 | +1.19 ± 0.31 | 29/31 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 28.88 | 0.8652 | 0.1991 | +0.72 ± 0.11 | 31/31 |
| Lanczos-4 (OpenCV) | target size | 28.39 | 0.8374 | 0.3187 | +0.23 ± 0.01 | 31/31 |
| Bicubic (OpenCV) | target size | 28.16 | 0.8284 | 0.3086 | - | - |
| Real-ESRGAN x2plus / x4plus | x4 | 27.17 | 0.8163 | 0.1584 | -0.99 ± 0.31 | 4/31 |

## 0.5 m → 0.1 m (x5)

| Method | Runs at | PSNR (dB) | SSIM | LPIPS ↓ | PSNR gain vs bicubic (95% CI) | Tiles better than bicubic |
|:---|:---:|---:|---:|---:|---:|---:|
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x4 | 28.15 | 0.7744 | 0.3297 | +2.81 ± 0.31 | 31/31 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 27.57 | 0.7556 | 0.3718 | +2.23 ± 0.28 | 31/31 |
| HAT-L, ImageNet-pretrained | x4 | 27.08 | 0.7407 | 0.4091 | +1.74 ± 0.19 | 31/31 |
| HAT, ImageNet-pretrained | x4 | 27.05 | 0.7399 | 0.4100 | +1.72 ± 0.18 | 31/31 |
| DAT (DF2K) | x4 | 27.04 | 0.7393 | 0.4122 | +1.70 ± 0.17 | 31/31 |
| SwinIR-M, classical (DF2K) | x4 | 27.01 | 0.7379 | 0.4140 | +1.67 ± 0.16 | 31/31 |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 26.89 | 0.7331 | 0.4196 | +1.55 ± 0.14 | 31/31 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 26.88 | 0.7381 | 0.3868 | +1.54 ± 0.15 | 31/31 |
| IMDN, DIV2K weights (off the shelf) | x4 | 26.77 | 0.7281 | 0.4340 | +1.43 ± 0.13 | 31/31 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 26.51 | 0.7300 | 0.4071 | +1.17 ± 0.21 | 29/31 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 26.47 | 0.7155 | 0.3264 | +1.13 ± 0.11 | 31/31 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 26.10 | 0.7163 | 0.4181 | +0.76 ± 0.10 | 31/31 |
| Lanczos-4 (OpenCV) | target size | 25.48 | 0.6769 | 0.5609 | +0.14 ± 0.01 | 31/31 |
| Bicubic (OpenCV) | target size | 25.34 | 0.6700 | 0.5628 | - | - |
| Real-ESRGAN x2plus / x4plus | x4 | 24.70 | 0.6637 | 0.3002 | -0.64 ± 0.28 | 5/31 |

## Methods

| Method | Family | Native scales | Parameters | Time per tile (ms, 240 px input, all native runs) | Source |
|:---|:---|:---:|---:|---:|:---|
| Bicubic (OpenCV) | interpolation | any | - | - | - |
| Lanczos-4 (OpenCV) | interpolation | any | - | - | - |
| IMDN, DIV2K weights (off the shelf) | regression CNN | x2, x3, x4 | x2: 694,404, x3: 703,059, x4: 715,176 | 57 | https://github.com/Zheng222/IMDN (checkpoints/IMDN_x*.pth) |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | regression CNN | x2, x4, x10 | x2: 694,404, x4: 715,176 | 37 | satsr/train.py |
| IMDN, fine-tuned on real satellite pairs (this repo) | regression CNN | x4, x10 | x4: 715,176 | 17 | satsr/train.py |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | regression CNN | x4, x10 | x4: 715,176 | 17 | satsr/train.py |
| LIIF, RDN encoder (DIV2K, continuous scale) | regression CNN, continuous scale | any | 22,320,835 | - | https://github.com/yinboc/liif |
| SwinIR-M, classical (DF2K) | regression transformer | x2, x4, x8 | x2: 11,752,487, x4: 11,900,199 | 8916 | https://github.com/JingyunLiang/SwinIR (v0.0 release) |
| SwinIR-M, real-world degradations, PSNR loss | regression transformer | x4 | x4: 11,715,559 | 4770 | https://github.com/JingyunLiang/SwinIR (v0.0 release) |
| HAT, ImageNet-pretrained | regression transformer | x2, x4 | x2: 20,624,795, x4: 20,772,507 | 6698 | https://github.com/XPixelGroup/HAT |
| HAT-L, ImageNet-pretrained | regression transformer | x2, x4 | x2: 40,698,863, x4: 40,846,575 | 13193 | https://github.com/XPixelGroup/HAT |
| DAT (DF2K) | regression transformer | x2, x4 | x2: 14,654,339, x4: 14,802,051 | 12414 | https://github.com/zhengchen1999/DAT |
| Real-ESRNet x4plus (no GAN loss) | regression CNN | x4 | x4: 16,697,987 | 533 | https://github.com/xinntao/Real-ESRGAN |
| Real-ESRGAN x2plus / x4plus | GAN | x2, x4 | x2: 16,703,171, x4: 16,697,987 | 629 | https://github.com/xinntao/Real-ESRGAN |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | GAN | x4 | x4: 16,697,987 | 533 | https://github.com/Tencent/Real-SR |

Timing: NVIDIA GeForce RTX 5050 Laptop GPU, float32, one tile at a time, median over the tiles after the first.
