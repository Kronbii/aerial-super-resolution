# Phase 2 benchmark: 0.5 m input to 0.4, 0.3, 0.2 and 0.1 m

`python -m satsr.finerun --data sim --split test`, 2026-12-14T12:21:37Z, code 33f772e4d7, 53c7354a2d+dirty, 660fbd6d9c+dirty, 7b040c77eb+dirty, c67704feee.

**Data.** 27 tiles of 120 m from 8 places (antakya, douma, goynuk, kahramanmaras, kanot, karakutuk, nahariya, rehovot), cut from OpenAerialMap drone and aerial mosaics (CC BY 4.0 (each item's own licence is recorded in the manifest)).

**How it is measured.** Ground truth is drone imagery at 0.05 m. The 0.5 m input and the reference at each target are that truth through the same sensor model (Gaussian PSF (sigma = 0.39 x scale HR px, total MTF 0.30 at LR Nyquist) then box average over each s x s block (cv2.INTER_AREA), uint8), so each reference is what that sensor would deliver at that pixel size. A method runs at its native x2 or x4, whichever is the smallest that reaches the target, and its output is resampled to the target grid: area average when shrinking, bicubic when enlarging. **PSNR, plain ref**: against a plain area average of the truth, with no simulated blur; if a ranking changes between the two PSNR columns, it depends on our blur model. PSNR and SSIM: higher is better. LPIPS: lower is better. **Sharp.**: output edge strength over the reference's (1.00 is right, below is soft, above is over-sharpened). **Invented / Lost**: fine detail in the output with none near it in the reference, and the reverse, per 100 detail pixels of the reference (lower is better). **Consist.**: PSNR of the output taken back to 0.5 m against the input. **Gain**: PSNR difference to bicubic, averaged per place first; the interval resamples places, so it counts places, not tiles, as independent.

None of these replaces looking at the images: see the review pack (AUDIT.md, part 3).

**Simulated inputs.** The 0.5 m inputs are simulated from drone imagery, not taken by a satellite; phase 1 showed that gains on simulated inputs can vanish on real ones, so these results rank methods and bound what is possible, and do not predict results on real 0.5 m imagery.

## 0.5 m → 0.4 m (x1.25), 27 tiles

| Method | Runs at | PSNR | PSNR, plain ref | SSIM | LPIPS ↓ | Sharp. | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by place) | Places better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 41.10 | 33.16 | 0.9900 | 0.0050 | 0.97 | 0.0 | 0.0 | 38.1 | +4.08 [+3.54, +4.65] | 8/8 |
| HAT-L, ImageNet-pretrained | x2 | 39.19 | 31.69 | 0.9860 | 0.0161 | 0.92 | 0.0 | 0.0 | 36.0 | +2.17 [+1.86, +2.49] | 8/8 |
| HAT, ImageNet-pretrained | x2 | 39.16 | 31.68 | 0.9859 | 0.0163 | 0.92 | 0.0 | 0.0 | 36.0 | +2.14 [+1.84, +2.46] | 8/8 |
| DAT (DF2K) | x2 | 39.14 | 31.66 | 0.9859 | 0.0163 | 0.92 | 0.0 | 0.0 | 36.0 | +2.12 [+1.82, +2.43] | 8/8 |
| SwinIR-M, classical (DF2K) | x2 | 39.06 | 31.63 | 0.9856 | 0.0165 | 0.92 | 0.0 | 0.0 | 36.0 | +2.05 [+1.75, +2.35] | 8/8 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x2 | 39.02 | 34.36 | 0.9864 | 0.0097 | 1.05 | 0.0 | 0.0 | 41.0 | +1.96 [+1.66, +2.25] | 8/8 |
| IMDN, DIV2K weights (off the shelf) | x2 | 38.81 | 31.49 | 0.9848 | 0.0176 | 0.91 | 0.0 | 0.0 | 36.0 | +1.79 [+1.53, +2.07] | 8/8 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 38.34 | 33.75 | 0.9844 | 0.0111 | 1.04 | 0.0 | 0.0 | 40.0 | +1.32 [+1.09, +1.56] | 8/8 |
| Lanczos-4 (OpenCV) | target size | 37.87 | 30.88 | 0.9817 | 0.0440 | 0.93 | 0.0 | 0.0 | 36.4 | +0.79 [+0.76, +0.81] | 8/8 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 37.08 | 31.34 | 0.9794 | 0.0138 | 0.92 | 0.0 | 0.0 | 35.3 | +0.13 [-0.15, +0.45] | 5/8 |
| Bicubic (OpenCV) | target size | 37.07 | 30.57 | 0.9783 | 0.0669 | 0.93 | 0.0 | 0.1 | 36.4 | - | - |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 36.08 | 34.19 | 0.9757 | 0.0360 | 1.06 | 0.0 | 0.0 | 41.1 | -0.64 [-1.72, +0.66] | 2/8 |
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 35.53 | 34.22 | 0.9743 | 0.0304 | 1.10 | 0.0 | 0.0 | 42.3 | -1.12 [-2.17, -0.01] | 2/8 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 35.28 | 30.62 | 0.9748 | 0.0231 | 0.94 | 0.0 | 0.0 | 34.6 | -1.70 [-1.99, -1.44] | 0/8 |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 35.21 | 35.11 | 0.9731 | 0.0364 | 1.11 | 0.0 | 0.0 | 42.8 | -1.47 [-2.22, -0.64] | 1/8 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 35.16 | 34.37 | 0.9734 | 0.0334 | 1.11 | 0.0 | 0.0 | 43.0 | -1.54 [-2.49, -0.55] | 1/8 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 33.80 | 32.38 | 0.9669 | 0.0376 | 1.09 | 0.0 | 0.0 | 38.6 | -3.20 [-4.10, -2.23] | 0/8 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 32.49 | 31.60 | 0.9581 | 0.0566 | 1.10 | 0.0 | 0.1 | 37.2 | -4.34 [-5.02, -3.55] | 0/8 |
| Real-ESRGAN x2plus / x4plus | x2 | 30.48 | 28.50 | 0.9182 | 0.0681 | 0.99 | 0.1 | 0.5 | 33.1 | -6.50 [-7.30, -5.75] | 0/8 |

## 0.5 m → 0.3 m (x1.67), 27 tiles

| Method | Runs at | PSNR | PSNR, plain ref | SSIM | LPIPS ↓ | Sharp. | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by place) | Places better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x2 | 36.80 | 31.87 | 0.9715 | 0.0387 | 1.00 | 0.0 | 0.1 | 42.3 | +4.29 [+3.70, +4.93] | 8/8 |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 36.00 | 30.70 | 0.9662 | 0.0544 | 0.88 | 0.0 | 0.4 | 37.9 | +3.50 [+3.04, +3.98] | 8/8 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 35.94 | 31.43 | 0.9672 | 0.0379 | 0.99 | 0.0 | 0.2 | 41.0 | +3.45 [+2.94, +3.96] | 8/8 |
| HAT-L, ImageNet-pretrained | x2 | 34.67 | 29.92 | 0.9573 | 0.0808 | 0.84 | 0.0 | 0.8 | 36.5 | +2.17 [+1.89, +2.46] | 8/8 |
| HAT, ImageNet-pretrained | x2 | 34.65 | 29.91 | 0.9571 | 0.0808 | 0.84 | 0.0 | 0.8 | 36.5 | +2.15 [+1.87, +2.44] | 8/8 |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 34.65 | 31.74 | 0.9605 | 0.0337 | 1.03 | 0.0 | 0.1 | 42.6 | +2.28 [+1.75, +2.87] | 8/8 |
| DAT (DF2K) | x2 | 34.63 | 29.89 | 0.9568 | 0.0816 | 0.84 | 0.0 | 0.8 | 36.5 | +2.13 [+1.85, +2.40] | 8/8 |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 34.59 | 32.53 | 0.9629 | 0.0333 | 1.09 | 0.0 | 0.0 | 44.7 | +2.35 [+1.82, +2.98] | 8/8 |
| SwinIR-M, classical (DF2K) | x2 | 34.58 | 29.86 | 0.9564 | 0.0825 | 0.84 | 0.0 | 0.8 | 36.5 | +2.07 [+1.80, +2.35] | 8/8 |
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 34.43 | 31.75 | 0.9605 | 0.0339 | 1.06 | 0.0 | 0.1 | 43.9 | +2.15 [+1.56, +2.80] | 8/8 |
| IMDN, DIV2K weights (off the shelf) | x2 | 34.35 | 29.72 | 0.9542 | 0.0887 | 0.84 | 0.0 | 0.9 | 36.5 | +1.85 [+1.62, +2.09] | 8/8 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 34.25 | 31.84 | 0.9605 | 0.0346 | 1.08 | 0.0 | 0.1 | 44.9 | +1.96 [+1.37, +2.64] | 8/8 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 33.70 | 29.61 | 0.9494 | 0.0572 | 0.86 | 0.0 | 0.3 | 35.7 | +1.26 [+1.03, +1.53] | 8/8 |
| Lanczos-4 (OpenCV) | target size | 32.93 | 28.82 | 0.9394 | 0.1653 | 0.83 | 0.0 | 1.7 | 36.2 | +0.39 [+0.38, +0.41] | 8/8 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 32.78 | 30.44 | 0.9469 | 0.0694 | 1.04 | 0.0 | 0.7 | 39.0 | +0.29 [-0.32, +0.95] | 4/8 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 32.58 | 29.05 | 0.9440 | 0.0769 | 0.86 | 0.0 | 0.7 | 34.9 | +0.16 [-0.08, +0.37] | 6/8 |
| Bicubic (OpenCV) | target size | 32.53 | 28.60 | 0.9332 | 0.1602 | 0.82 | 0.0 | 2.1 | 36.2 | - | - |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 31.71 | 29.85 | 0.9367 | 0.1005 | 1.05 | 0.0 | 1.1 | 37.4 | -0.61 [-1.15, +0.04] | 2/8 |
| Real-ESRGAN x2plus / x4plus | x2 | 29.01 | 27.14 | 0.8675 | 0.1171 | 0.94 | 0.1 | 2.3 | 33.3 | -3.41 [-4.00, -2.86] | 0/8 |

## 0.5 m → 0.2 m (x2.5), 27 tiles

| Method | Runs at | PSNR | PSNR, plain ref | SSIM | LPIPS ↓ | Sharp. | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by place) | Places better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x4 | 32.76 | 29.93 | 0.9203 | 0.1330 | 0.94 | 0.0 | 3.2 | 49.9 | +3.67 [+3.06, +4.32] | 8/8 |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 32.34 | 30.07 | 0.9198 | 0.1229 | 0.99 | 0.1 | 2.0 | 48.0 | +3.39 [+2.93, +3.93] | 8/8 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 32.17 | 29.23 | 0.9096 | 0.1573 | 0.86 | 0.0 | 5.0 | 43.3 | +3.07 [+2.56, +3.57] | 8/8 |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 31.85 | 29.42 | 0.9083 | 0.1324 | 0.94 | 0.1 | 2.8 | 45.2 | +2.81 [+2.44, +3.21] | 8/8 |
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 31.80 | 29.42 | 0.9094 | 0.1336 | 0.96 | 0.1 | 2.9 | 46.5 | +2.80 [+2.39, +3.23] | 8/8 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 31.78 | 29.48 | 0.9113 | 0.1329 | 0.97 | 0.1 | 2.8 | 48.1 | +2.79 [+2.38, +3.22] | 8/8 |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 31.37 | 28.51 | 0.8941 | 0.1908 | 0.73 | 0.0 | 9.9 | 38.5 | +2.29 [+1.95, +2.63] | 8/8 |
| HAT-L, ImageNet-pretrained | x4 | 31.18 | 28.37 | 0.8912 | 0.1934 | 0.72 | 0.0 | 10.6 | 37.9 | +2.09 [+1.78, +2.42] | 8/8 |
| HAT, ImageNet-pretrained | x4 | 31.15 | 28.36 | 0.8906 | 0.1941 | 0.72 | 0.0 | 10.7 | 37.9 | +2.07 [+1.76, +2.38] | 8/8 |
| DAT (DF2K) | x4 | 31.14 | 28.34 | 0.8905 | 0.1959 | 0.72 | 0.0 | 10.6 | 37.9 | +2.05 [+1.76, +2.35] | 8/8 |
| SwinIR-M, classical (DF2K) | x4 | 31.11 | 28.32 | 0.8897 | 0.1966 | 0.72 | 0.0 | 10.9 | 37.9 | +2.03 [+1.74, +2.31] | 8/8 |
| IMDN, DIV2K weights (off the shelf) | x3 | 30.74 | 28.06 | 0.8818 | 0.2108 | 0.71 | 0.0 | 12.8 | 37.7 | +1.66 [+1.44, +1.89] | 8/8 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 30.58 | 28.51 | 0.8870 | 0.1891 | 0.92 | 0.0 | 7.1 | 39.4 | +1.50 [+1.16, +1.84] | 8/8 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 30.33 | 27.86 | 0.8758 | 0.1561 | 0.74 | 0.0 | 5.1 | 36.5 | +1.30 [+1.10, +1.51] | 8/8 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 29.88 | 28.08 | 0.8753 | 0.2235 | 0.91 | 0.1 | 9.0 | 37.6 | +0.94 [+0.55, +1.36] | 8/8 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 29.69 | 27.45 | 0.8704 | 0.1954 | 0.73 | 0.0 | 10.1 | 35.5 | +0.69 [+0.48, +0.91] | 8/8 |
| Lanczos-4 (OpenCV) | target size | 29.31 | 27.04 | 0.8464 | 0.3072 | 0.67 | 0.0 | 22.7 | 36.6 | +0.23 [+0.21, +0.24] | 8/8 |
| Bicubic (OpenCV) | target size | 29.08 | 26.88 | 0.8376 | 0.2989 | 0.67 | 0.0 | 23.0 | 36.5 | - | - |
| Real-ESRGAN x2plus / x4plus | x4 | 27.41 | 26.21 | 0.8122 | 0.1592 | 0.89 | 0.4 | 6.1 | 33.4 | -1.52 [-2.05, -1.01] | 0/8 |

## 0.5 m → 0.1 m (x5), 27 tiles

| Method | Runs at | PSNR | PSNR, plain ref | SSIM | LPIPS ↓ | Sharp. | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by place) | Places better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x4 | 29.07 | 27.75 | 0.7844 | 0.3306 | 0.71 | 0.2 | 38.9 | 57.0 | +2.67 [+2.13, +3.23] | 8/8 |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 28.96 | 27.75 | 0.7919 | 0.3136 | 0.78 | 2.4 | 32.7 | 48.7 | +2.66 [+2.20, +3.19] | 8/8 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 28.59 | 27.30 | 0.7693 | 0.3643 | 0.63 | 0.0 | 47.1 | 45.9 | +2.20 [+1.75, +2.65] | 8/8 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 28.46 | 27.29 | 0.7761 | 0.3369 | 0.75 | 3.0 | 36.4 | 48.7 | +2.14 [+1.76, +2.55] | 8/8 |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 28.46 | 27.27 | 0.7714 | 0.3286 | 0.73 | 2.9 | 36.0 | 47.0 | +2.11 [+1.73, +2.51] | 8/8 |
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 28.46 | 27.27 | 0.7729 | 0.3357 | 0.74 | 2.6 | 36.8 | 47.2 | +2.13 [+1.75, +2.54] | 8/8 |
| HAT-L, ImageNet-pretrained | x4 | 27.99 | 26.77 | 0.7529 | 0.4039 | 0.51 | 0.0 | 65.8 | 39.2 | +1.63 [+1.32, +1.94] | 8/8 |
| HAT, ImageNet-pretrained | x4 | 27.97 | 26.75 | 0.7522 | 0.4049 | 0.51 | 0.0 | 66.0 | 39.2 | +1.61 [+1.31, +1.92] | 8/8 |
| DAT (DF2K) | x4 | 27.95 | 26.74 | 0.7516 | 0.4073 | 0.51 | 0.0 | 66.8 | 39.2 | +1.59 [+1.30, +1.88] | 8/8 |
| SwinIR-M, classical (DF2K) | x4 | 27.93 | 26.72 | 0.7504 | 0.4088 | 0.51 | 0.0 | 67.2 | 39.2 | +1.57 [+1.29, +1.85] | 8/8 |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 27.82 | 26.62 | 0.7459 | 0.4154 | 0.50 | 0.0 | 68.4 | 39.1 | +1.46 [+1.20, +1.72] | 8/8 |
| IMDN, DIV2K weights (off the shelf) | x4 | 27.71 | 26.53 | 0.7419 | 0.4259 | 0.50 | 0.0 | 71.0 | 39.1 | +1.36 [+1.12, +1.59] | 8/8 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 27.70 | 26.64 | 0.7513 | 0.3824 | 0.68 | 0.8 | 45.0 | 39.4 | +1.33 [+1.08, +1.55] | 8/8 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 27.35 | 26.25 | 0.7280 | 0.3173 | 0.58 | 0.0 | 38.6 | 37.4 | +1.04 [+0.85, +1.23] | 8/8 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 27.26 | 26.28 | 0.7423 | 0.4037 | 0.67 | 1.5 | 47.1 | 37.2 | +1.00 [+0.73, +1.29] | 8/8 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 27.01 | 25.99 | 0.7307 | 0.4125 | 0.52 | 0.0 | 63.7 | 36.2 | +0.73 [+0.55, +0.94] | 8/8 |
| Lanczos-4 (OpenCV) | target size | 26.45 | 25.48 | 0.6953 | 0.5429 | 0.45 | 0.0 | 94.6 | 36.9 | +0.13 [+0.12, +0.15] | 8/8 |
| Bicubic (OpenCV) | target size | 26.31 | 25.36 | 0.6885 | 0.5436 | 0.45 | 0.0 | 93.3 | 36.8 | - | - |
| Real-ESRGAN x2plus / x4plus | x4 | 25.07 | 24.42 | 0.6640 | 0.2921 | 0.83 | 7.2 | 22.6 | 33.4 | -1.11 [-1.60, -0.65] | 0/8 |

## Methods

| Method | Family | Native scales | Parameters | Time per tile (ms, 240 px input, all native runs) | Source |
|:---|:---|:---:|---:|---:|:---|
| Bicubic (OpenCV) | interpolation | any | - | - | - |
| Lanczos-4 (OpenCV) | interpolation | any | - | - | - |
| IMDN, DIV2K weights (off the shelf) | regression CNN | x2, x3, x4 | x2: 694,404, x3: 703,059, x4: 715,176 | 54 | https://github.com/Zheng222/IMDN (checkpoints/IMDN_x*.pth) |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | regression CNN | x2, x4, x10 | x2: 694,404, x4: 715,176 | 32 | satsr/train.py |
| IMDN, fine-tuned on real satellite pairs (this repo) | regression CNN | x4, x10 | x4: 715,176 | 16 | satsr/train.py |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | regression CNN | x4, x10 | x4: 715,176 | 16 | satsr/train.py |
| LIIF, RDN encoder (DIV2K, continuous scale) | regression CNN, continuous scale | any | 22,320,835 | - | https://github.com/yinboc/liif |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | regression CNN | x4 | x4: 715,176 | 15 | satsr/train2.py |
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | regression CNN | x4 | x4: 715,176 | 16 | satsr/train2.py |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | regression CNN | x4 | x4: 715,176 | 16 | satsr/train2.py |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | regression transformer | x4 | x4: 20,772,507 | 2840 | satsr/train2.py |
| SwinIR-M, classical (DF2K) | regression transformer | x2, x4, x8 | x2: 11,752,487, x4: 11,900,199 | 2402 | https://github.com/JingyunLiang/SwinIR (v0.0 release) |
| SwinIR-M, real-world degradations, PSNR loss | regression transformer | x4 | x4: 11,715,559 | 1239 | https://github.com/JingyunLiang/SwinIR (v0.0 release) |
| HAT, ImageNet-pretrained | regression transformer | x2, x4 | x2: 20,624,795, x4: 20,772,507 | 5731 | https://github.com/XPixelGroup/HAT |
| HAT-L, ImageNet-pretrained | regression transformer | x2, x4 | x2: 40,698,863, x4: 40,846,575 | 11421 | https://github.com/XPixelGroup/HAT |
| DAT (DF2K) | regression transformer | x2, x4 | x2: 14,654,339, x4: 14,802,051 | 5818 | https://github.com/zhengchen1999/DAT |
| Real-ESRNet x4plus (no GAN loss) | regression CNN | x4 | x4: 16,697,987 | 513 | https://github.com/xinntao/Real-ESRGAN |
| Real-ESRGAN x2plus / x4plus | GAN | x2, x4 | x2: 16,703,171, x4: 16,697,987 | 614 | https://github.com/xinntao/Real-ESRGAN |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | GAN | x4 | x4: 16,697,987 | 512 | https://github.com/Tencent/Real-SR |

Timing: NVIDIA GeForce RTX 5050 Laptop GPU, float32, one tile at a time, median over the tiles after the first.
