# Phase 2 benchmark: 0.5 m input to 0.4, 0.3, 0.2 and 0.1 m

`python -m satsr.finerun --data sim --split val`, 2026-12-22T14:53:20Z, code 072e79d9f2+dirty, 660fbd6d9c+dirty, 7b040c77eb+dirty, 9c80781158+dirty.

**Data.** 22 tiles of 120 m from 5 places (bozcaada, chibayish, ios, kotor, los_bates), cut from OpenAerialMap drone and aerial mosaics (CC BY 4.0 (each item's own licence is recorded in the manifest)).

**How it is measured.** Ground truth is drone imagery at 0.05 m. The 0.5 m input and the reference at each target are that truth through the same sensor model (Gaussian PSF (sigma = 0.39 x scale HR px, total MTF 0.30 at LR Nyquist) then box average over each s x s block (cv2.INTER_AREA), uint8), so each reference is what that sensor would deliver at that pixel size. A method runs at its native x2 or x4, whichever is the smallest that reaches the target, and its output is resampled to the target grid: area average when shrinking, bicubic when enlarging. **PSNR, plain ref**: against a plain area average of the truth, with no simulated blur; if a ranking changes between the two PSNR columns, it depends on our blur model. PSNR and SSIM: higher is better. LPIPS: lower is better. **Sharp.**: output edge strength over the reference's (1.00 is right, below is soft, above is over-sharpened). **True detail**, near / beyond: how well the fine detail matches the reference's, as a correlation per spatial frequency (1 the same, 0 unrelated), just below the input's sampling limit (0.3-0.5 cycles per input pixel) and just above it (0.5-0.8). A sharpening filter cannot raise it, so this is the measure of recovered detail. **Invented / Lost**: fine detail in the output with none near it in the reference, and the reverse, per 100 detail pixels of the reference (lower is better). These two respond to contrast: compare them with the sharpened-bicubic controls, which add no information. **Consist.**: PSNR of the output taken back to 0.5 m against the input. **Gain**: PSNR difference to bicubic, averaged per place first; the interval is Student's t over places, so it counts places, not tiles, as independent.

None of these replaces looking at the images: see the review pack (AUDIT.md, part 3).

**Simulated inputs.** The 0.5 m inputs are simulated from drone imagery, not taken by a satellite; phase 1 showed that gains on simulated inputs can vanish on real ones, so these results rank methods and bound what is possible, and do not predict results on real 0.5 m imagery.

## 0.5 m → 0.4 m (x1.25), 22 tiles

| Method | Runs at | PSNR | PSNR, plain ref | SSIM | LPIPS ↓ | Sharp. | True detail, near | True detail, beyond | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by place) | Places better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 38.36 | 30.26 | 0.9868 | 0.0069 | 0.97 | 0.974 | 0.760 | 0.0 | 0.0 | 36.0 | +4.04 [+2.78, +5.30] | 5/5 |
| HAT-L, ImageNet-pretrained | x2 | 36.67 | 28.99 | 0.9820 | 0.0185 | 0.91 | 0.974 | 0.765 | 0.0 | 0.0 | 33.9 | +2.20 [+1.41, +2.98] | 5/5 |
| HAT, ImageNet-pretrained | x2 | 36.64 | 28.98 | 0.9819 | 0.0187 | 0.91 | 0.973 | 0.763 | 0.0 | 0.0 | 33.9 | +2.16 [+1.39, +2.93] | 5/5 |
| DAT (DF2K) | x2 | 36.63 | 28.97 | 0.9819 | 0.0186 | 0.91 | 0.973 | 0.762 | 0.0 | 0.0 | 33.9 | +2.15 [+1.40, +2.89] | 5/5 |
| SwinIR-M, classical (DF2K) | x2 | 36.55 | 28.93 | 0.9816 | 0.0189 | 0.91 | 0.973 | 0.753 | 0.0 | 0.0 | 33.8 | +2.07 [+1.33, +2.80] | 5/5 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 36.40 | 30.92 | 0.9821 | 0.0108 | 1.04 | 0.970 | 0.726 | 0.0 | 0.0 | 38.3 | +1.75 [+1.30, +2.20] | 5/5 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x2 | 36.37 | 31.26 | 0.9823 | 0.0117 | 1.06 | 0.972 | 0.729 | 0.0 | 0.0 | 38.9 | +1.86 [+1.19, +2.53] | 5/5 |
| IMDN, DIV2K weights (off the shelf) | x2 | 36.29 | 28.81 | 0.9805 | 0.0201 | 0.91 | 0.970 | 0.726 | 0.0 | 0.0 | 33.8 | +1.80 [+1.12, +2.48] | 5/5 |
| Bicubic + sharpening, mild (control) | target size | 36.03 | 29.10 | 0.9806 | 0.0447 | 1.02 | 0.959 | 0.545 | 0.0 | 0.0 | 37.1 | +1.35 [+1.28, +1.41] | 5/5 |
| Lanczos-4 (OpenCV) | target size | 35.45 | 28.27 | 0.9769 | 0.0549 | 0.92 | 0.964 | 0.600 | 0.0 | 0.0 | 34.2 | +0.77 [+0.74, +0.79] | 5/5 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 35.09 | 28.82 | 0.9755 | 0.0160 | 0.92 | 0.963 | 0.682 | 0.0 | 0.0 | 33.5 | +0.53 [-0.07, +1.13] | 4/5 |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 34.89 | 31.32 | 0.9752 | 0.0285 | 1.05 | 0.972 | 0.728 | 0.0 | 0.0 | 38.8 | +0.08 [-1.08, +1.23] | 2/5 |
| Bicubic (OpenCV) | target size | 34.69 | 27.99 | 0.9725 | 0.0846 | 0.93 | 0.959 | 0.539 | 0.0 | 0.1 | 34.2 | - | - |
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 34.58 | 31.37 | 0.9752 | 0.0207 | 1.08 | 0.971 | 0.724 | 0.0 | 0.0 | 39.9 | -0.29 [-1.31, +0.73] | 2/5 |
| Bicubic + sharpening, strong (control) | target size | 34.45 | 29.68 | 0.9765 | 0.0322 | 1.11 | 0.960 | 0.549 | 0.0 | 0.0 | 40.3 | -0.26 [-0.45, -0.07] | 0/5 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 34.19 | 31.52 | 0.9738 | 0.0243 | 1.09 | 0.972 | 0.728 | 0.0 | 0.0 | 40.6 | -0.63 [-1.62, +0.37] | 1/5 |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 33.98 | 32.17 | 0.9729 | 0.0293 | 1.10 | 0.976 | 0.775 | 0.0 | 0.0 | 40.7 | -0.71 [-1.56, +0.14] | 1/5 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 33.80 | 28.38 | 0.9712 | 0.0251 | 0.94 | 0.936 | 0.640 | 0.0 | 0.0 | 33.2 | -1.02 [-1.42, -0.62] | 0/5 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 30.16 | 29.27 | 0.9489 | 0.0639 | 1.17 | 0.952 | 0.680 | 0.0 | 0.0 | 36.2 | -4.10 [-6.46, -1.74] | 0/5 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 29.96 | 29.14 | 0.9473 | 0.0765 | 1.17 | 0.953 | 0.657 | 0.0 | 0.1 | 35.7 | -4.67 [-6.19, -3.14] | 0/5 |
| Real-ESRGAN x2plus / x4plus | x2 | 27.73 | 25.85 | 0.8928 | 0.0907 | 1.03 | 0.728 | 0.229 | 0.0 | 0.3 | 30.8 | -6.70 [-8.03, -5.38] | 0/5 |

## 0.5 m → 0.3 m (x1.67), 22 tiles

| Method | Runs at | PSNR | PSNR, plain ref | SSIM | LPIPS ↓ | Sharp. | True detail, near | True detail, beyond | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by place) | Places better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x2 | 33.79 | 28.57 | 0.9605 | 0.0664 | 1.00 | 0.976 | 0.572 | 0.0 | 0.1 | 40.2 | +4.10 [+2.89, +5.30] | 5/5 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 33.44 | 28.34 | 0.9577 | 0.0618 | 0.98 | 0.973 | 0.571 | 0.0 | 0.1 | 39.3 | +3.50 [+2.81, +4.18] | 5/5 |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 33.15 | 27.65 | 0.9535 | 0.0808 | 0.87 | 0.977 | 0.612 | 0.0 | 0.3 | 35.7 | +3.41 [+2.40, +4.41] | 5/5 |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 32.91 | 28.65 | 0.9535 | 0.0420 | 1.01 | 0.975 | 0.578 | 0.0 | 0.1 | 40.1 | +2.96 [+2.07, +3.85] | 5/5 |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 32.91 | 29.34 | 0.9572 | 0.0412 | 1.06 | 0.980 | 0.641 | 0.0 | 0.0 | 42.4 | +3.06 [+2.07, +4.06] | 5/5 |
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 32.82 | 28.67 | 0.9543 | 0.0480 | 1.03 | 0.974 | 0.573 | 0.0 | 0.1 | 41.3 | +2.83 [+2.09, +3.58] | 5/5 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 32.68 | 28.77 | 0.9542 | 0.0471 | 1.05 | 0.975 | 0.579 | 0.0 | 0.1 | 42.2 | +2.72 [+1.88, +3.56] | 5/5 |
| HAT-L, ImageNet-pretrained | x2 | 31.99 | 27.00 | 0.9423 | 0.1097 | 0.83 | 0.978 | 0.623 | 0.0 | 0.5 | 34.3 | +2.15 [+1.47, +2.82] | 5/5 |
| HAT, ImageNet-pretrained | x2 | 31.97 | 26.99 | 0.9420 | 0.1099 | 0.83 | 0.977 | 0.620 | 0.0 | 0.5 | 34.3 | +2.12 [+1.46, +2.78] | 5/5 |
| DAT (DF2K) | x2 | 31.96 | 26.98 | 0.9419 | 0.1099 | 0.83 | 0.977 | 0.619 | 0.0 | 0.5 | 34.3 | +2.10 [+1.47, +2.74] | 5/5 |
| SwinIR-M, classical (DF2K) | x2 | 31.90 | 26.95 | 0.9412 | 0.1124 | 0.83 | 0.977 | 0.606 | 0.0 | 0.5 | 34.3 | +2.04 [+1.41, +2.66] | 5/5 |
| IMDN, DIV2K weights (off the shelf) | x2 | 31.69 | 26.83 | 0.9384 | 0.1218 | 0.83 | 0.975 | 0.566 | 0.0 | 0.6 | 34.3 | +1.82 [+1.25, +2.38] | 5/5 |
| Bicubic + sharpening, mild (control) | target size | 31.53 | 26.80 | 0.9384 | 0.1339 | 0.92 | 0.966 | 0.320 | 0.0 | 0.4 | 37.4 | +1.50 [+1.46, +1.54] | 5/5 |
| Bicubic + sharpening, strong (control) | target size | 31.45 | 27.23 | 0.9435 | 0.0957 | 1.04 | 0.966 | 0.323 | 0.0 | 0.1 | 40.9 | +1.41 [+1.31, +1.51] | 5/5 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 31.31 | 26.84 | 0.9345 | 0.0772 | 0.85 | 0.966 | 0.499 | 0.0 | 0.2 | 33.9 | +1.44 [+0.81, +2.08] | 5/5 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 30.59 | 26.51 | 0.9295 | 0.1027 | 0.86 | 0.939 | 0.474 | 0.0 | 0.5 | 33.6 | +0.56 [+0.41, +0.72] | 5/5 |
| Lanczos-4 (OpenCV) | target size | 30.41 | 26.06 | 0.9199 | 0.2159 | 0.81 | 0.966 | 0.357 | 0.0 | 1.1 | 34.0 | +0.37 [+0.36, +0.39] | 5/5 |
| Bicubic (OpenCV) | target size | 30.04 | 25.87 | 0.9123 | 0.2037 | 0.81 | 0.965 | 0.318 | 0.0 | 1.3 | 33.9 | - | - |
| Real-ESRNet x4plus (no GAN loss) | x4 | 29.41 | 27.22 | 0.9258 | 0.1048 | 1.13 | 0.954 | 0.523 | 0.0 | 0.5 | 36.5 | -0.22 [-2.29, +1.85] | 3/5 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 29.25 | 27.15 | 0.9223 | 0.1213 | 1.12 | 0.956 | 0.510 | 0.0 | 0.6 | 35.9 | -0.69 [-2.01, +0.63] | 1/5 |
| Real-ESRGAN x2plus / x4plus | x2 | 26.30 | 24.36 | 0.8268 | 0.1430 | 0.99 | 0.730 | 0.176 | 0.0 | 1.1 | 30.9 | -3.49 [-4.65, -2.33] | 0/5 |

## 0.5 m → 0.2 m (x2.5), 22 tiles

| Method | Runs at | PSNR | PSNR, plain ref | SSIM | LPIPS ↓ | Sharp. | True detail, near | True detail, beyond | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by place) | Places better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 29.72 | 26.53 | 0.8885 | 0.1965 | 0.94 | 0.980 | 0.650 | 0.0 | 2.2 | 46.6 | +3.69 [+2.41, +4.97] | 5/5 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x4 | 29.46 | 26.24 | 0.8834 | 0.2142 | 0.93 | 0.978 | 0.601 | 0.0 | 2.8 | 48.1 | +3.39 [+2.28, +4.50] | 5/5 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 29.24 | 26.09 | 0.8771 | 0.2116 | 0.91 | 0.976 | 0.587 | 0.0 | 3.0 | 46.3 | +3.08 [+2.15, +4.02] | 5/5 |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 29.23 | 26.01 | 0.8738 | 0.2155 | 0.89 | 0.975 | 0.586 | 0.0 | 2.8 | 43.0 | +3.07 [+2.16, +3.98] | 5/5 |
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 29.20 | 26.01 | 0.8749 | 0.2127 | 0.90 | 0.975 | 0.580 | 0.0 | 2.9 | 44.7 | +3.04 [+2.16, +3.92] | 5/5 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 29.15 | 25.79 | 0.8714 | 0.2403 | 0.84 | 0.973 | 0.579 | 0.0 | 4.2 | 41.8 | +2.89 [+2.18, +3.61] | 5/5 |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 28.35 | 25.18 | 0.8469 | 0.2762 | 0.71 | 0.978 | 0.621 | 0.0 | 8.3 | 36.3 | +2.16 [+1.47, +2.86] | 5/5 |
| HAT-L, ImageNet-pretrained | x4 | 28.20 | 25.08 | 0.8436 | 0.2717 | 0.70 | 0.980 | 0.661 | 0.0 | 8.9 | 35.8 | +2.01 [+1.34, +2.68] | 5/5 |
| HAT, ImageNet-pretrained | x4 | 28.18 | 25.07 | 0.8428 | 0.2727 | 0.69 | 0.980 | 0.657 | 0.0 | 9.1 | 35.7 | +1.98 [+1.33, +2.62] | 5/5 |
| DAT (DF2K) | x4 | 28.17 | 25.06 | 0.8429 | 0.2742 | 0.70 | 0.980 | 0.656 | 0.0 | 8.9 | 35.8 | +1.97 [+1.34, +2.59] | 5/5 |
| SwinIR-M, classical (DF2K) | x4 | 28.14 | 25.04 | 0.8418 | 0.2772 | 0.70 | 0.979 | 0.645 | 0.0 | 9.0 | 35.8 | +1.93 [+1.32, +2.54] | 5/5 |
| IMDN, DIV2K weights (off the shelf) | x3 | 27.82 | 24.83 | 0.8316 | 0.2909 | 0.68 | 0.976 | 0.594 | 0.0 | 10.7 | 35.5 | +1.58 [+1.08, +2.09] | 5/5 |
| Bicubic + sharpening, strong (control) | target size | 27.76 | 24.88 | 0.8388 | 0.2578 | 0.87 | 0.966 | 0.340 | 0.1 | 2.9 | 41.9 | +1.39 [+1.33, +1.45] | 5/5 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 27.57 | 24.74 | 0.8271 | 0.2174 | 0.72 | 0.967 | 0.511 | 0.0 | 3.3 | 34.8 | +1.35 [+0.80, +1.91] | 5/5 |
| Bicubic + sharpening, mild (control) | target size | 27.37 | 24.54 | 0.8186 | 0.2915 | 0.75 | 0.966 | 0.337 | 0.0 | 7.2 | 38.1 | +1.00 [+0.95, +1.05] | 5/5 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 27.33 | 25.06 | 0.8442 | 0.2895 | 0.99 | 0.955 | 0.528 | 0.0 | 5.3 | 36.6 | +1.27 [-0.22, +2.75] | 4/5 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 27.25 | 25.03 | 0.8385 | 0.3122 | 0.96 | 0.956 | 0.517 | 0.0 | 6.1 | 35.9 | +1.00 [+0.02, +1.99] | 4/5 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 27.21 | 24.53 | 0.8217 | 0.2661 | 0.71 | 0.939 | 0.482 | 0.0 | 8.8 | 34.3 | +0.89 [+0.61, +1.17] | 5/5 |
| Lanczos-4 (OpenCV) | target size | 26.59 | 24.01 | 0.7874 | 0.3843 | 0.65 | 0.966 | 0.368 | 0.0 | 18.0 | 34.4 | +0.21 [+0.20, +0.22] | 5/5 |
| Bicubic (OpenCV) | target size | 26.38 | 23.88 | 0.7767 | 0.3623 | 0.64 | 0.966 | 0.334 | 0.0 | 18.3 | 34.3 | - | - |
| Real-ESRGAN x2plus / x4plus | x4 | 24.21 | 22.90 | 0.7284 | 0.1874 | 0.97 | 0.917 | 0.379 | 0.1 | 1.9 | 30.6 | -1.78 [-3.58, +0.02] | 0/5 |

## 0.5 m → 0.1 m (x5), 22 tiles

| Method | Runs at | PSNR | PSNR, plain ref | SSIM | LPIPS ↓ | Sharp. | True detail, near | True detail, beyond | Invented ↓ | Lost ↓ | Consist. | Gain vs bicubic (95% CI, by place) | Places better |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | x4 | 25.46 | 23.68 | 0.6704 | 0.4619 | 0.65 | 0.980 | 0.652 | 0.0 | 40.3 | 48.9 | +2.60 [+1.58, +3.63] | 5/5 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | x4 | 25.18 | 23.45 | 0.6567 | 0.4798 | 0.64 | 0.978 | 0.600 | 0.0 | 42.9 | 54.1 | +2.27 [+1.44, +3.09] | 5/5 |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | x4 | 25.07 | 23.37 | 0.6494 | 0.4867 | 0.62 | 0.976 | 0.588 | 0.0 | 44.2 | 49.2 | +2.12 [+1.39, +2.84] | 5/5 |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | x4 | 25.03 | 23.33 | 0.6451 | 0.4825 | 0.61 | 0.976 | 0.586 | 0.0 | 43.2 | 46.1 | +2.07 [+1.37, +2.77] | 5/5 |
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | x4 | 25.03 | 23.33 | 0.6454 | 0.4872 | 0.61 | 0.975 | 0.581 | 0.0 | 44.5 | 47.3 | +2.07 [+1.37, +2.77] | 5/5 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | x4 | 24.92 | 23.21 | 0.6369 | 0.5079 | 0.56 | 0.973 | 0.579 | 0.0 | 51.5 | 45.0 | +1.88 [+1.35, +2.41] | 5/5 |
| HAT-L, ImageNet-pretrained | x4 | 24.43 | 22.83 | 0.6100 | 0.5398 | 0.45 | 0.980 | 0.663 | 0.0 | 69.4 | 37.0 | +1.43 [+0.91, +1.94] | 5/5 |
| HAT, ImageNet-pretrained | x4 | 24.41 | 22.82 | 0.6091 | 0.5412 | 0.45 | 0.980 | 0.659 | 0.0 | 69.7 | 37.0 | +1.40 [+0.91, +1.90] | 5/5 |
| DAT (DF2K) | x4 | 24.41 | 22.81 | 0.6089 | 0.5428 | 0.45 | 0.980 | 0.659 | 0.0 | 69.9 | 37.0 | +1.39 [+0.92, +1.86] | 5/5 |
| SwinIR-M, classical (DF2K) | x4 | 24.38 | 22.80 | 0.6072 | 0.5461 | 0.45 | 0.979 | 0.647 | 0.0 | 70.7 | 37.0 | +1.36 [+0.90, +1.82] | 5/5 |
| LIIF, RDN encoder (DIV2K, continuous scale) | target size | 24.30 | 22.73 | 0.6012 | 0.5521 | 0.44 | 0.978 | 0.622 | 0.0 | 72.3 | 37.0 | +1.28 [+0.83, +1.72] | 5/5 |
| IMDN, DIV2K weights (off the shelf) | x4 | 24.22 | 22.67 | 0.5971 | 0.5625 | 0.44 | 0.977 | 0.600 | 0.0 | 73.8 | 36.9 | +1.18 [+0.79, +1.56] | 5/5 |
| Real-ESRNet x4plus (no GAN loss) | x4 | 24.07 | 22.66 | 0.6217 | 0.5117 | 0.66 | 0.955 | 0.525 | 0.0 | 44.8 | 36.1 | +1.14 [+0.19, +2.09] | 4/5 |
| SwinIR-M, real-world degradations, PSNR loss | x4 | 24.06 | 22.66 | 0.6178 | 0.5160 | 0.64 | 0.956 | 0.517 | 0.0 | 46.5 | 35.4 | +1.04 [+0.36, +1.71] | 5/5 |
| Bicubic + sharpening, strong (control) | target size | 24.01 | 22.53 | 0.5840 | 0.5760 | 0.55 | 0.966 | 0.342 | 0.1 | 58.1 | 42.7 | +0.88 [+0.82, +0.94] | 5/5 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | x4 | 24.00 | 22.52 | 0.5863 | 0.4077 | 0.51 | 0.967 | 0.506 | 0.0 | 35.1 | 35.8 | +0.98 [+0.54, +1.41] | 5/5 |
| IMDN, fine-tuned on real satellite pairs (this repo) | x4 | 23.85 | 22.41 | 0.5875 | 0.5405 | 0.46 | 0.939 | 0.480 | 0.0 | 66.7 | 35.1 | +0.77 [+0.50, +1.04] | 5/5 |
| Bicubic + sharpening, mild (control) | target size | 23.72 | 22.29 | 0.5649 | 0.6087 | 0.47 | 0.966 | 0.339 | 0.0 | 76.6 | 38.7 | +0.58 [+0.53, +0.62] | 5/5 |
| Lanczos-4 (OpenCV) | target size | 23.26 | 21.94 | 0.5413 | 0.6707 | 0.39 | 0.966 | 0.375 | 0.0 | 94.4 | 34.7 | +0.11 [+0.10, +0.12] | 5/5 |
| Bicubic (OpenCV) | target size | 23.15 | 21.86 | 0.5336 | 0.6652 | 0.39 | 0.966 | 0.337 | 0.0 | 92.9 | 34.6 | - | - |
| Real-ESRGAN x2plus / x4plus | x4 | 21.50 | 20.65 | 0.4930 | 0.3265 | 0.91 | 0.917 | 0.376 | 0.5 | 11.8 | 30.6 | -1.31 [-2.88, +0.25] | 0/5 |

## Methods

| Method | Family | Native scales | Parameters | Time per tile (ms, 240 px input, all native runs) | Source |
|:---|:---|:---:|---:|---:|:---|
| Bicubic (OpenCV) | interpolation | any | - | - | - |
| Lanczos-4 (OpenCV) | interpolation | any | - | - | - |
| Bicubic + sharpening, mild (control) | interpolation | any | - | - | - |
| Bicubic + sharpening, strong (control) | interpolation | any | - | - | - |
| IMDN, DIV2K weights (off the shelf) | regression CNN | x2, x3, x4 | x2: 694,404, x3: 703,059, x4: 715,176 | 55 | https://github.com/Zheng222/IMDN (checkpoints/IMDN_x*.pth) |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | regression CNN | x2, x4, x10 | x2: 694,404, x4: 715,176 | 34 | satsr/train.py |
| IMDN, fine-tuned on real satellite pairs (this repo) | regression CNN | x4, x10 | x4: 715,176 | 16 | satsr/train.py |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | regression CNN | x4, x10 | x4: 715,176 | 17 | satsr/train.py |
| LIIF, RDN encoder (DIV2K, continuous scale) | regression CNN, continuous scale | any | 22,320,835 | - | https://github.com/yinboc/liif |
| IMDN, phase-2 training (Catalan 10 cm, measured blur) | regression CNN | x4 | x4: 715,176 | 56 | satsr/train2.py |
| IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica) | regression CNN | x4 | x4: 715,176 | 16 | satsr/train2.py |
| IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input | regression CNN | x4 | x4: 715,176 | 16 | satsr/train2.py |
| HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000) | regression transformer | x4 | x4: 20,772,507 | 3229 | satsr/train2.py |
| SwinIR-M, classical (DF2K) | regression transformer | x2, x4, x8 | x2: 11,752,487, x4: 11,900,199 | 4575 | https://github.com/JingyunLiang/SwinIR (v0.0 release) |
| SwinIR-M, real-world degradations, PSNR loss | regression transformer | x4 | x4: 11,715,559 | 2100 | https://github.com/JingyunLiang/SwinIR (v0.0 release) |
| HAT, ImageNet-pretrained | regression transformer | x2, x4 | x2: 20,624,795, x4: 20,772,507 | 9675 | https://github.com/XPixelGroup/HAT |
| HAT-L, ImageNet-pretrained | regression transformer | x2, x4 | x2: 40,698,863, x4: 40,846,575 | 19707 | https://github.com/XPixelGroup/HAT |
| DAT (DF2K) | regression transformer | x2, x4 | x2: 14,654,339, x4: 14,802,051 | 8257 | https://github.com/zhengchen1999/DAT |
| Real-ESRNet x4plus (no GAN loss) | regression CNN | x4 | x4: 16,697,987 | 511 | https://github.com/xinntao/Real-ESRGAN |
| Real-ESRGAN x2plus / x4plus | GAN | x2, x4 | x2: 16,703,171, x4: 16,697,987 | 694 | https://github.com/xinntao/Real-ESRGAN |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | GAN | x4 | x4: 16,697,987 | 1219 | https://github.com/Tencent/Real-SR |

Timing: NVIDIA GeForce RTX 5050 Laptop GPU, float32, one tile at a time, median over the tiles after the first.
