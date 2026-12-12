# Benchmark results

Protocol v0.1 (`satsr/protocol.py`), `python -m satsr.run --split test --degradations sensor real_ms`, commit `53c7354a2d` (uncommitted changes), 2026-12-12T15:08:12Z.

**Test set `test`:** 44 tiles of 1000x1000 px at 0.5 m from Maxar Open Data Program (CC BY-NC 4.0); events: Libya-Floods-Sept-2023, Morocco-Earthquake-Sept-2023. Every tile holds at least 20 building footprints. No training tile comes from these places. x2, x4 and x10 therefore mean 1 m, 2 m and 5 m inputs.

## Quality, sensor degradation (primary)

Gaussian PSF (sigma = 0.39 x scale HR px, total MTF 0.30 at LR Nyquist) then box average over each s x s block (cv2.INTER_AREA), uint8.

### x2

| Method | PSNR (dB) | SSIM | LPIPS ↓ | ERGAS ↓ | SAM (°) ↓ | LR-consistency PSNR (dB) | PSNR gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 29.95 | 0.8510 | 0.2976 | 3.36 | 0.50 | 39.13 | - |
| Lanczos-4 (OpenCV) | 30.15 | 0.8578 | 0.3004 | 3.28 | 0.50 | 39.16 | +0.20 [+0.18, +0.23] |
| IMDN, DIV2K weights (off the shelf) | 31.78 | 0.8935 | 0.1941 | 2.71 | 0.45 | 41.47 | +1.83 [+1.60, +2.01] |
| IMDN, DIV2K weights, cascaded x2 steps | 31.78 | 0.8935 | 0.1941 | 2.71 | 0.45 | 41.47 | +1.83 [+1.60, +2.01] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 33.82 | 0.9255 | 0.1288 | 2.13 | 0.37 | 69.35 | +3.86 [+3.35, +4.24] |
| SwinIR-M, classical (DF2K) | 31.96 | 0.8966 | 0.1842 | 2.65 | 0.44 | 41.47 | +2.02 [+1.77, +2.21] |
| HAT, ImageNet-pretrained | 32.05 | 0.8984 | 0.1776 | 2.62 | 0.44 | 41.50 | +2.12 [+1.86, +2.32] |
| Real-ESRGAN x2plus / x4plus | 27.07 | 0.7735 | 0.1793 | 4.65 | 1.55 | 33.30 | -2.73 [-3.18, -2.14] |

### x4

| Method | PSNR (dB) | SSIM | LPIPS ↓ | ERGAS ↓ | SAM (°) ↓ | LR-consistency PSNR (dB) | PSNR gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 25.81 | 0.6723 | 0.5574 | 2.71 | 0.84 | 36.95 | - |
| Lanczos-4 (OpenCV) | 25.94 | 0.6798 | 0.5546 | 2.67 | 0.83 | 37.03 | +0.13 [+0.11, +0.14] |
| IMDN, DIV2K weights (off the shelf) | 26.88 | 0.7221 | 0.4585 | 2.39 | 0.78 | 39.06 | +1.08 [+1.00, +1.15] |
| IMDN, DIV2K weights, cascaded x2 steps | 27.04 | 0.7284 | 0.4374 | 2.35 | 0.78 | 39.36 | +1.24 [+1.14, +1.32] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 28.29 | 0.7790 | 0.3565 | 2.03 | 0.66 | 57.59 | +2.50 [+2.28, +2.68] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 26.57 | 0.7199 | 0.4114 | 2.48 | 0.94 | 37.16 | +0.77 [+0.64, +0.89] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 27.97 | 0.7672 | 0.3755 | 2.11 | 0.73 | 49.36 | +2.17 [+1.97, +2.36] |
| SwinIR-M, classical (DF2K) | 27.09 | 0.7314 | 0.4389 | 2.33 | 0.77 | 39.12 | +1.30 [+1.20, +1.38] |
| SwinIR-M, real-world degradations, PSNR loss | 26.56 | 0.7294 | 0.4067 | 2.46 | 2.17 | 36.25 | +0.74 [+0.41, +1.07] |
| HAT, ImageNet-pretrained | 27.13 | 0.7335 | 0.4336 | 2.32 | 0.77 | 39.07 | +1.34 [+1.25, +1.43] |
| Real-ESRNet x4plus (no GAN loss) | 26.81 | 0.7397 | 0.3828 | 2.40 | 1.62 | 38.47 | +1.03 [+0.79, +1.26] |
| Real-ESRGAN x2plus / x4plus | 24.31 | 0.6277 | 0.2544 | 3.24 | 1.85 | 33.05 | -1.40 [-1.81, -0.93] |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 26.55 | 0.7081 | 0.3248 | 2.49 | 1.15 | 36.93 | +0.75 [+0.61, +0.85] |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 20.16 | 0.5315 | 0.3099 | 5.17 | 2.35 | 29.31 | -5.59 [-6.18, -4.95] |

### x10

| Method | PSNR (dB) | SSIM | LPIPS ↓ | ERGAS ↓ | SAM (°) ↓ | LR-consistency PSNR (dB) | PSNR gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 22.12 | 0.4934 | 0.8141 | 1.65 | 1.49 | 35.40 | - |
| Lanczos-4 (OpenCV) | 22.20 | 0.4963 | 0.8130 | 1.63 | 1.47 | 35.56 | +0.08 [+0.07, +0.09] |
| IMDN, DIV2K weights (off the shelf) | 22.85 | 0.5232 | 0.7220 | 1.52 | 1.37 | 37.89 | +0.73 [+0.69, +0.77] |
| IMDN, DIV2K weights, cascaded x2 steps | 22.93 | 0.5266 | 0.7083 | 1.50 | 1.37 | 38.10 | +0.81 [+0.77, +0.85] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 23.57 | 0.5586 | 0.6249 | 1.40 | 1.22 | 48.93 | +1.45 [+1.39, +1.52] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 22.65 | 0.5171 | 0.7451 | 1.55 | 1.41 | 36.62 | +0.53 [+0.47, +0.60] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 23.46 | 0.5489 | 0.6515 | 1.42 | 1.30 | 47.11 | +1.34 [+1.27, +1.39] |
| SwinIR-M, classical (DF2K) | 22.98 | 0.5310 | 0.7010 | 1.49 | 1.34 | 37.86 | +0.87 [+0.80, +0.96] |
| SwinIR-M, real-world degradations, PSNR loss | 22.84 | 0.5300 | 0.6628 | 1.52 | 2.33 | 36.11 | +0.71 [+0.62, +0.78] |
| HAT, ImageNet-pretrained | 23.03 | 0.5336 | 0.7038 | 1.49 | 1.33 | 37.93 | +0.92 [+0.84, +0.99] |
| Real-ESRNet x4plus (no GAN loss) | 22.92 | 0.5318 | 0.6522 | 1.50 | 1.92 | 38.23 | +0.80 [+0.72, +0.86] |
| Real-ESRGAN x2plus / x4plus | 21.47 | 0.4641 | 0.5574 | 1.78 | 2.13 | 32.36 | -0.60 [-0.76, -0.46] |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 22.71 | 0.5154 | 0.6534 | 1.54 | 1.67 | 35.92 | +0.59 [+0.52, +0.66] |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 17.80 | 0.4001 | 0.5563 | 2.70 | 3.31 | 27.64 | -4.26 [-4.71, -3.86] |

## Quality, real satellite inputs (`real_ms`)

not simulated: the satellite's own multispectral R, G, B bands (GeoEye-1, WorldView-3/4, native 1.3-1.7 m) area-resampled onto the tile's footprint at 2 m (x4) or 5 m (x10), colours histogram-matched per band to the reference (satsr/realpairs.py).

The LR-consistency column below is measured against the simulated sensor model, not the real sensor, so for these inputs it says how well an output fits that model and nothing about the real input. Do not read it as a quality score here.

### x4

| Method | PSNR (dB) | SSIM | LPIPS ↓ | ERGAS ↓ | SAM (°) ↓ | LR-consistency PSNR (dB) | PSNR gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 25.38 | 0.6806 | 0.5594 | 2.82 | 1.26 | 34.26 | - |
| Lanczos-4 (OpenCV) | 25.51 | 0.6879 | 0.5638 | 2.78 | 1.27 | 34.45 | +0.13 [+0.11, +0.15] |
| IMDN, DIV2K weights (off the shelf) | 25.93 | 0.7194 | 0.4535 | 2.65 | 1.41 | 36.70 | +0.55 [+0.49, +0.61] |
| IMDN, DIV2K weights, cascaded x2 steps | 25.91 | 0.7209 | 0.4478 | 2.65 | 1.45 | 37.07 | +0.52 [+0.46, +0.58] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 24.27 | 0.7033 | 0.4134 | 3.21 | 1.92 | 49.85 | -1.21 [-1.42, -1.00] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 26.04 | 0.7279 | 0.4135 | 2.60 | 1.21 | 34.29 | +0.70 [+0.49, +0.90] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 26.09 | 0.7302 | 0.4049 | 2.59 | 1.20 | 34.51 | +0.73 [+0.56, +0.90] |
| SwinIR-M, classical (DF2K) | 25.94 | 0.7238 | 0.4460 | 2.64 | 1.43 | 36.82 | +0.56 [+0.49, +0.64] |
| SwinIR-M, real-world degradations, PSNR loss | 24.90 | 0.7047 | 0.4272 | 2.94 | 2.55 | 35.29 | -0.52 [-0.77, -0.26] |
| HAT, ImageNet-pretrained | 25.94 | 0.7240 | 0.4463 | 2.64 | 1.46 | 36.76 | +0.56 [+0.49, +0.64] |
| Real-ESRNet x4plus (no GAN loss) | 25.21 | 0.7117 | 0.4065 | 2.85 | 1.91 | 36.65 | -0.17 [-0.36, +0.03] |
| Real-ESRGAN x2plus / x4plus | 23.47 | 0.6198 | 0.2735 | 3.51 | 2.10 | 31.32 | -1.85 [-2.21, -1.42] |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 25.32 | 0.6846 | 0.2905 | 2.83 | 1.69 | 34.57 | -0.07 [-0.33, +0.12] |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 17.84 | 0.4443 | 0.3734 | 6.69 | 4.48 | 27.90 | -7.66 [-8.09, -7.25] |

### x10

| Method | PSNR (dB) | SSIM | LPIPS ↓ | ERGAS ↓ | SAM (°) ↓ | LR-consistency PSNR (dB) | PSNR gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 22.33 | 0.5125 | 0.7725 | 1.60 | 1.60 | 30.74 | - |
| Lanczos-4 (OpenCV) | 22.37 | 0.5132 | 0.7762 | 1.60 | 1.61 | 31.03 | +0.03 [+0.02, +0.04] |
| IMDN, DIV2K weights (off the shelf) | 22.21 | 0.5355 | 0.5966 | 1.63 | 1.70 | 34.30 | -0.20 [-0.36, -0.07] |
| IMDN, DIV2K weights, cascaded x2 steps | 21.98 | 0.5284 | 0.5978 | 1.68 | 1.73 | 34.52 | -0.47 [-0.76, -0.28] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 19.44 | 0.4884 | 0.6391 | 2.24 | 2.82 | 37.56 | -3.02 [-3.31, -2.77] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 22.89 | 0.5515 | 0.6358 | 1.50 | 1.54 | 32.48 | +0.55 [+0.45, +0.65] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 22.92 | 0.5521 | 0.6320 | 1.50 | 1.53 | 32.92 | +0.57 [+0.47, +0.65] |
| SwinIR-M, classical (DF2K) | 21.77 | 0.5372 | 0.5504 | 1.71 | 1.77 | 33.81 | -0.65 [-0.96, -0.42] |
| SwinIR-M, real-world degradations, PSNR loss | 22.34 | 0.5286 | 0.6458 | 1.60 | 2.56 | 31.08 | -0.01 [-0.06, +0.04] |
| HAT, ImageNet-pretrained | 21.96 | 0.5465 | 0.5575 | 1.67 | 1.92 | 34.32 | -0.40 [-0.52, -0.31] |
| Real-ESRNet x4plus (no GAN loss) | 22.39 | 0.5294 | 0.6418 | 1.59 | 2.12 | 31.83 | +0.05 [-0.02, +0.12] |
| Real-ESRGAN x2plus / x4plus | 21.06 | 0.4670 | 0.5524 | 1.85 | 2.31 | 28.73 | -1.23 [-1.40, -1.07] |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 18.98 | 0.3560 | 0.5914 | 2.36 | 3.26 | 31.23 | -3.46 [-3.74, -3.18] |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 16.18 | 0.3498 | 0.5903 | 3.21 | 5.09 | 25.69 | -6.23 [-6.75, -5.82] |

## Building detection on the outputs

Can the buildings still be found? Each frozen building detector runs on every output and on the real 0.5 m image of the same tile; its mask on the real image is the reference. **Mask F1** compares the output's building mask with that reference, pixel by pixel. **Outlined** is the share of footprints the detector outlines on the real image that it still outlines on the output: its mask covers the footprint and stays mostly off the ground within 4 m of it, so a blob over a whole block does not count. **Invented** counts building-sized regions (≥20 m²) the detector reports on the output where the real image has none. Full definitions: `protocol.BUILDINGS`.

### Detector for real 0.5 m images (`hr`)

U-Net, ResNet-34 encoder (torchvision ImageNet weights), trained only on real 0.5 m train tiles against the footprints, then frozen: does the output look enough like a real 0.5 m image for a detector built for such images?.

On the real tiles it matches the footprints with F1 0.48 (the footprints miss some buildings, so this understates it) and outlines 507 of 1510 small, 1196 of 1503 medium, 565 of 621 large footprints: the buildings an output is asked to keep outlined. Median footprint offset corrected: 5.7 m.

#### x2, sensor degradation (`sensor`), `hr` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.449 | 0.976 | 0.303 | 0.42 | 0.37 | 0.17 | 1.8 | - |
| Lanczos-4 (OpenCV) | 0.486 | 0.977 | 0.335 | 0.46 | 0.42 | 0.21 | 1.9 | +0.037 [+0.032, +0.043] |
| IMDN, DIV2K weights (off the shelf) | 0.810 | 0.957 | 0.712 | 0.81 | 0.85 | 0.82 | 6.0 | +0.343 [+0.284, +0.399] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.810 | 0.957 | 0.712 | 0.81 | 0.85 | 0.82 | 6.0 | +0.343 [+0.284, +0.399] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.908 | 0.864 | 0.961 | 0.90 | 0.96 | 0.98 | 26.1 | +0.434 [+0.341, +0.529] |
| SwinIR-M, classical (DF2K) | 0.836 | 0.952 | 0.751 | 0.84 | 0.87 | 0.85 | 5.4 | +0.366 [+0.299, +0.435] |
| HAT, ImageNet-pretrained | 0.837 | 0.954 | 0.753 | 0.84 | 0.87 | 0.86 | 5.4 | +0.368 [+0.300, +0.437] |
| Real-ESRGAN x2plus / x4plus | 0.734 | 0.620 | 0.934 | 0.83 | 0.90 | 0.98 | 90.1 | +0.258 [+0.162, +0.348] |

#### x4, sensor degradation (`sensor`), `hr` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.016 | 0.954 (10 empty) | 0.008 | 0.01 | 0.00 | 0.00 | 0.3 | - |
| Lanczos-4 (OpenCV) | 0.019 | 0.983 (9 empty) | 0.010 | 0.01 | 0.01 | 0.00 | 0.0 | +0.003 [+0.001, +0.004] |
| IMDN, DIV2K weights (off the shelf) | 0.213 | 0.960 (2 empty) | 0.127 | 0.19 | 0.15 | 0.04 | 1.8 | +0.213 [+0.141, +0.290] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.289 | 0.956 (2 empty) | 0.181 | 0.27 | 0.24 | 0.09 | 2.8 | +0.289 [+0.196, +0.378] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.736 | 0.843 | 0.681 | 0.73 | 0.82 | 0.80 | 41.1 | +0.720 [+0.652, +0.769] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.327 | 0.958 (1 empty) | 0.208 | 0.24 | 0.30 | 0.15 | 3.8 | +0.325 [+0.232, +0.410] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.616 | 0.909 | 0.481 | 0.62 | 0.67 | 0.54 | 18.2 | +0.610 [+0.524, +0.672] |
| SwinIR-M, classical (DF2K) | 0.308 | 0.962 (2 empty) | 0.193 | 0.27 | 0.24 | 0.09 | 2.0 | +0.305 [+0.215, +0.383] |
| SwinIR-M, real-world degradations, PSNR loss | 0.672 | 0.742 | 0.651 | 0.56 | 0.69 | 0.66 | 77.4 | +0.650 [+0.612, +0.684] |
| HAT, ImageNet-pretrained | 0.323 | 0.966 (1 empty) | 0.204 | 0.30 | 0.25 | 0.10 | 1.8 | +0.316 [+0.222, +0.399] |
| Real-ESRNet x4plus (no GAN loss) | 0.702 | 0.762 | 0.666 | 0.61 | 0.73 | 0.68 | 53.2 | +0.685 [+0.657, +0.711] |
| Real-ESRGAN x2plus / x4plus | 0.658 | 0.596 | 0.774 | 0.67 | 0.80 | 0.88 | 76.8 | +0.628 [+0.571, +0.678] |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.150 | 0.964 (2 empty) | 0.086 | 0.12 | 0.07 | 0.01 | 0.6 | +0.149 [+0.088, +0.211] |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.532 | 0.431 | 0.825 | 0.68 | 0.80 | 0.91 | 233.4 | +0.512 [+0.401, +0.617] |

#### x10, sensor degradation (`sensor`), `hr` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.000 | - | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | - |
| Lanczos-4 (OpenCV) | 0.000 | - | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 [+0.000, +0.000] |
| IMDN, DIV2K weights (off the shelf) | 0.000 | 0.878 (42 empty) | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 [+0.000, +0.001] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.001 | 0.995 (41 empty) | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.001 [+0.000, +0.002] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.025 | 0.942 (5 empty) | 0.013 | 0.02 | 0.01 | 0.00 | 0.1 | +0.030 [+0.013, +0.049] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.000 | - | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 [+0.000, +0.000] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.002 | 0.990 (31 empty) | 0.001 | 0.00 | 0.00 | 0.00 | 0.0 | +0.002 [+0.000, +0.004] |
| SwinIR-M, classical (DF2K) | 0.001 | 0.765 (39 empty) | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 [+0.000, +0.001] |
| SwinIR-M, real-world degradations, PSNR loss | 0.003 | 0.916 (32 empty) | 0.001 | 0.00 | 0.00 | 0.00 | 0.0 | +0.005 [+0.001, +0.011] |
| HAT, ImageNet-pretrained | 0.000 | 1.000 (43 empty) | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 [+0.000, +0.000] |
| Real-ESRNet x4plus (no GAN loss) | 0.003 | 0.952 (33 empty) | 0.002 | 0.00 | 0.00 | 0.00 | 0.0 | +0.005 [+0.001, +0.012] |
| Real-ESRGAN x2plus / x4plus | 0.044 | 0.749 (3 empty) | 0.023 | 0.03 | 0.02 | 0.00 | 4.4 | +0.055 [+0.038, +0.080] |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.003 | 0.869 (24 empty) | 0.001 | 0.00 | 0.00 | 0.00 | 0.1 | +0.003 [+0.001, +0.007] |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.308 | 0.592 | 0.223 | 0.31 | 0.29 | 0.12 | 108.6 | +0.304 [+0.235, +0.364] |

#### x4, real satellite inputs (`real_ms`), `hr` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.036 | 0.936 (3 empty) | 0.019 | 0.03 | 0.01 | 0.00 | 1.1 | - |
| Lanczos-4 (OpenCV) | 0.043 | 0.950 (3 empty) | 0.022 | 0.04 | 0.02 | 0.00 | 1.0 | +0.005 [+0.000, +0.008] |
| IMDN, DIV2K weights (off the shelf) | 0.517 | 0.898 | 0.376 | 0.52 | 0.55 | 0.45 | 12.5 | +0.502 [+0.436, +0.554] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.551 | 0.885 | 0.414 | 0.57 | 0.59 | 0.52 | 16.4 | +0.537 [+0.472, +0.592] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.708 | 0.736 | 0.696 | 0.77 | 0.85 | 0.85 | 92.9 | +0.672 [+0.617, +0.728] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.459 | 0.927 | 0.320 | 0.47 | 0.53 | 0.38 | 9.8 | +0.438 [+0.358, +0.511] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.529 | 0.918 | 0.381 | 0.53 | 0.58 | 0.44 | 13.0 | +0.504 [+0.448, +0.556] |
| SwinIR-M, classical (DF2K) | 0.589 | 0.879 | 0.457 | 0.61 | 0.61 | 0.55 | 15.3 | +0.566 [+0.501, +0.624] |
| SwinIR-M, real-world degradations, PSNR loss | 0.674 | 0.741 | 0.639 | 0.59 | 0.73 | 0.72 | 77.6 | +0.632 [+0.585, +0.678] |
| HAT, ImageNet-pretrained | 0.557 | 0.885 | 0.425 | 0.62 | 0.60 | 0.56 | 13.4 | +0.534 [+0.449, +0.611] |
| Real-ESRNet x4plus (no GAN loss) | 0.688 | 0.742 | 0.655 | 0.63 | 0.73 | 0.70 | 60.7 | +0.653 [+0.626, +0.682] |
| Real-ESRGAN x2plus / x4plus | 0.655 | 0.601 | 0.757 | 0.70 | 0.83 | 0.87 | 80.5 | +0.600 [+0.537, +0.657] |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.536 | 0.895 | 0.403 | 0.53 | 0.50 | 0.47 | 9.8 | +0.525 [+0.447, +0.598] |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.498 | 0.413 | 0.741 | 0.64 | 0.74 | 0.85 | 271.8 | +0.450 [+0.332, +0.561] |

#### x10, real satellite inputs (`real_ms`), `hr` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.000 | - | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | - |
| Lanczos-4 (OpenCV) | 0.000 | - | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 [+0.000, +0.000] |
| IMDN, DIV2K weights (off the shelf) | 0.097 | 0.861 (3 empty) | 0.053 | 0.07 | 0.06 | 0.01 | 5.4 | +0.118 [+0.069, +0.169] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.187 | 0.800 (2 empty) | 0.115 | 0.10 | 0.12 | 0.04 | 16.9 | +0.205 [+0.134, +0.271] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.217 | 0.674 | 0.134 | 0.17 | 0.14 | 0.03 | 42.1 | +0.225 [+0.168, +0.275] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.010 | 0.905 (9 empty) | 0.005 | 0.01 | 0.00 | 0.00 | 0.0 | +0.011 [+0.006, +0.017] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.009 | 0.934 (12 empty) | 0.005 | 0.01 | 0.00 | 0.00 | 0.0 | +0.010 [+0.005, +0.015] |
| SwinIR-M, classical (DF2K) | 0.331 | 0.745 (1 empty) | 0.226 | 0.18 | 0.28 | 0.19 | 32.2 | +0.333 [+0.265, +0.381] |
| SwinIR-M, real-world degradations, PSNR loss | 0.004 | 0.868 (20 empty) | 0.002 | 0.00 | 0.00 | 0.00 | 0.0 | +0.006 [+0.001, +0.015] |
| HAT, ImageNet-pretrained | 0.190 | 0.863 (2 empty) | 0.111 | 0.11 | 0.14 | 0.02 | 9.6 | +0.196 [+0.148, +0.234] |
| Real-ESRNet x4plus (no GAN loss) | 0.004 | 0.888 (27 empty) | 0.002 | 0.00 | 0.00 | 0.00 | 0.1 | +0.005 [+0.001, +0.010] |
| Real-ESRGAN x2plus / x4plus | 0.051 | 0.761 (2 empty) | 0.027 | 0.03 | 0.02 | 0.00 | 4.8 | +0.059 [+0.039, +0.082] |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.354 | 0.639 | 0.264 | 0.25 | 0.37 | 0.31 | 88.8 | +0.365 [+0.282, +0.427] |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.270 | 0.482 | 0.200 | 0.23 | 0.20 | 0.10 | 174.8 | +0.267 [+0.223, +0.308] |

### Detector trained on real and blurred images (`robust`)

the same network trained on the same tiles and, 60% of the time, on their simulated-sensor (x2, x4, x10) or real multispectral (x4, x10) inputs bicubic-upscaled to 0.5 m, against the same 0.5 m footprints: how much building information does the output carry? On the bicubic output this is the detect-directly-from-low-resolution baseline; having trained on bicubic upscales, it slightly favours them over sharper outputs.

On the real tiles it matches the footprints with F1 0.46 (the footprints miss some buildings, so this understates it) and outlines 474 of 1510 small, 1116 of 1503 medium, 524 of 621 large footprints: the buildings an output is asked to keep outlined. Median footprint offset corrected: 5.7 m.

#### x2, sensor degradation (`sensor`), `robust` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.838 | 0.929 | 0.770 | 0.84 | 0.89 | 0.91 | 12.6 | - |
| Lanczos-4 (OpenCV) | 0.846 | 0.932 | 0.780 | 0.84 | 0.90 | 0.91 | 12.6 | +0.007 [+0.006, +0.009] |
| IMDN, DIV2K weights (off the shelf) | 0.909 | 0.922 | 0.900 | 0.91 | 0.96 | 0.97 | 14.2 | +0.064 [+0.049, +0.081] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.909 | 0.922 | 0.900 | 0.91 | 0.96 | 0.97 | 14.2 | +0.064 [+0.049, +0.081] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.935 | 0.897 | 0.977 | 0.93 | 0.98 | 1.00 | 19.8 | +0.087 [+0.064, +0.112] |
| SwinIR-M, classical (DF2K) | 0.913 | 0.919 | 0.910 | 0.91 | 0.96 | 0.98 | 14.8 | +0.067 [+0.052, +0.085] |
| HAT, ImageNet-pretrained | 0.914 | 0.922 | 0.909 | 0.91 | 0.96 | 0.98 | 13.8 | +0.069 [+0.053, +0.086] |
| Real-ESRGAN x2plus / x4plus | 0.798 | 0.692 | 0.964 | 0.81 | 0.93 | 1.00 | 69.0 | -0.051 [-0.073, -0.030] |

#### x4, sensor degradation (`sensor`), `robust` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.647 | 0.856 | 0.542 | 0.56 | 0.75 | 0.73 | 30.9 | - |
| Lanczos-4 (OpenCV) | 0.646 | 0.867 | 0.539 | 0.55 | 0.75 | 0.72 | 27.1 | -0.001 [-0.008, +0.004] |
| IMDN, DIV2K weights (off the shelf) | 0.756 | 0.847 | 0.700 | 0.74 | 0.86 | 0.87 | 33.9 | +0.103 [+0.081, +0.128] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.772 | 0.833 | 0.733 | 0.75 | 0.88 | 0.90 | 39.3 | +0.117 [+0.091, +0.145] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.814 | 0.766 | 0.880 | 0.84 | 0.94 | 0.97 | 62.4 | +0.156 [+0.123, +0.193] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.729 | 0.828 | 0.670 | 0.64 | 0.81 | 0.81 | 39.2 | +0.077 [+0.058, +0.099] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.800 | 0.804 | 0.806 | 0.79 | 0.91 | 0.92 | 52.1 | +0.142 [+0.111, +0.176] |
| SwinIR-M, classical (DF2K) | 0.784 | 0.840 | 0.748 | 0.76 | 0.87 | 0.91 | 34.6 | +0.126 [+0.098, +0.159] |
| SwinIR-M, real-world degradations, PSNR loss | 0.711 | 0.644 | 0.830 | 0.61 | 0.83 | 0.92 | 105.8 | +0.043 [+0.005, +0.084] |
| HAT, ImageNet-pretrained | 0.787 | 0.842 | 0.752 | 0.77 | 0.88 | 0.90 | 34.1 | +0.129 [+0.101, +0.162] |
| Real-ESRNet x4plus (no GAN loss) | 0.735 | 0.653 | 0.872 | 0.71 | 0.89 | 0.96 | 96.3 | +0.067 [+0.033, +0.110] |
| Real-ESRGAN x2plus / x4plus | 0.717 | 0.656 | 0.826 | 0.66 | 0.87 | 0.93 | 69.4 | +0.044 [-0.013, +0.111] |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.713 | 0.920 | 0.598 | 0.65 | 0.81 | 0.79 | 13.8 | +0.066 [+0.041, +0.093] |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.579 | 0.470 | 0.866 | 0.67 | 0.84 | 0.94 | 175.5 | -0.081 [-0.149, -0.018] |

#### x10, sensor degradation (`sensor`), `robust` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.433 | 0.764 | 0.336 | 0.31 | 0.46 | 0.46 | 36.5 | - |
| Lanczos-4 (OpenCV) | 0.442 | 0.765 | 0.346 | 0.34 | 0.48 | 0.49 | 39.8 | +0.009 [+0.006, +0.011] |
| IMDN, DIV2K weights (off the shelf) | 0.529 | 0.742 | 0.449 | 0.47 | 0.65 | 0.65 | 49.2 | +0.095 [+0.076, +0.122] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.533 | 0.748 | 0.453 | 0.45 | 0.65 | 0.65 | 49.9 | +0.100 [+0.081, +0.125] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.625 | 0.646 | 0.632 | 0.64 | 0.82 | 0.84 | 98.8 | +0.185 [+0.115, +0.278] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.504 | 0.744 | 0.418 | 0.44 | 0.60 | 0.62 | 48.0 | +0.070 [+0.055, +0.088] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.591 | 0.678 | 0.554 | 0.51 | 0.75 | 0.77 | 78.8 | +0.154 [+0.097, +0.236] |
| SwinIR-M, classical (DF2K) | 0.545 | 0.757 | 0.462 | 0.49 | 0.68 | 0.67 | 48.4 | +0.111 [+0.090, +0.138] |
| SwinIR-M, real-world degradations, PSNR loss | 0.547 | 0.568 | 0.563 | 0.48 | 0.68 | 0.78 | 115.2 | +0.102 [+0.008, +0.216] |
| HAT, ImageNet-pretrained | 0.547 | 0.766 | 0.461 | 0.49 | 0.68 | 0.67 | 44.0 | +0.113 [+0.092, +0.139] |
| Real-ESRNet x4plus (no GAN loss) | 0.568 | 0.602 | 0.566 | 0.53 | 0.74 | 0.81 | 93.3 | +0.125 [+0.054, +0.223] |
| Real-ESRGAN x2plus / x4plus | 0.520 | 0.621 | 0.473 | 0.46 | 0.65 | 0.69 | 64.7 | +0.076 [+0.024, +0.142] |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.421 | 0.817 | 0.320 | 0.32 | 0.52 | 0.50 | 30.4 | -0.019 [-0.040, +0.002] |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.451 | 0.367 | 0.713 | 0.63 | 0.78 | 0.87 | 347.3 | +0.010 [-0.101, +0.110] |

#### x4, real satellite inputs (`real_ms`), `robust` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.649 | 0.886 | 0.534 | 0.56 | 0.77 | 0.76 | 22.0 | - |
| Lanczos-4 (OpenCV) | 0.641 | 0.900 | 0.522 | 0.54 | 0.76 | 0.75 | 16.7 | -0.006 [-0.015, +0.001] |
| IMDN, DIV2K weights (off the shelf) | 0.771 | 0.815 | 0.750 | 0.81 | 0.92 | 0.93 | 42.0 | +0.120 [+0.085, +0.163] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.774 | 0.801 | 0.767 | 0.81 | 0.92 | 0.94 | 45.9 | +0.121 [+0.084, +0.166] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.746 | 0.691 | 0.830 | 0.78 | 0.91 | 0.96 | 91.8 | +0.085 [+0.040, +0.138] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.745 | 0.802 | 0.714 | 0.73 | 0.87 | 0.88 | 44.7 | +0.090 [+0.065, +0.119] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.762 | 0.782 | 0.757 | 0.77 | 0.88 | 0.91 | 53.5 | +0.103 [+0.069, +0.144] |
| SwinIR-M, classical (DF2K) | 0.783 | 0.797 | 0.792 | 0.82 | 0.93 | 0.95 | 37.2 | +0.129 [+0.091, +0.174] |
| SwinIR-M, real-world degradations, PSNR loss | 0.697 | 0.638 | 0.805 | 0.66 | 0.86 | 0.93 | 105.5 | +0.026 [-0.024, +0.074] |
| HAT, ImageNet-pretrained | 0.780 | 0.807 | 0.777 | 0.83 | 0.92 | 0.95 | 37.3 | +0.128 [+0.092, +0.172] |
| Real-ESRNet x4plus (no GAN loss) | 0.713 | 0.631 | 0.854 | 0.71 | 0.90 | 0.95 | 106.5 | +0.042 [-0.002, +0.086] |
| Real-ESRGAN x2plus / x4plus | 0.714 | 0.649 | 0.828 | 0.72 | 0.88 | 0.94 | 74.6 | +0.037 [-0.029, +0.101] |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.765 | 0.861 | 0.708 | 0.77 | 0.88 | 0.91 | 21.4 | +0.115 [+0.084, +0.153] |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.544 | 0.448 | 0.800 | 0.66 | 0.79 | 0.89 | 206.0 | -0.127 [-0.205, -0.055] |

#### x10, real satellite inputs (`real_ms`), `robust` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.521 | 0.705 | 0.454 | 0.42 | 0.62 | 0.64 | 70.9 | - |
| Lanczos-4 (OpenCV) | 0.525 | 0.701 | 0.461 | 0.41 | 0.63 | 0.64 | 75.2 | +0.004 [-0.001, +0.008] |
| IMDN, DIV2K weights (off the shelf) | 0.595 | 0.583 | 0.652 | 0.58 | 0.81 | 0.88 | 138.3 | +0.072 [+0.010, +0.141] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.592 | 0.577 | 0.655 | 0.53 | 0.78 | 0.85 | 130.2 | +0.070 [+0.025, +0.129] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.551 | 0.499 | 0.657 | 0.57 | 0.76 | 0.88 | 225.9 | +0.027 [-0.035, +0.110] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.598 | 0.663 | 0.579 | 0.48 | 0.75 | 0.81 | 84.1 | +0.076 [+0.038, +0.126] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.599 | 0.663 | 0.576 | 0.50 | 0.75 | 0.81 | 83.5 | +0.074 [+0.029, +0.134] |
| SwinIR-M, classical (DF2K) | 0.607 | 0.582 | 0.677 | 0.57 | 0.79 | 0.88 | 122.1 | +0.085 [+0.042, +0.144] |
| SwinIR-M, real-world degradations, PSNR loss | 0.558 | 0.581 | 0.574 | 0.44 | 0.70 | 0.77 | 112.2 | +0.026 [-0.040, +0.109] |
| HAT, ImageNet-pretrained | 0.621 | 0.622 | 0.654 | 0.55 | 0.78 | 0.82 | 101.2 | +0.099 [+0.052, +0.165] |
| Real-ESRNet x4plus (no GAN loss) | 0.571 | 0.612 | 0.564 | 0.47 | 0.71 | 0.76 | 86.2 | +0.042 [-0.003, +0.106] |
| Real-ESRGAN x2plus / x4plus | 0.533 | 0.626 | 0.492 | 0.43 | 0.66 | 0.70 | 64.4 | +0.005 [-0.027, +0.043] |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.540 | 0.608 (1 empty) | 0.539 | 0.46 | 0.67 | 0.79 | 114.9 | +0.011 [-0.024, +0.050] |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.413 | 0.331 | 0.676 | 0.58 | 0.75 | 0.86 | 444.1 | -0.121 [-0.208, -0.048] |

## Degradation sensitivity (PSNR, dB)

Same tiles and methods; only the operator that makes the LR input changes.

| Scale | Method | sensor | real_ms |
|:---:|:---|---:|---:|
| x2 | Bicubic (OpenCV) | 29.95 | - |
| x2 | Lanczos-4 (OpenCV) | 30.15 | - |
| x2 | IMDN, DIV2K weights (off the shelf) | 31.78 | - |
| x2 | IMDN, DIV2K weights, cascaded x2 steps | 31.78 | - |
| x2 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 33.82 | - |
| x2 | SwinIR-M, classical (DF2K) | 31.96 | - |
| x2 | HAT, ImageNet-pretrained | 32.05 | - |
| x2 | Real-ESRGAN x2plus / x4plus | 27.07 | - |
| x4 | Bicubic (OpenCV) | 25.81 | 25.38 |
| x4 | Lanczos-4 (OpenCV) | 25.94 | 25.51 |
| x4 | IMDN, DIV2K weights (off the shelf) | 26.88 | 25.93 |
| x4 | IMDN, DIV2K weights, cascaded x2 steps | 27.04 | 25.91 |
| x4 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 28.29 | 24.27 |
| x4 | IMDN, fine-tuned on real satellite pairs (this repo) | 26.57 | 26.04 |
| x4 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 27.97 | 26.09 |
| x4 | SwinIR-M, classical (DF2K) | 27.09 | 25.94 |
| x4 | SwinIR-M, real-world degradations, PSNR loss | 26.56 | 24.90 |
| x4 | HAT, ImageNet-pretrained | 27.13 | 25.94 |
| x4 | Real-ESRNet x4plus (no GAN loss) | 26.81 | 25.21 |
| x4 | Real-ESRGAN x2plus / x4plus | 24.31 | 23.47 |
| x4 | Real-SR, DF2K model (Tencent, NTIRE 2020) | 26.55 | 25.32 |
| x4 | Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 20.16 | 17.84 |
| x10 | Bicubic (OpenCV) | 22.12 | 22.33 |
| x10 | Lanczos-4 (OpenCV) | 22.20 | 22.37 |
| x10 | IMDN, DIV2K weights (off the shelf) | 22.85 | 22.21 |
| x10 | IMDN, DIV2K weights, cascaded x2 steps | 22.93 | 21.98 |
| x10 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 23.57 | 19.44 |
| x10 | IMDN, fine-tuned on real satellite pairs (this repo) | 22.65 | 22.89 |
| x10 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 23.46 | 22.92 |
| x10 | SwinIR-M, classical (DF2K) | 22.98 | 21.77 |
| x10 | SwinIR-M, real-world degradations, PSNR loss | 22.84 | 22.34 |
| x10 | HAT, ImageNet-pretrained | 23.03 | 21.96 |
| x10 | Real-ESRNet x4plus (no GAN loss) | 22.92 | 22.39 |
| x10 | Real-ESRGAN x2plus / x4plus | 21.47 | 21.06 |
| x10 | Real-SR, DF2K model (Tencent, NTIRE 2020) | 22.71 | 18.98 |
| x10 | Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 17.80 | 16.18 |

## PSNR by test event (sensor, dB)

| Scale | Method | Libya-Floods-Sept-2023 | Morocco-Earthquake-Sept-2023 |
|:---:|:---|---:|---:|
| x2 | Bicubic (OpenCV) | 28.36 (n=14, 2 images) | 30.69 (n=30, 5 images) |
| x2 | Lanczos-4 (OpenCV) | 28.60 (n=14, 2 images) | 30.88 (n=30, 5 images) |
| x2 | IMDN, DIV2K weights (off the shelf) | 30.46 (n=14, 2 images) | 32.39 (n=30, 5 images) |
| x2 | IMDN, DIV2K weights, cascaded x2 steps | 30.46 (n=14, 2 images) | 32.39 (n=30, 5 images) |
| x2 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 32.69 (n=14, 2 images) | 34.35 (n=30, 5 images) |
| x2 | SwinIR-M, classical (DF2K) | 30.63 (n=14, 2 images) | 32.58 (n=30, 5 images) |
| x2 | HAT, ImageNet-pretrained | 30.72 (n=14, 2 images) | 32.67 (n=30, 5 images) |
| x2 | Real-ESRGAN x2plus / x4plus | 25.76 (n=14, 2 images) | 27.68 (n=30, 5 images) |
| x4 | Bicubic (OpenCV) | 24.28 (n=14, 2 images) | 26.53 (n=30, 5 images) |
| x4 | Lanczos-4 (OpenCV) | 24.39 (n=14, 2 images) | 26.66 (n=30, 5 images) |
| x4 | IMDN, DIV2K weights (off the shelf) | 25.31 (n=14, 2 images) | 27.61 (n=30, 5 images) |
| x4 | IMDN, DIV2K weights, cascaded x2 steps | 25.47 (n=14, 2 images) | 27.77 (n=30, 5 images) |
| x4 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 26.59 (n=14, 2 images) | 29.08 (n=30, 5 images) |
| x4 | IMDN, fine-tuned on real satellite pairs (this repo) | 24.87 (n=14, 2 images) | 27.36 (n=30, 5 images) |
| x4 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 26.24 (n=14, 2 images) | 28.78 (n=30, 5 images) |
| x4 | SwinIR-M, classical (DF2K) | 25.51 (n=14, 2 images) | 27.82 (n=30, 5 images) |
| x4 | SwinIR-M, real-world degradations, PSNR loss | 25.43 (n=14, 2 images) | 27.09 (n=30, 5 images) |
| x4 | HAT, ImageNet-pretrained | 25.54 (n=14, 2 images) | 27.87 (n=30, 5 images) |
| x4 | Real-ESRNet x4plus (no GAN loss) | 25.51 (n=14, 2 images) | 27.42 (n=30, 5 images) |
| x4 | Real-ESRGAN x2plus / x4plus | 22.98 (n=14, 2 images) | 24.93 (n=30, 5 images) |
| x4 | Real-SR, DF2K model (Tencent, NTIRE 2020) | 25.05 (n=14, 2 images) | 27.24 (n=30, 5 images) |
| x4 | Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 19.22 (n=14, 2 images) | 20.59 (n=30, 5 images) |
| x10 | Bicubic (OpenCV) | 21.05 (n=14, 2 images) | 22.62 (n=30, 5 images) |
| x10 | Lanczos-4 (OpenCV) | 21.13 (n=14, 2 images) | 22.71 (n=30, 5 images) |
| x10 | IMDN, DIV2K weights (off the shelf) | 21.73 (n=14, 2 images) | 23.37 (n=30, 5 images) |
| x10 | IMDN, DIV2K weights, cascaded x2 steps | 21.82 (n=14, 2 images) | 23.45 (n=30, 5 images) |
| x10 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 22.41 (n=14, 2 images) | 24.11 (n=30, 5 images) |
| x10 | IMDN, fine-tuned on real satellite pairs (this repo) | 21.52 (n=14, 2 images) | 23.18 (n=30, 5 images) |
| x10 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 22.31 (n=14, 2 images) | 24.00 (n=30, 5 images) |
| x10 | SwinIR-M, classical (DF2K) | 21.82 (n=14, 2 images) | 23.53 (n=30, 5 images) |
| x10 | SwinIR-M, real-world degradations, PSNR loss | 21.86 (n=14, 2 images) | 23.30 (n=30, 5 images) |
| x10 | HAT, ImageNet-pretrained | 21.86 (n=14, 2 images) | 23.58 (n=30, 5 images) |
| x10 | Real-ESRNet x4plus (no GAN loss) | 21.87 (n=14, 2 images) | 23.41 (n=30, 5 images) |
| x10 | Real-ESRGAN x2plus / x4plus | 20.37 (n=14, 2 images) | 21.99 (n=30, 5 images) |
| x10 | Real-SR, DF2K model (Tencent, NTIRE 2020) | 21.59 (n=14, 2 images) | 23.23 (n=30, 5 images) |
| x10 | Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 16.79 (n=14, 2 images) | 18.27 (n=30, 5 images) |

## PSNR by test event (real_ms, dB)

| Scale | Method | Libya-Floods-Sept-2023 | Morocco-Earthquake-Sept-2023 |
|:---:|:---|---:|---:|
| x4 | Bicubic (OpenCV) | 23.70 (n=14, 2 images) | 26.17 (n=30, 5 images) |
| x4 | Lanczos-4 (OpenCV) | 23.82 (n=14, 2 images) | 26.30 (n=30, 5 images) |
| x4 | IMDN, DIV2K weights (off the shelf) | 24.22 (n=14, 2 images) | 26.73 (n=30, 5 images) |
| x4 | IMDN, DIV2K weights, cascaded x2 steps | 24.22 (n=14, 2 images) | 26.70 (n=30, 5 images) |
| x4 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 22.94 (n=14, 2 images) | 24.89 (n=30, 5 images) |
| x4 | IMDN, fine-tuned on real satellite pairs (this repo) | 24.03 (n=14, 2 images) | 26.98 (n=30, 5 images) |
| x4 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 24.18 (n=14, 2 images) | 26.98 (n=30, 5 images) |
| x4 | SwinIR-M, classical (DF2K) | 24.21 (n=14, 2 images) | 26.74 (n=30, 5 images) |
| x4 | SwinIR-M, real-world degradations, PSNR loss | 23.61 (n=14, 2 images) | 25.51 (n=30, 5 images) |
| x4 | HAT, ImageNet-pretrained | 24.21 (n=14, 2 images) | 26.74 (n=30, 5 images) |
| x4 | Real-ESRNet x4plus (no GAN loss) | 23.78 (n=14, 2 images) | 25.87 (n=30, 5 images) |
| x4 | Real-ESRGAN x2plus / x4plus | 22.11 (n=14, 2 images) | 24.10 (n=30, 5 images) |
| x4 | Real-SR, DF2K model (Tencent, NTIRE 2020) | 23.85 (n=14, 2 images) | 26.00 (n=30, 5 images) |
| x4 | Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 16.65 (n=14, 2 images) | 18.40 (n=30, 5 images) |
| x10 | Bicubic (OpenCV) | 21.20 (n=14, 2 images) | 22.87 (n=30, 5 images) |
| x10 | Lanczos-4 (OpenCV) | 21.23 (n=14, 2 images) | 22.90 (n=30, 5 images) |
| x10 | IMDN, DIV2K weights (off the shelf) | 21.08 (n=14, 2 images) | 22.74 (n=30, 5 images) |
| x10 | IMDN, DIV2K weights, cascaded x2 steps | 20.74 (n=14, 2 images) | 22.55 (n=30, 5 images) |
| x10 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 18.38 (n=14, 2 images) | 19.94 (n=30, 5 images) |
| x10 | IMDN, fine-tuned on real satellite pairs (this repo) | 21.56 (n=14, 2 images) | 23.51 (n=30, 5 images) |
| x10 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 21.65 (n=14, 2 images) | 23.51 (n=30, 5 images) |
| x10 | SwinIR-M, classical (DF2K) | 20.37 (n=14, 2 images) | 22.43 (n=30, 5 images) |
| x10 | SwinIR-M, real-world degradations, PSNR loss | 21.31 (n=14, 2 images) | 22.82 (n=30, 5 images) |
| x10 | HAT, ImageNet-pretrained | 20.83 (n=14, 2 images) | 22.48 (n=30, 5 images) |
| x10 | Real-ESRNet x4plus (no GAN loss) | 21.32 (n=14, 2 images) | 22.89 (n=30, 5 images) |
| x10 | Real-ESRGAN x2plus / x4plus | 19.95 (n=14, 2 images) | 21.57 (n=30, 5 images) |
| x10 | Real-SR, DF2K model (Tencent, NTIRE 2020) | 18.14 (n=14, 2 images) | 19.37 (n=30, 5 images) |
| x10 | Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 15.47 (n=14, 2 images) | 16.51 (n=30, 5 images) |

## Speed

| Scale | Method | LR -> SR (px) | Device | Precision | Median / p95 (ms) | FPS |
|:---:|:---|:---:|:---:|:---:|---:|---:|
| x2 | Bicubic (OpenCV) | 500x500 -> 1000x1000 | CPU | fp32 | 0.43 / 0.49 | 2348 |
| x2 | Lanczos-4 (OpenCV) | 500x500 -> 1000x1000 | CPU | fp32 | 1.75 / 1.79 | 571 |
| x2 | IMDN, DIV2K weights (off the shelf) | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 82.55 / 118.54 | 12 |
| x2 | IMDN, DIV2K weights (off the shelf) | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 212.23 / 269.03 | 5 |
| x2 | IMDN, DIV2K weights, cascaded x2 steps | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 88.06 / 93.78 | 11 |
| x2 | IMDN, DIV2K weights, cascaded x2 steps | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 207.07 / 276.84 | 5 |
| x2 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 70.42 / 110.66 | 14 |
| x2 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 181.26 / 225.55 | 6 |
| x2 | SwinIR-M, classical (DF2K) | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 4087.41 / 4132.87 | 0 |
| x2 | SwinIR-M, classical (DF2K) | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 7233.34 / 7234.23 | 0 |
| x2 | HAT, ImageNet-pretrained | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 10814.59 / 10818.21 | 0 |
| x2 | HAT, ImageNet-pretrained | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 17417.80 / 17438.30 | 0 |
| x2 | Real-ESRGAN x2plus / x4plus | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 371.57 / 373.17 | 3 |
| x2 | Real-ESRGAN x2plus / x4plus | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 1276.94 / 1282.60 | 1 |
| x4 | Bicubic (OpenCV) | 250x250 -> 1000x1000 | CPU | fp32 | 0.43 / 0.55 | 2307 |
| x4 | Lanczos-4 (OpenCV) | 250x250 -> 1000x1000 | CPU | fp32 | 1.44 / 1.51 | 695 |
| x4 | IMDN, DIV2K weights (off the shelf) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 16.23 / 16.99 | 62 |
| x4 | IMDN, DIV2K weights (off the shelf) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 47.30 / 56.55 | 21 |
| x4 | IMDN, DIV2K weights, cascaded x2 steps | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 105.56 / 106.67 | 10 |
| x4 | IMDN, DIV2K weights, cascaded x2 steps | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 267.97 / 272.06 | 4 |
| x4 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 15.32 / 16.23 | 65 |
| x4 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 37.63 / 72.28 | 27 |
| x4 | IMDN, fine-tuned on real satellite pairs (this repo) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 14.48 / 14.61 | 69 |
| x4 | IMDN, fine-tuned on real satellite pairs (this repo) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 38.34 / 73.85 | 26 |
| x4 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 19.05 / 24.34 | 52 |
| x4 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 37.97 / 73.19 | 26 |
| x4 | SwinIR-M, classical (DF2K) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 880.18 / 929.75 | 1 |
| x4 | SwinIR-M, classical (DF2K) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 1658.80 / 1663.13 | 1 |
| x4 | SwinIR-M, real-world degradations, PSNR loss | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 894.99 / 908.21 | 1 |
| x4 | SwinIR-M, real-world degradations, PSNR loss | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 1709.61 / 1741.21 | 1 |
| x4 | HAT, ImageNet-pretrained | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 2492.95 / 2496.68 | 0 |
| x4 | HAT, ImageNet-pretrained | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 4052.63 / 4053.10 | 0 |
| x4 | Real-ESRNet x4plus (no GAN loss) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 297.08 / 301.07 | 3 |
| x4 | Real-ESRNet x4plus (no GAN loss) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 1106.18 / 1632.15 | 1 |
| x4 | Real-ESRGAN x2plus / x4plus | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 297.57 / 300.71 | 3 |
| x4 | Real-ESRGAN x2plus / x4plus | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 990.86 / 996.63 | 1 |
| x4 | Real-SR, DF2K model (Tencent, NTIRE 2020) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 330.90 / 332.88 | 3 |
| x4 | Real-SR, DF2K model (Tencent, NTIRE 2020) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 1121.99 / 1128.38 | 1 |
| x4 | Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 326.15 / 327.73 | 3 |
| x4 | Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 1114.73 / 1118.47 | 1 |
| x10 | Bicubic (OpenCV) | 100x100 -> 1000x1000 | CPU | fp32 | 0.44 / 0.70 | 2265 |
| x10 | Lanczos-4 (OpenCV) | 100x100 -> 1000x1000 | CPU | fp32 | 1.26 / 1.31 | 793 |
| x10 | IMDN, DIV2K weights (off the shelf) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 3.74 / 3.84 | 267 |
| x10 | IMDN, DIV2K weights (off the shelf) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 8.00 / 8.34 | 125 |
| x10 | IMDN, DIV2K weights, cascaded x2 steps | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 63.81 / 65.03 | 16 |
| x10 | IMDN, DIV2K weights, cascaded x2 steps | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 175.06 / 176.74 | 6 |
| x10 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 3.53 / 3.83 | 283 |
| x10 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 8.35 / 11.71 | 120 |
| x10 | IMDN, fine-tuned on real satellite pairs (this repo) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 3.96 / 4.28 | 252 |
| x10 | IMDN, fine-tuned on real satellite pairs (this repo) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 9.33 / 11.90 | 107 |
| x10 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 3.32 / 3.50 | 301 |
| x10 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 7.56 / 7.61 | 132 |
| x10 | SwinIR-M, classical (DF2K) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 115.91 / 117.23 | 9 |
| x10 | SwinIR-M, classical (DF2K) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 218.39 / 223.07 | 5 |
| x10 | SwinIR-M, real-world degradations, PSNR loss | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 107.54 / 109.26 | 9 |
| x10 | SwinIR-M, real-world degradations, PSNR loss | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 200.22 / 202.57 | 5 |
| x10 | HAT, ImageNet-pretrained | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 308.83 / 310.84 | 3 |
| x10 | HAT, ImageNet-pretrained | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 504.93 / 506.95 | 2 |
| x10 | Real-ESRNet x4plus (no GAN loss) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 45.30 / 46.13 | 22 |
| x10 | Real-ESRNet x4plus (no GAN loss) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 150.85 / 151.51 | 7 |
| x10 | Real-ESRGAN x2plus / x4plus | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 46.08 / 46.86 | 22 |
| x10 | Real-ESRGAN x2plus / x4plus | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 151.88 / 153.54 | 7 |
| x10 | Real-SR, DF2K model (Tencent, NTIRE 2020) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 46.01 / 47.55 | 22 |
| x10 | Real-SR, DF2K model (Tencent, NTIRE 2020) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 155.60 / 157.81 | 6 |
| x10 | Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 45.99 / 46.81 | 22 |
| x10 | Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 154.56 / 156.02 | 6 |

uint8 LR in host memory to uint8 SR in host memory, batch 1, up to 30 timed runs (at least 5, stopping after 20 s) after 5 warm-up runs, `torch.cuda.synchronize()` around each. fp16 is `torch.autocast` with float32 weights. Plain PyTorch eager mode.

## Methods

| Method | Family | Native scales | Steps per target scale | Params | Source |
|:---|:---|:---:|:---|---:|:---|
| Bicubic (OpenCV) | interpolation | any | - | - | - |
| Lanczos-4 (OpenCV) | interpolation | any | - | - | - |
| IMDN, DIV2K weights (off the shelf) | regression CNN | x2, x3, x4 | x2: x2, x4: x4, x10: x4 | x2: 694,404, x3: 703,059, x4: 715,176 | https://github.com/Zheng222/IMDN (checkpoints/IMDN_x*.pth) |
| IMDN, DIV2K weights, cascaded x2 steps | regression CNN | x2, x3, x4 | x2: x2, x4: x2+x2, x10: x2+x2+x2 | x2: 694,404, x3: 703,059, x4: 715,176 | https://github.com/Zheng222/IMDN (checkpoints/IMDN_x*.pth) |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | regression CNN | x2, x4, x10 | x2: x2, x4: x4, x10: x10 | x2: 694,404, x4: 715,176, x10: 860,580 | satsr/train.py |
| IMDN, fine-tuned on real satellite pairs (this repo) | regression CNN | x4, x10 | x4: x4, x10: x10 | x4: 715,176, x10: 860,580 | satsr/train.py |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | regression CNN | x4, x10 | x4: x4, x10: x10 | x4: 715,176, x10: 860,580 | satsr/train.py |
| SwinIR-M, classical (DF2K) | regression transformer | x2, x4, x8 | x2: x2, x4: x4, x10: x8 | x2: 11,752,487, x4: 11,900,199, x8: 12,047,911 | https://github.com/JingyunLiang/SwinIR (v0.0 release) |
| SwinIR-M, real-world degradations, PSNR loss | regression transformer | x4 | x4: x4, x10: x4 | x4: 11,715,559 | https://github.com/JingyunLiang/SwinIR (v0.0 release) |
| HAT, ImageNet-pretrained | regression transformer | x2, x4 | x2: x2, x4: x4, x10: x4 | x2: 20,624,795, x4: 20,772,507 | https://github.com/XPixelGroup/HAT |
| Real-ESRNet x4plus (no GAN loss) | regression CNN | x4 | x4: x4, x10: x4 | x4: 16,697,987 | https://github.com/xinntao/Real-ESRGAN |
| Real-ESRGAN x2plus / x4plus | GAN | x2, x4 | x2: x2, x4: x4, x10: x4 | x2: 16,703,171, x4: 16,697,987 | https://github.com/xinntao/Real-ESRGAN |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | GAN | x4 | x4: x4, x10: x4 | x4: 16,697,987 | https://github.com/Tencent/Real-SR |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | GAN | x4 | x4: x4, x10: x4 | x4: 16,697,987 | https://github.com/Tencent/Real-SR |

Where a method's steps fall short of the target scale, OpenCV bicubic covers the rest (for example IMDN x4 then bicubic x2.5 for x10).

Hardware and software: gpu NVIDIA GeForce RTX 5050 Laptop GPU, cpu 13th Gen Intel(R) Core(TM) i7-13650HX, torch 2.9.1+cu128, cuda 12.8, python 3.12.3.
