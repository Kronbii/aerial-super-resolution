# Benchmark results

Protocol v0.1 (`satsr/protocol.py`), `python -m satsr.run --split test --degradations sensor real_ms`, commit `None` (uncommitted changes), 2026-12-02T11:35:14Z.

**Test set `test`:** 44 tiles of 1000x1000 px at 0.5 m from Maxar Open Data Program (CC BY-NC 4.0); events: Libya-Floods-Sept-2023, Morocco-Earthquake-Sept-2023. Every tile holds at least 20 building footprints. No training tile comes from these places. x2, x4 and x10 therefore mean 1 m, 2 m and 5 m inputs.

## Quality, sensor degradation (primary)

Gaussian PSF (sigma = 0.39 x scale HR px, total MTF 0.30 at LR Nyquist) then box average over each s x s block (cv2.INTER_AREA), uint8.

### x2

| Method | PSNR (dB) | SSIM | LPIPS ↓ | ERGAS ↓ | SAM (°) ↓ | LR-consistency PSNR (dB) | PSNR gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 29.95 | 0.8510 | 0.2976 | 3.36 | 0.50 | 39.13 | - |
| Lanczos-4 (OpenCV) | 30.15 | 0.8578 | 0.3004 | 3.28 | 0.50 | 39.16 | +0.20 ± 0.01 |
| IMDN, DIV2K weights (off the shelf) | 31.78 | 0.8935 | 0.1941 | 2.71 | 0.45 | 41.47 | +1.83 ± 0.11 |
| IMDN, DIV2K weights, cascaded x2 steps | 31.78 | 0.8935 | 0.1941 | 2.71 | 0.45 | 41.47 | +1.83 ± 0.11 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 33.82 | 0.9255 | 0.1288 | 2.13 | 0.37 | 69.35 | +3.87 ± 0.25 |
| SwinIR-M, classical (DF2K) | 31.96 | 0.8966 | 0.1842 | 2.65 | 0.44 | 41.47 | +2.01 ± 0.12 |

### x4

| Method | PSNR (dB) | SSIM | LPIPS ↓ | ERGAS ↓ | SAM (°) ↓ | LR-consistency PSNR (dB) | PSNR gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 25.81 | 0.6723 | 0.5574 | 2.71 | 0.84 | 36.95 | - |
| Lanczos-4 (OpenCV) | 25.94 | 0.6798 | 0.5546 | 2.67 | 0.83 | 37.03 | +0.13 ± 0.01 |
| IMDN, DIV2K weights (off the shelf) | 26.88 | 0.7221 | 0.4585 | 2.39 | 0.78 | 39.06 | +1.06 ± 0.04 |
| IMDN, DIV2K weights, cascaded x2 steps | 27.04 | 0.7284 | 0.4374 | 2.35 | 0.78 | 39.36 | +1.22 ± 0.05 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 28.29 | 0.7790 | 0.3565 | 2.03 | 0.66 | 57.59 | +2.47 ± 0.12 |
| IMDN, fine-tuned on real satellite pairs (this repo) | 26.57 | 0.7199 | 0.4114 | 2.48 | 0.94 | 37.16 | +0.75 ± 0.07 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 27.97 | 0.7672 | 0.3755 | 2.11 | 0.73 | 49.36 | +2.15 ± 0.11 |
| SwinIR-M, classical (DF2K) | 27.09 | 0.7314 | 0.4389 | 2.33 | 0.77 | 39.12 | +1.27 ± 0.05 |
| SwinIR-M, real-world degradations, PSNR loss | 26.56 | 0.7294 | 0.4067 | 2.46 | 2.17 | 36.25 | +0.75 ± 0.19 |
| HAT, ImageNet-pretrained (x4) | 27.13 | 0.7335 | 0.4336 | 2.32 | 0.77 | 39.07 | +1.32 ± 0.06 |
| Real-ESRNet x4plus (no GAN loss) | 26.81 | 0.7397 | 0.3828 | 2.40 | 1.62 | 38.47 | +1.00 ± 0.14 |
| Real-ESRGAN x4plus | 24.31 | 0.6277 | 0.2544 | 3.24 | 1.85 | 33.05 | -1.50 ± 0.29 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 26.55 | 0.7081 | 0.3248 | 2.49 | 1.15 | 36.93 | +0.73 ± 0.06 |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 20.16 | 0.5315 | 0.3099 | 5.17 | 2.35 | 29.31 | -5.66 ± 0.27 |

### x10

| Method | PSNR (dB) | SSIM | LPIPS ↓ | ERGAS ↓ | SAM (°) ↓ | LR-consistency PSNR (dB) | PSNR gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 22.12 | 0.4934 | 0.8141 | 1.65 | 1.49 | 35.40 | - |
| Lanczos-4 (OpenCV) | 22.20 | 0.4963 | 0.8130 | 1.63 | 1.47 | 35.56 | +0.08 ± 0.01 |
| IMDN, DIV2K weights (off the shelf) | 22.85 | 0.5232 | 0.7220 | 1.52 | 1.37 | 37.89 | +0.73 ± 0.04 |
| IMDN, DIV2K weights, cascaded x2 steps | 22.93 | 0.5266 | 0.7083 | 1.50 | 1.37 | 38.10 | +0.81 ± 0.05 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 23.57 | 0.5586 | 0.6249 | 1.40 | 1.22 | 48.93 | +1.45 ± 0.09 |
| IMDN, fine-tuned on real satellite pairs (this repo) | 22.65 | 0.5171 | 0.7451 | 1.55 | 1.41 | 36.62 | +0.53 ± 0.04 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 23.46 | 0.5489 | 0.6515 | 1.42 | 1.30 | 47.11 | +1.34 ± 0.07 |
| SwinIR-M, classical (DF2K) | 22.98 | 0.5310 | 0.7010 | 1.49 | 1.34 | 37.86 | +0.86 ± 0.07 |
| SwinIR-M, real-world degradations, PSNR loss | 22.84 | 0.5300 | 0.6628 | 1.52 | 2.33 | 36.11 | +0.72 ± 0.07 |
| HAT, ImageNet-pretrained (x4) | 23.03 | 0.5336 | 0.7038 | 1.49 | 1.33 | 37.93 | +0.91 ± 0.06 |
| Real-ESRNet x4plus (no GAN loss) | 22.92 | 0.5318 | 0.6522 | 1.50 | 1.92 | 38.23 | +0.80 ± 0.06 |
| Real-ESRGAN x4plus | 21.47 | 0.4641 | 0.5574 | 1.78 | 2.13 | 32.36 | -0.65 ± 0.13 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 22.71 | 0.5154 | 0.6534 | 1.54 | 1.67 | 35.92 | +0.58 ± 0.05 |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 17.80 | 0.4001 | 0.5563 | 2.70 | 3.31 | 27.64 | -4.32 ± 0.23 |

## Quality, real satellite inputs (`real_ms`)

not simulated: the satellite's own multispectral R, G, B bands (GeoEye-1, WorldView-3/4, native 1.3-1.7 m) area-resampled onto the tile's footprint at 2 m (x4) or 5 m (x10), colours histogram-matched per band to the reference (satsr/realpairs.py).

The LR-consistency column below is measured against the simulated sensor model, not the real sensor, so for these inputs it says how well an output fits that model and nothing about the real input. Do not read it as a quality score here.

### x4

| Method | PSNR (dB) | SSIM | LPIPS ↓ | ERGAS ↓ | SAM (°) ↓ | LR-consistency PSNR (dB) | PSNR gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 25.25 | 0.6760 | 0.5595 | 2.86 | 1.25 | 34.26 | - |
| Lanczos-4 (OpenCV) | 25.37 | 0.6829 | 0.5640 | 2.83 | 1.26 | 34.45 | +0.11 ± 0.01 |
| IMDN, DIV2K weights (off the shelf) | 25.64 | 0.7103 | 0.4541 | 2.74 | 1.40 | 36.71 | +0.39 ± 0.05 |
| IMDN, DIV2K weights, cascaded x2 steps | 25.60 | 0.7112 | 0.4485 | 2.75 | 1.43 | 37.07 | +0.35 ± 0.06 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 23.93 | 0.6904 | 0.4141 | 3.35 | 1.91 | 49.83 | -1.33 ± 0.15 |
| IMDN, fine-tuned on real satellite pairs (this repo) | 25.91 | 0.7230 | 0.4140 | 2.64 | 1.20 | 34.29 | +0.66 ± 0.13 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 25.98 | 0.7264 | 0.4054 | 2.62 | 1.19 | 34.51 | +0.73 ± 0.12 |
| SwinIR-M, classical (DF2K) | 25.61 | 0.7137 | 0.4467 | 2.74 | 1.42 | 36.82 | +0.36 ± 0.06 |
| SwinIR-M, real-world degradations, PSNR loss | 24.62 | 0.6953 | 0.4279 | 3.04 | 2.55 | 35.28 | -0.64 ± 0.15 |
| HAT, ImageNet-pretrained (x4) | 25.61 | 0.7137 | 0.4472 | 2.74 | 1.44 | 36.77 | +0.36 ± 0.07 |
| Real-ESRNet x4plus (no GAN loss) | 24.76 | 0.6974 | 0.4077 | 3.01 | 1.91 | 36.65 | -0.50 ± 0.11 |
| Real-ESRGAN x4plus | 23.18 | 0.6083 | 0.2749 | 3.63 | 2.10 | 31.32 | -2.08 ± 0.24 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 25.08 | 0.6767 | 0.2911 | 2.91 | 1.68 | 34.57 | -0.18 ± 0.13 |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 17.75 | 0.4370 | 0.3742 | 6.77 | 4.47 | 27.90 | -7.51 ± 0.29 |

### x10

| Method | PSNR (dB) | SSIM | LPIPS ↓ | ERGAS ↓ | SAM (°) ↓ | LR-consistency PSNR (dB) | PSNR gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 22.33 | 0.5125 | 0.7724 | 1.60 | 1.60 | 30.73 | - |
| Lanczos-4 (OpenCV) | 22.37 | 0.5132 | 0.7762 | 1.60 | 1.60 | 31.03 | +0.04 ± 0.01 |
| IMDN, DIV2K weights (off the shelf) | 22.18 | 0.5345 | 0.5965 | 1.64 | 1.70 | 34.30 | -0.15 ± 0.06 |
| IMDN, DIV2K weights, cascaded x2 steps | 21.94 | 0.5272 | 0.5979 | 1.68 | 1.72 | 34.52 | -0.39 ± 0.08 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 19.42 | 0.4874 | 0.6391 | 2.24 | 2.82 | 37.57 | -2.91 ± 0.15 |
| IMDN, fine-tuned on real satellite pairs (this repo) | 22.86 | 0.5506 | 0.6360 | 1.51 | 1.53 | 32.47 | +0.53 ± 0.07 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 22.89 | 0.5512 | 0.6322 | 1.50 | 1.53 | 32.92 | +0.56 ± 0.07 |
| SwinIR-M, classical (DF2K) | 21.73 | 0.5356 | 0.5505 | 1.72 | 1.76 | 33.80 | -0.60 ± 0.10 |
| SwinIR-M, real-world degradations, PSNR loss | 22.32 | 0.5281 | 0.6460 | 1.60 | 2.56 | 31.08 | -0.01 ± 0.05 |
| HAT, ImageNet-pretrained (x4) | 21.92 | 0.5452 | 0.5575 | 1.68 | 1.91 | 34.32 | -0.41 ± 0.13 |
| Real-ESRNet x4plus (no GAN loss) | 22.33 | 0.5277 | 0.6420 | 1.60 | 2.12 | 31.83 | -0.01 ± 0.04 |
| Real-ESRGAN x4plus | 21.01 | 0.4655 | 0.5523 | 1.86 | 2.32 | 28.73 | -1.32 ± 0.12 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 18.97 | 0.3555 | 0.5913 | 2.36 | 3.26 | 31.23 | -3.36 ± 0.19 |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 16.17 | 0.3492 | 0.5903 | 3.21 | 5.08 | 25.69 | -6.16 ± 0.29 |

## Building detection on the outputs

Can the buildings still be found? Each frozen building detector runs on every output and on the real 0.5 m image of the same tile; its mask on the real image is the reference. **Mask F1** compares the output's building mask with that reference, pixel by pixel. **Outlined** is the share of footprints the detector outlines on the real image that it still outlines on the output: its mask covers the footprint and stays mostly off the ground within 4 m of it, so a blob over a whole block does not count. **Invented** counts building-sized regions (≥20 m²) the detector reports on the output where the real image has none. Full definitions: `protocol.BUILDINGS`.

### Detector for real 0.5 m images (`hr`)

U-Net, ResNet-34 encoder (torchvision ImageNet weights), trained only on real 0.5 m train tiles against the footprints, then frozen: does the output look enough like a real 0.5 m image for a detector built for such images?.

On the real tiles it matches the footprints with F1 0.48 (the footprints miss some buildings, so this understates it) and outlines 507 of 1510 small, 1196 of 1503 medium, 565 of 621 large footprints: the buildings an output is asked to keep outlined. Median footprint offset corrected: 5.7 m.

#### x2, sensor degradation (`sensor`), `hr` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.449 | 0.976 | 0.303 | 0.42 | 0.37 | 0.17 | 1.8 | - |
| Lanczos-4 (OpenCV) | 0.486 | 0.977 | 0.335 | 0.46 | 0.42 | 0.21 | 1.9 | +0.037 ± 0.005 |
| IMDN, DIV2K weights (off the shelf) | 0.810 | 0.957 | 0.712 | 0.81 | 0.85 | 0.82 | 6.0 | +0.362 ± 0.029 |
| IMDN, DIV2K weights, cascaded x2 steps | 0.810 | 0.957 | 0.712 | 0.81 | 0.85 | 0.82 | 6.0 | +0.362 ± 0.029 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.908 | 0.864 | 0.961 | 0.90 | 0.96 | 0.98 | 26.1 | +0.459 ± 0.041 |
| SwinIR-M, classical (DF2K) | 0.836 | 0.952 | 0.751 | 0.84 | 0.87 | 0.85 | 5.4 | +0.387 ± 0.032 |

#### x4, sensor degradation (`sensor`), `hr` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.016 | 0.965 | 0.008 | 0.01 | 0.00 | 0.00 | 0.3 | - |
| Lanczos-4 (OpenCV) | 0.019 | 0.987 | 0.010 | 0.01 | 0.01 | 0.00 | 0.0 | +0.003 ± 0.002 |
| IMDN, DIV2K weights (off the shelf) | 0.213 | 0.962 | 0.127 | 0.19 | 0.15 | 0.04 | 1.8 | +0.197 ± 0.035 |
| IMDN, DIV2K weights, cascaded x2 steps | 0.289 | 0.958 | 0.181 | 0.27 | 0.24 | 0.09 | 2.8 | +0.274 ± 0.040 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.736 | 0.843 | 0.681 | 0.73 | 0.82 | 0.80 | 41.1 | +0.720 ± 0.031 |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.327 | 0.959 | 0.208 | 0.24 | 0.30 | 0.15 | 3.8 | +0.311 ± 0.043 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.616 | 0.909 | 0.481 | 0.62 | 0.67 | 0.54 | 18.2 | +0.600 ± 0.036 |
| SwinIR-M, classical (DF2K) | 0.308 | 0.964 | 0.193 | 0.27 | 0.24 | 0.09 | 2.0 | +0.293 ± 0.039 |
| SwinIR-M, real-world degradations, PSNR loss | 0.672 | 0.742 | 0.651 | 0.56 | 0.69 | 0.66 | 77.4 | +0.657 ± 0.026 |
| HAT, ImageNet-pretrained (x4) | 0.323 | 0.967 | 0.204 | 0.30 | 0.25 | 0.10 | 1.8 | +0.307 ± 0.041 |
| Real-ESRNet x4plus (no GAN loss) | 0.702 | 0.762 | 0.666 | 0.61 | 0.73 | 0.68 | 53.2 | +0.686 ± 0.023 |
| Real-ESRGAN x4plus | 0.658 | 0.596 | 0.774 | 0.67 | 0.80 | 0.88 | 76.8 | +0.642 ± 0.036 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.150 | 0.966 | 0.086 | 0.12 | 0.07 | 0.01 | 0.6 | +0.134 ± 0.029 |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.532 | 0.431 | 0.825 | 0.68 | 0.80 | 0.91 | 233.4 | +0.517 ± 0.057 |

#### x10, sensor degradation (`sensor`), `hr` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.000 | 1.000 | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | - |
| Lanczos-4 (OpenCV) | 0.000 | 1.000 | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 ± 0.000 |
| IMDN, DIV2K weights (off the shelf) | 0.000 | 0.994 | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 ± 0.000 |
| IMDN, DIV2K weights, cascaded x2 steps | 0.001 | 1.000 | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.001 ± 0.001 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.025 | 0.949 | 0.013 | 0.02 | 0.01 | 0.00 | 0.1 | +0.025 ± 0.009 |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.000 | 1.000 | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 ± 0.000 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.002 | 0.997 | 0.001 | 0.00 | 0.00 | 0.00 | 0.0 | +0.002 ± 0.001 |
| SwinIR-M, classical (DF2K) | 0.001 | 0.973 | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.001 ± 0.001 |
| SwinIR-M, real-world degradations, PSNR loss | 0.003 | 0.977 | 0.001 | 0.00 | 0.00 | 0.00 | 0.0 | +0.003 ± 0.002 |
| HAT, ImageNet-pretrained (x4) | 0.000 | 1.000 | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 ± 0.000 |
| Real-ESRNet x4plus (no GAN loss) | 0.003 | 0.988 | 0.002 | 0.00 | 0.00 | 0.00 | 0.0 | +0.003 ± 0.002 |
| Real-ESRGAN x4plus | 0.044 | 0.766 | 0.023 | 0.03 | 0.02 | 0.00 | 4.4 | +0.044 ± 0.014 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.003 | 0.941 | 0.001 | 0.00 | 0.00 | 0.00 | 0.1 | +0.003 ± 0.002 |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.308 | 0.592 | 0.223 | 0.31 | 0.29 | 0.12 | 108.6 | +0.308 ± 0.034 |

#### x4, real satellite inputs (`real_ms`), `hr` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.036 | 0.938 | 0.019 | 0.03 | 0.01 | 0.00 | 0.9 | - |
| Lanczos-4 (OpenCV) | 0.041 | 0.947 | 0.022 | 0.04 | 0.02 | 0.00 | 1.4 | +0.005 ± 0.003 |
| IMDN, DIV2K weights (off the shelf) | 0.516 | 0.899 | 0.374 | 0.53 | 0.54 | 0.44 | 12.2 | +0.480 ± 0.039 |
| IMDN, DIV2K weights, cascaded x2 steps | 0.550 | 0.885 | 0.412 | 0.56 | 0.60 | 0.51 | 17.1 | +0.514 ± 0.039 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.708 | 0.738 | 0.696 | 0.77 | 0.85 | 0.86 | 94.0 | +0.673 ± 0.032 |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.458 | 0.927 | 0.320 | 0.48 | 0.52 | 0.36 | 10.2 | +0.422 ± 0.045 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.527 | 0.918 | 0.380 | 0.53 | 0.59 | 0.44 | 13.6 | +0.491 ± 0.035 |
| SwinIR-M, classical (DF2K) | 0.583 | 0.878 | 0.452 | 0.60 | 0.61 | 0.54 | 13.8 | +0.547 ± 0.038 |
| SwinIR-M, real-world degradations, PSNR loss | 0.673 | 0.739 | 0.639 | 0.59 | 0.73 | 0.73 | 75.0 | +0.637 ± 0.027 |
| HAT, ImageNet-pretrained (x4) | 0.557 | 0.885 | 0.426 | 0.63 | 0.59 | 0.56 | 13.4 | +0.521 ± 0.045 |
| Real-ESRNet x4plus (no GAN loss) | 0.687 | 0.743 | 0.653 | 0.63 | 0.74 | 0.70 | 60.1 | +0.651 ± 0.024 |
| Real-ESRGAN x4plus | 0.655 | 0.602 | 0.757 | 0.68 | 0.83 | 0.87 | 78.0 | +0.619 ± 0.036 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.536 | 0.896 | 0.403 | 0.52 | 0.49 | 0.48 | 9.3 | +0.500 ± 0.046 |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.500 | 0.414 | 0.743 | 0.62 | 0.74 | 0.87 | 270.1 | +0.464 ± 0.061 |

#### x10, real satellite inputs (`real_ms`), `hr` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.000 | 1.000 | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | - |
| Lanczos-4 (OpenCV) | 0.000 | 1.000 | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 ± 0.000 |
| IMDN, DIV2K weights (off the shelf) | 0.098 | 0.867 | 0.054 | 0.07 | 0.06 | 0.01 | 5.8 | +0.098 ± 0.020 |
| IMDN, DIV2K weights, cascaded x2 steps | 0.188 | 0.808 | 0.115 | 0.11 | 0.12 | 0.04 | 17.4 | +0.188 ± 0.037 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.219 | 0.675 | 0.136 | 0.17 | 0.14 | 0.04 | 41.2 | +0.219 ± 0.028 |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.010 | 0.958 | 0.005 | 0.01 | 0.00 | 0.00 | 0.0 | +0.010 ± 0.003 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.009 | 0.952 | 0.005 | 0.01 | 0.00 | 0.00 | 0.0 | +0.009 ± 0.004 |
| SwinIR-M, classical (DF2K) | 0.329 | 0.756 | 0.224 | 0.18 | 0.27 | 0.19 | 33.5 | +0.329 ± 0.040 |
| SwinIR-M, real-world degradations, PSNR loss | 0.004 | 0.942 | 0.002 | 0.00 | 0.00 | 0.00 | 0.0 | +0.004 ± 0.002 |
| HAT, ImageNet-pretrained (x4) | 0.196 | 0.869 | 0.116 | 0.12 | 0.15 | 0.03 | 9.7 | +0.196 ± 0.029 |
| Real-ESRNet x4plus (no GAN loss) | 0.004 | 0.975 | 0.002 | 0.00 | 0.00 | 0.00 | 0.1 | +0.004 ± 0.002 |
| Real-ESRGAN x4plus | 0.055 | 0.763 | 0.030 | 0.03 | 0.01 | 0.00 | 4.7 | +0.055 ± 0.017 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.356 | 0.632 | 0.267 | 0.23 | 0.37 | 0.31 | 90.7 | +0.356 ± 0.043 |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.270 | 0.482 | 0.200 | 0.23 | 0.21 | 0.09 | 175.6 | +0.270 ± 0.026 |

### Detector trained on real and blurred images (`robust`)

the same network trained on the same tiles and, 60% of the time, on their simulated-sensor (x2, x4, x10) or real multispectral (x4, x10) inputs bicubic-upscaled to 0.5 m, against the same 0.5 m footprints: how much building information does the output carry? On the bicubic output this is the detect-directly-from-low-resolution baseline; having trained on bicubic upscales, it slightly favours them over sharper outputs.

On the real tiles it matches the footprints with F1 0.46 (the footprints miss some buildings, so this understates it) and outlines 474 of 1510 small, 1116 of 1503 medium, 524 of 621 large footprints: the buildings an output is asked to keep outlined. Median footprint offset corrected: 5.7 m.

#### x2, sensor degradation (`sensor`), `robust` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.838 | 0.929 | 0.770 | 0.84 | 0.89 | 0.91 | 12.6 | - |
| Lanczos-4 (OpenCV) | 0.846 | 0.932 | 0.780 | 0.84 | 0.90 | 0.91 | 12.6 | +0.008 ± 0.002 |
| IMDN, DIV2K weights (off the shelf) | 0.909 | 0.922 | 0.900 | 0.91 | 0.96 | 0.97 | 14.2 | +0.071 ± 0.012 |
| IMDN, DIV2K weights, cascaded x2 steps | 0.909 | 0.922 | 0.900 | 0.91 | 0.96 | 0.97 | 14.2 | +0.071 ± 0.012 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.935 | 0.897 | 0.977 | 0.93 | 0.98 | 1.00 | 19.8 | +0.096 ± 0.015 |
| SwinIR-M, classical (DF2K) | 0.913 | 0.919 | 0.910 | 0.91 | 0.96 | 0.98 | 14.8 | +0.075 ± 0.012 |

#### x4, sensor degradation (`sensor`), `robust` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.647 | 0.856 | 0.542 | 0.56 | 0.75 | 0.73 | 30.9 | - |
| Lanczos-4 (OpenCV) | 0.646 | 0.867 | 0.539 | 0.55 | 0.75 | 0.72 | 27.1 | -0.001 ± 0.004 |
| IMDN, DIV2K weights (off the shelf) | 0.756 | 0.847 | 0.700 | 0.74 | 0.86 | 0.87 | 33.9 | +0.109 ± 0.018 |
| IMDN, DIV2K weights, cascaded x2 steps | 0.772 | 0.833 | 0.733 | 0.75 | 0.88 | 0.90 | 39.3 | +0.125 ± 0.021 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.814 | 0.766 | 0.880 | 0.84 | 0.94 | 0.97 | 62.4 | +0.167 ± 0.030 |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.729 | 0.828 | 0.670 | 0.64 | 0.81 | 0.81 | 39.2 | +0.082 ± 0.016 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.800 | 0.804 | 0.806 | 0.79 | 0.91 | 0.92 | 52.1 | +0.153 ± 0.027 |
| SwinIR-M, classical (DF2K) | 0.784 | 0.840 | 0.748 | 0.76 | 0.87 | 0.91 | 34.6 | +0.137 ± 0.023 |
| SwinIR-M, real-world degradations, PSNR loss | 0.711 | 0.644 | 0.830 | 0.61 | 0.83 | 0.92 | 105.8 | +0.064 ± 0.033 |
| HAT, ImageNet-pretrained (x4) | 0.787 | 0.842 | 0.752 | 0.77 | 0.88 | 0.90 | 34.1 | +0.140 ± 0.024 |
| Real-ESRNet x4plus (no GAN loss) | 0.735 | 0.653 | 0.872 | 0.71 | 0.89 | 0.96 | 96.3 | +0.088 ± 0.035 |
| Real-ESRGAN x4plus | 0.717 | 0.656 | 0.826 | 0.66 | 0.87 | 0.93 | 69.4 | +0.070 ± 0.043 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.713 | 0.920 | 0.598 | 0.65 | 0.81 | 0.79 | 13.8 | +0.066 ± 0.015 |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.579 | 0.470 | 0.866 | 0.67 | 0.84 | 0.94 | 175.5 | -0.068 ± 0.049 |

#### x10, sensor degradation (`sensor`), `robust` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.433 | 0.764 | 0.336 | 0.31 | 0.46 | 0.46 | 36.5 | - |
| Lanczos-4 (OpenCV) | 0.442 | 0.765 | 0.346 | 0.34 | 0.48 | 0.49 | 39.8 | +0.009 ± 0.003 |
| IMDN, DIV2K weights (off the shelf) | 0.529 | 0.742 | 0.449 | 0.47 | 0.65 | 0.65 | 49.2 | +0.096 ± 0.019 |
| IMDN, DIV2K weights, cascaded x2 steps | 0.533 | 0.748 | 0.453 | 0.45 | 0.65 | 0.65 | 49.9 | +0.100 ± 0.018 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.625 | 0.646 | 0.632 | 0.64 | 0.82 | 0.84 | 98.8 | +0.192 ± 0.041 |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.504 | 0.744 | 0.418 | 0.44 | 0.60 | 0.62 | 48.0 | +0.071 ± 0.013 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.591 | 0.678 | 0.554 | 0.51 | 0.75 | 0.77 | 78.8 | +0.157 ± 0.036 |
| SwinIR-M, classical (DF2K) | 0.545 | 0.757 | 0.462 | 0.49 | 0.68 | 0.67 | 48.4 | +0.112 ± 0.021 |
| SwinIR-M, real-world degradations, PSNR loss | 0.547 | 0.568 | 0.563 | 0.48 | 0.68 | 0.78 | 115.2 | +0.114 ± 0.049 |
| HAT, ImageNet-pretrained (x4) | 0.547 | 0.766 | 0.461 | 0.49 | 0.68 | 0.67 | 44.0 | +0.114 ± 0.020 |
| Real-ESRNet x4plus (no GAN loss) | 0.568 | 0.602 | 0.566 | 0.53 | 0.74 | 0.81 | 93.3 | +0.135 ± 0.043 |
| Real-ESRGAN x4plus | 0.520 | 0.621 | 0.473 | 0.46 | 0.65 | 0.69 | 64.7 | +0.087 ± 0.040 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.421 | 0.817 | 0.320 | 0.32 | 0.52 | 0.50 | 30.4 | -0.012 ± 0.017 |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.451 | 0.367 | 0.713 | 0.63 | 0.78 | 0.87 | 347.3 | +0.018 ± 0.055 |

#### x4, real satellite inputs (`real_ms`), `robust` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.648 | 0.886 | 0.534 | 0.56 | 0.76 | 0.76 | 22.7 | - |
| Lanczos-4 (OpenCV) | 0.640 | 0.898 | 0.520 | 0.55 | 0.76 | 0.75 | 17.8 | -0.008 ± 0.005 |
| IMDN, DIV2K weights (off the shelf) | 0.771 | 0.815 | 0.749 | 0.80 | 0.91 | 0.93 | 39.1 | +0.123 ± 0.026 |
| IMDN, DIV2K weights, cascaded x2 steps | 0.773 | 0.800 | 0.765 | 0.80 | 0.92 | 0.94 | 43.0 | +0.125 ± 0.028 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.745 | 0.692 | 0.828 | 0.79 | 0.91 | 0.97 | 87.6 | +0.097 ± 0.035 |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.745 | 0.801 | 0.714 | 0.73 | 0.87 | 0.88 | 45.5 | +0.097 ± 0.020 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.761 | 0.782 | 0.756 | 0.76 | 0.88 | 0.92 | 52.9 | +0.113 ± 0.025 |
| SwinIR-M, classical (DF2K) | 0.782 | 0.795 | 0.790 | 0.82 | 0.92 | 0.96 | 37.0 | +0.134 ± 0.030 |
| SwinIR-M, real-world degradations, PSNR loss | 0.697 | 0.639 | 0.805 | 0.65 | 0.86 | 0.93 | 102.5 | +0.049 ± 0.034 |
| HAT, ImageNet-pretrained (x4) | 0.779 | 0.806 | 0.777 | 0.82 | 0.92 | 0.95 | 36.0 | +0.131 ± 0.030 |
| Real-ESRNet x4plus (no GAN loss) | 0.713 | 0.632 | 0.854 | 0.73 | 0.89 | 0.95 | 104.5 | +0.065 ± 0.037 |
| Real-ESRGAN x4plus | 0.714 | 0.649 | 0.828 | 0.72 | 0.87 | 0.93 | 73.3 | +0.066 ± 0.043 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.764 | 0.861 | 0.706 | 0.78 | 0.88 | 0.91 | 21.2 | +0.116 ± 0.025 |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.544 | 0.448 | 0.802 | 0.63 | 0.80 | 0.88 | 204.4 | -0.104 ± 0.050 |

#### x10, real satellite inputs (`real_ms`), `robust` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.524 | 0.705 | 0.456 | 0.42 | 0.63 | 0.64 | 70.0 | - |
| Lanczos-4 (OpenCV) | 0.527 | 0.702 | 0.463 | 0.41 | 0.63 | 0.64 | 74.9 | +0.004 ± 0.003 |
| IMDN, DIV2K weights (off the shelf) | 0.597 | 0.584 | 0.655 | 0.58 | 0.81 | 0.88 | 139.7 | +0.073 ± 0.034 |
| IMDN, DIV2K weights, cascaded x2 steps | 0.592 | 0.574 | 0.656 | 0.53 | 0.78 | 0.85 | 131.2 | +0.069 ± 0.032 |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.552 | 0.499 | 0.659 | 0.57 | 0.75 | 0.88 | 223.2 | +0.028 ± 0.041 |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.600 | 0.665 | 0.580 | 0.49 | 0.75 | 0.80 | 82.2 | +0.077 ± 0.024 |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.602 | 0.664 | 0.579 | 0.50 | 0.75 | 0.80 | 84.9 | +0.078 ± 0.027 |
| SwinIR-M, classical (DF2K) | 0.608 | 0.582 | 0.678 | 0.55 | 0.80 | 0.88 | 120.4 | +0.084 ± 0.035 |
| SwinIR-M, real-world degradations, PSNR loss | 0.559 | 0.581 | 0.576 | 0.45 | 0.70 | 0.77 | 112.2 | +0.036 ± 0.039 |
| HAT, ImageNet-pretrained (x4) | 0.624 | 0.623 | 0.658 | 0.56 | 0.78 | 0.84 | 103.2 | +0.101 ± 0.033 |
| Real-ESRNet x4plus (no GAN loss) | 0.569 | 0.611 | 0.562 | 0.47 | 0.71 | 0.76 | 86.5 | +0.046 ± 0.031 |
| Real-ESRGAN x4plus | 0.534 | 0.632 | 0.495 | 0.43 | 0.66 | 0.72 | 64.8 | +0.011 ± 0.037 |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | 0.537 | 0.608 | 0.540 | 0.45 | 0.66 | 0.78 | 115.3 | +0.014 ± 0.030 |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 0.414 | 0.332 | 0.674 | 0.58 | 0.75 | 0.86 | 439.8 | -0.110 ± 0.047 |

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
| x4 | Bicubic (OpenCV) | 25.81 | 25.25 |
| x4 | Lanczos-4 (OpenCV) | 25.94 | 25.37 |
| x4 | IMDN, DIV2K weights (off the shelf) | 26.88 | 25.64 |
| x4 | IMDN, DIV2K weights, cascaded x2 steps | 27.04 | 25.60 |
| x4 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 28.29 | 23.93 |
| x4 | IMDN, fine-tuned on real satellite pairs (this repo) | 26.57 | 25.91 |
| x4 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 27.97 | 25.98 |
| x4 | SwinIR-M, classical (DF2K) | 27.09 | 25.61 |
| x4 | SwinIR-M, real-world degradations, PSNR loss | 26.56 | 24.62 |
| x4 | HAT, ImageNet-pretrained (x4) | 27.13 | 25.61 |
| x4 | Real-ESRNet x4plus (no GAN loss) | 26.81 | 24.76 |
| x4 | Real-ESRGAN x4plus | 24.31 | 23.18 |
| x4 | Real-SR, DF2K model (Tencent, NTIRE 2020) | 26.55 | 25.08 |
| x4 | Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 20.16 | 17.75 |
| x10 | Bicubic (OpenCV) | 22.12 | 22.33 |
| x10 | Lanczos-4 (OpenCV) | 22.20 | 22.37 |
| x10 | IMDN, DIV2K weights (off the shelf) | 22.85 | 22.18 |
| x10 | IMDN, DIV2K weights, cascaded x2 steps | 22.93 | 21.94 |
| x10 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 23.57 | 19.42 |
| x10 | IMDN, fine-tuned on real satellite pairs (this repo) | 22.65 | 22.86 |
| x10 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 23.46 | 22.89 |
| x10 | SwinIR-M, classical (DF2K) | 22.98 | 21.73 |
| x10 | SwinIR-M, real-world degradations, PSNR loss | 22.84 | 22.32 |
| x10 | HAT, ImageNet-pretrained (x4) | 23.03 | 21.92 |
| x10 | Real-ESRNet x4plus (no GAN loss) | 22.92 | 22.33 |
| x10 | Real-ESRGAN x4plus | 21.47 | 21.01 |
| x10 | Real-SR, DF2K model (Tencent, NTIRE 2020) | 22.71 | 18.97 |
| x10 | Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 17.80 | 16.17 |

## PSNR by test event (sensor degradation, dB)

| Scale | Method | Libya-Floods-Sept-2023 | Morocco-Earthquake-Sept-2023 |
|:---:|:---|---:|---:|
| x2 | Bicubic (OpenCV) | 28.36 (n=14) | 30.69 (n=30) |
| x2 | Lanczos-4 (OpenCV) | 28.60 (n=14) | 30.88 (n=30) |
| x2 | IMDN, DIV2K weights (off the shelf) | 30.46 (n=14) | 32.39 (n=30) |
| x2 | IMDN, DIV2K weights, cascaded x2 steps | 30.46 (n=14) | 32.39 (n=30) |
| x2 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 32.69 (n=14) | 34.35 (n=30) |
| x2 | SwinIR-M, classical (DF2K) | 30.63 (n=14) | 32.58 (n=30) |
| x4 | Bicubic (OpenCV) | 24.28 (n=14) | 26.53 (n=30) |
| x4 | Lanczos-4 (OpenCV) | 24.39 (n=14) | 26.66 (n=30) |
| x4 | IMDN, DIV2K weights (off the shelf) | 25.31 (n=14) | 27.61 (n=30) |
| x4 | IMDN, DIV2K weights, cascaded x2 steps | 25.47 (n=14) | 27.77 (n=30) |
| x4 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 26.59 (n=14) | 29.08 (n=30) |
| x4 | IMDN, fine-tuned on real satellite pairs (this repo) | 24.87 (n=14) | 27.36 (n=30) |
| x4 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 26.24 (n=14) | 28.78 (n=30) |
| x4 | SwinIR-M, classical (DF2K) | 25.51 (n=14) | 27.82 (n=30) |
| x4 | SwinIR-M, real-world degradations, PSNR loss | 25.43 (n=14) | 27.09 (n=30) |
| x4 | HAT, ImageNet-pretrained (x4) | 25.54 (n=14) | 27.87 (n=30) |
| x4 | Real-ESRNet x4plus (no GAN loss) | 25.51 (n=14) | 27.42 (n=30) |
| x4 | Real-ESRGAN x4plus | 22.98 (n=14) | 24.93 (n=30) |
| x4 | Real-SR, DF2K model (Tencent, NTIRE 2020) | 25.05 (n=14) | 27.24 (n=30) |
| x4 | Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 19.22 (n=14) | 20.59 (n=30) |
| x10 | Bicubic (OpenCV) | 21.05 (n=14) | 22.62 (n=30) |
| x10 | Lanczos-4 (OpenCV) | 21.13 (n=14) | 22.71 (n=30) |
| x10 | IMDN, DIV2K weights (off the shelf) | 21.73 (n=14) | 23.37 (n=30) |
| x10 | IMDN, DIV2K weights, cascaded x2 steps | 21.82 (n=14) | 23.45 (n=30) |
| x10 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 22.41 (n=14) | 24.11 (n=30) |
| x10 | IMDN, fine-tuned on real satellite pairs (this repo) | 21.52 (n=14) | 23.18 (n=30) |
| x10 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 22.31 (n=14) | 24.00 (n=30) |
| x10 | SwinIR-M, classical (DF2K) | 21.82 (n=14) | 23.53 (n=30) |
| x10 | SwinIR-M, real-world degradations, PSNR loss | 21.86 (n=14) | 23.30 (n=30) |
| x10 | HAT, ImageNet-pretrained (x4) | 21.86 (n=14) | 23.58 (n=30) |
| x10 | Real-ESRNet x4plus (no GAN loss) | 21.87 (n=14) | 23.41 (n=30) |
| x10 | Real-ESRGAN x4plus | 20.37 (n=14) | 21.99 (n=30) |
| x10 | Real-SR, DF2K model (Tencent, NTIRE 2020) | 21.59 (n=14) | 23.23 (n=30) |
| x10 | Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | 16.79 (n=14) | 18.27 (n=30) |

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
| x4 | HAT, ImageNet-pretrained (x4) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 2492.95 / 2496.68 | 0 |
| x4 | HAT, ImageNet-pretrained (x4) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 4052.63 / 4053.10 | 0 |
| x4 | Real-ESRNet x4plus (no GAN loss) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 297.08 / 301.07 | 3 |
| x4 | Real-ESRNet x4plus (no GAN loss) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 1106.18 / 1632.15 | 1 |
| x4 | Real-ESRGAN x4plus | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 297.57 / 300.71 | 3 |
| x4 | Real-ESRGAN x4plus | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 990.86 / 996.63 | 1 |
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
| x10 | HAT, ImageNet-pretrained (x4) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 308.83 / 310.84 | 3 |
| x10 | HAT, ImageNet-pretrained (x4) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 504.93 / 506.95 | 2 |
| x10 | Real-ESRNet x4plus (no GAN loss) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 45.30 / 46.13 | 22 |
| x10 | Real-ESRNet x4plus (no GAN loss) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 150.85 / 151.51 | 7 |
| x10 | Real-ESRGAN x4plus | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 46.08 / 46.86 | 22 |
| x10 | Real-ESRGAN x4plus | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 151.88 / 153.54 | 7 |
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
| HAT, ImageNet-pretrained (x4) | regression transformer | x4 | x4: x4, x10: x4 | x4: 20,772,507 | https://github.com/XPixelGroup/HAT |
| Real-ESRNet x4plus (no GAN loss) | regression CNN | x4 | x4: x4, x10: x4 | x4: 16,697,987 | https://github.com/xinntao/Real-ESRGAN |
| Real-ESRGAN x4plus | GAN | x4 | x4: x4, x10: x4 | x4: 16,697,987 | https://github.com/xinntao/Real-ESRGAN |
| Real-SR, DF2K model (Tencent, NTIRE 2020) | GAN | x4 | x4: x4, x10: x4 | x4: 16,697,987 | https://github.com/Tencent/Real-SR |
| Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020) | GAN | x4 | x4: x4, x10: x4 | x4: 16,697,987 | https://github.com/Tencent/Real-SR |

Where a method's steps fall short of the target scale, OpenCV bicubic covers the rest (for example IMDN x4 then bicubic x2.5 for x10).

Hardware and software: gpu NVIDIA GeForce RTX 5050 Laptop GPU, cpu 13th Gen Intel(R) Core(TM) i7-13650HX, torch 2.9.1+cu128, cuda 12.8, python 3.12.3.
