# Benchmark results

Protocol v0.1 (`satsr/protocol.py`), `python -m satsr.run --split beirut --degradations sensor`, commit `None` (uncommitted changes), 2026-12-02T10:28:19Z.

**Test set `beirut`:** 30 tiles of 1000x1000 px at 0.5 m from OpenAerialMap, Maxar 2020-06-09, Beirut (CC BY-NC 4.0); events: Beirut-OAM-2020-06-09. Every tile holds at least 20 building footprints. No training tile comes from these places. x2, x4 and x10 therefore mean 1 m, 2 m and 5 m inputs.

## Quality, sensor degradation (primary)

Gaussian PSF (sigma = 0.39 x scale HR px, total MTF 0.30 at LR Nyquist) then box average over each s x s block (cv2.INTER_AREA), uint8.

### x2

| Method | PSNR (dB) | SSIM | LPIPS ↓ | ERGAS ↓ | SAM (°) ↓ | LR-consistency PSNR (dB) | PSNR gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 29.25 | 0.8680 | 0.3126 | 5.10 | 1.04 | 37.86 | - |
| Lanczos-4 (OpenCV) | 29.48 | 0.8757 | 0.3180 | 4.96 | 1.03 | 37.86 | +0.23 [+nan, +nan] |
| IMDN, DIV2K weights (off the shelf) | 31.14 | 0.9110 | 0.2025 | 4.10 | 0.94 | 40.13 | +1.89 [+nan, +nan] |
| IMDN, DIV2K weights, cascaded x2 steps | 31.14 | 0.9110 | 0.2025 | 4.10 | 0.94 | 40.13 | +1.89 [+nan, +nan] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 33.39 | 0.9432 | 0.1271 | 3.17 | 0.78 | 71.24 | +4.14 [+nan, +nan] |
| SwinIR-M, classical (DF2K) | 31.32 | 0.9140 | 0.1924 | 4.01 | 0.93 | 40.15 | +2.07 [+nan, +nan] |

### x4

| Method | PSNR (dB) | SSIM | LPIPS ↓ | ERGAS ↓ | SAM (°) ↓ | LR-consistency PSNR (dB) | PSNR gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 24.67 | 0.6640 | 0.6013 | 4.31 | 1.77 | 35.18 | - |
| Lanczos-4 (OpenCV) | 24.80 | 0.6729 | 0.6021 | 4.24 | 1.75 | 35.18 | +0.13 [+nan, +nan] |
| IMDN, DIV2K weights (off the shelf) | 25.75 | 0.7197 | 0.5003 | 3.81 | 1.66 | 37.17 | +1.08 [+nan, +nan] |
| IMDN, DIV2K weights, cascaded x2 steps | 25.91 | 0.7264 | 0.4782 | 3.74 | 1.65 | 37.45 | +1.24 [+nan, +nan] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 27.23 | 0.7828 | 0.3867 | 3.22 | 1.40 | 58.72 | +2.56 [+nan, +nan] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 25.39 | 0.7112 | 0.4442 | 3.97 | 2.00 | 35.28 | +0.72 [+nan, +nan] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 26.96 | 0.7701 | 0.4044 | 3.32 | 1.53 | 48.53 | +2.29 [+nan, +nan] |
| SwinIR-M, classical (DF2K) | 25.93 | 0.7288 | 0.4813 | 3.73 | 1.64 | 37.21 | +1.26 [+nan, +nan] |
| SwinIR-M, real-world degradations, PSNR loss | 25.13 | 0.7290 | 0.4322 | 4.09 | 3.93 | 33.85 | +0.46 [+nan, +nan] |
| HAT, ImageNet-pretrained (x4) | 25.96 | 0.7303 | 0.4764 | 3.72 | 1.63 | 37.15 | +1.29 [+nan, +nan] |
| Real-ESRNet x4plus (no GAN loss) | 25.15 | 0.7346 | 0.4165 | 4.08 | 3.34 | 34.69 | +0.48 [+nan, +nan] |
| Real-ESRGAN x4plus | 22.00 | 0.5790 | 0.2861 | 5.93 | 4.28 | 29.97 | -2.67 [+nan, +nan] |

### x10

| Method | PSNR (dB) | SSIM | LPIPS ↓ | ERGAS ↓ | SAM (°) ↓ | LR-consistency PSNR (dB) | PSNR gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 20.43 | 0.4382 | 0.8349 | 2.79 | 3.08 | 32.56 | - |
| Lanczos-4 (OpenCV) | 20.53 | 0.4424 | 0.8384 | 2.76 | 3.05 | 32.65 | +0.10 [+nan, +nan] |
| IMDN, DIV2K weights (off the shelf) | 21.26 | 0.4764 | 0.7670 | 2.54 | 2.85 | 34.89 | +0.83 [+nan, +nan] |
| IMDN, DIV2K weights, cascaded x2 steps | 21.36 | 0.4814 | 0.7470 | 2.51 | 2.86 | 35.10 | +0.93 [+nan, +nan] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 22.15 | 0.5236 | 0.6699 | 2.30 | 2.57 | 48.97 | +1.72 [+nan, +nan] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 21.14 | 0.4689 | 0.7737 | 2.58 | 2.98 | 34.95 | +0.71 [+nan, +nan] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 22.07 | 0.5146 | 0.6911 | 2.32 | 2.71 | 46.50 | +1.63 [+nan, +nan] |
| SwinIR-M, classical (DF2K) | 21.37 | 0.4837 | 0.7473 | 2.51 | 2.82 | 34.87 | +0.94 [+nan, +nan] |
| SwinIR-M, real-world degradations, PSNR loss | 21.26 | 0.4919 | 0.6937 | 2.54 | 4.76 | 33.59 | +0.82 [+nan, +nan] |
| HAT, ImageNet-pretrained (x4) | 21.43 | 0.4874 | 0.7522 | 2.49 | 2.81 | 34.94 | +1.00 [+nan, +nan] |
| Real-ESRNet x4plus (no GAN loss) | 21.11 | 0.4874 | 0.7031 | 2.59 | 4.25 | 33.64 | +0.68 [+nan, +nan] |
| Real-ESRGAN x4plus | 19.33 | 0.4049 | 0.5722 | 3.19 | 4.52 | 29.76 | -1.11 [+nan, +nan] |

## Building detection on the outputs

Can the buildings still be found? Each frozen building detector runs on every output and on the real 0.5 m image of the same tile; its mask on the real image is the reference. **Mask F1** compares the output's building mask with that reference, pixel by pixel. **Outlined** is the share of footprints the detector outlines on the real image that it still outlines on the output: its mask covers the footprint and stays mostly off the ground within 4 m of it, so a blob over a whole block does not count. **Invented** counts building-sized regions (≥20 m²) the detector reports on the output where the real image has none. Full definitions: `protocol.BUILDINGS`.

### Detector for real 0.5 m images (`hr`)

U-Net, ResNet-34 encoder (torchvision ImageNet weights), trained only on real 0.5 m train tiles against the footprints, then frozen: does the output look enough like a real 0.5 m image for a detector built for such images?.

On the real tiles it matches the footprints with F1 0.49 (the footprints miss some buildings, so this understates it) and outlines 107 of 1083 small, 422 of 1485 medium, 290 of 1018 large footprints: the buildings an output is asked to keep outlined. Median footprint offset corrected: 4.5 m.

#### x2, sensor degradation (`sensor`), `hr` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.352 | 0.958 | 0.218 | 0.35 | 0.17 | 0.04 | 3.2 | - |
| Lanczos-4 (OpenCV) | 0.398 | 0.962 | 0.254 | 0.41 | 0.21 | 0.07 | 3.0 | +0.045 [+nan, +nan] |
| IMDN, DIV2K weights (off the shelf) | 0.792 | 0.934 | 0.690 | 0.79 | 0.70 | 0.54 | 10.6 | +0.439 [+nan, +nan] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.792 | 0.934 | 0.690 | 0.79 | 0.70 | 0.54 | 10.6 | +0.439 [+nan, +nan] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.898 | 0.839 | 0.967 | 0.93 | 0.95 | 0.95 | 35.2 | +0.546 [+nan, +nan] |
| SwinIR-M, classical (DF2K) | 0.812 | 0.934 | 0.721 | 0.79 | 0.72 | 0.58 | 9.8 | +0.459 [+nan, +nan] |

#### x4, sensor degradation (`sensor`), `hr` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.004 | 0.859 (6 empty) | 0.002 | 0.00 | 0.00 | 0.00 | 0.1 | - |
| Lanczos-4 (OpenCV) | 0.005 | 0.873 (4 empty) | 0.003 | 0.00 | 0.00 | 0.00 | 0.1 | +0.001 [+nan, +nan] |
| IMDN, DIV2K weights (off the shelf) | 0.089 | 0.895 | 0.047 | 0.10 | 0.01 | 0.00 | 2.3 | +0.085 [+nan, +nan] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.138 | 0.910 | 0.075 | 0.22 | 0.04 | 0.01 | 2.6 | +0.133 [+nan, +nan] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.723 | 0.851 | 0.634 | 0.73 | 0.59 | 0.53 | 33.1 | +0.719 [+nan, +nan] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.151 | 0.939 | 0.083 | 0.15 | 0.04 | 0.01 | 1.6 | +0.147 [+nan, +nan] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.587 | 0.893 | 0.443 | 0.62 | 0.44 | 0.23 | 19.0 | +0.582 [+nan, +nan] |
| SwinIR-M, classical (DF2K) | 0.147 | 0.920 | 0.081 | 0.18 | 0.04 | 0.01 | 2.2 | +0.143 [+nan, +nan] |
| SwinIR-M, real-world degradations, PSNR loss | 0.707 | 0.641 | 0.802 | 0.69 | 0.72 | 0.72 | 117.7 | +0.703 [+nan, +nan] |
| HAT, ImageNet-pretrained (x4) | 0.159 | 0.919 | 0.088 | 0.21 | 0.06 | 0.01 | 3.0 | +0.155 [+nan, +nan] |
| Real-ESRNet x4plus (no GAN loss) | 0.720 | 0.685 | 0.768 | 0.69 | 0.71 | 0.72 | 92.7 | +0.715 [+nan, +nan] |
| Real-ESRGAN x4plus | 0.664 | 0.556 | 0.854 | 0.70 | 0.80 | 0.85 | 105.3 | +0.660 [+nan, +nan] |

#### x10, sensor degradation (`sensor`), `hr` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.000 | - | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | - |
| Lanczos-4 (OpenCV) | 0.000 | - | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 [+nan, +nan] |
| IMDN, DIV2K weights (off the shelf) | 0.000 | - | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 [+nan, +nan] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.000 | - | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 [+nan, +nan] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.008 | 0.923 (4 empty) | 0.004 | 0.01 | 0.00 | 0.00 | 0.6 | +0.008 [+nan, +nan] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.000 | - | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 [+nan, +nan] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.001 | 0.875 (22 empty) | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.001 [+nan, +nan] |
| SwinIR-M, classical (DF2K) | 0.000 | 0.681 (28 empty) | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 [+nan, +nan] |
| SwinIR-M, real-world degradations, PSNR loss | 0.003 | 0.885 (13 empty) | 0.002 | 0.00 | 0.00 | 0.00 | 0.1 | +0.003 [+nan, +nan] |
| HAT, ImageNet-pretrained (x4) | 0.000 | - | 0.000 | 0.00 | 0.00 | 0.00 | 0.0 | +0.000 [+nan, +nan] |
| Real-ESRNet x4plus (no GAN loss) | 0.001 | 0.804 (21 empty) | 0.001 | 0.00 | 0.00 | 0.00 | 0.1 | +0.001 [+nan, +nan] |
| Real-ESRGAN x4plus | 0.063 | 0.698 | 0.036 | 0.06 | 0.02 | 0.00 | 8.1 | +0.063 [+nan, +nan] |

### Detector trained on real and blurred images (`robust`)

the same network trained on the same tiles and, 60% of the time, on their simulated-sensor (x2, x4, x10) or real multispectral (x4, x10) inputs bicubic-upscaled to 0.5 m, against the same 0.5 m footprints: how much building information does the output carry? On the bicubic output this is the detect-directly-from-low-resolution baseline; having trained on bicubic upscales, it slightly favours them over sharper outputs.

On the real tiles it matches the footprints with F1 0.47 (the footprints miss some buildings, so this understates it) and outlines 113 of 1083 small, 398 of 1485 medium, 247 of 1018 large footprints: the buildings an output is asked to keep outlined. Median footprint offset corrected: 4.5 m.

#### x2, sensor degradation (`sensor`), `robust` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.803 | 0.957 | 0.697 | 0.74 | 0.69 | 0.62 | 6.2 | - |
| Lanczos-4 (OpenCV) | 0.809 | 0.961 | 0.703 | 0.74 | 0.70 | 0.62 | 5.5 | +0.006 [+nan, +nan] |
| IMDN, DIV2K weights (off the shelf) | 0.892 | 0.954 | 0.839 | 0.83 | 0.84 | 0.77 | 7.1 | +0.089 [+nan, +nan] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.892 | 0.954 | 0.839 | 0.83 | 0.84 | 0.77 | 7.1 | +0.089 [+nan, +nan] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.924 | 0.875 | 0.981 | 0.91 | 0.96 | 0.98 | 18.4 | +0.121 [+nan, +nan] |
| SwinIR-M, classical (DF2K) | 0.896 | 0.955 | 0.844 | 0.82 | 0.84 | 0.76 | 6.7 | +0.093 [+nan, +nan] |

#### x4, sensor degradation (`sensor`), `robust` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.576 | 0.910 | 0.436 | 0.36 | 0.43 | 0.33 | 12.9 | - |
| Lanczos-4 (OpenCV) | 0.575 | 0.919 | 0.433 | 0.34 | 0.44 | 0.33 | 11.2 | -0.001 [+nan, +nan] |
| IMDN, DIV2K weights (off the shelf) | 0.694 | 0.909 | 0.572 | 0.58 | 0.58 | 0.48 | 17.1 | +0.118 [+nan, +nan] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.717 | 0.901 | 0.605 | 0.62 | 0.61 | 0.52 | 18.6 | +0.141 [+nan, +nan] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.829 | 0.812 | 0.849 | 0.77 | 0.83 | 0.81 | 49.7 | +0.253 [+nan, +nan] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.666 | 0.906 | 0.538 | 0.51 | 0.51 | 0.47 | 13.1 | +0.090 [+nan, +nan] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.811 | 0.853 | 0.777 | 0.74 | 0.77 | 0.72 | 34.7 | +0.236 [+nan, +nan] |
| SwinIR-M, classical (DF2K) | 0.718 | 0.904 | 0.605 | 0.63 | 0.60 | 0.53 | 16.0 | +0.142 [+nan, +nan] |
| SwinIR-M, real-world degradations, PSNR loss | 0.716 | 0.610 | 0.884 | 0.68 | 0.83 | 0.86 | 133.5 | +0.141 [+nan, +nan] |
| HAT, ImageNet-pretrained (x4) | 0.722 | 0.904 | 0.610 | 0.63 | 0.61 | 0.52 | 16.7 | +0.146 [+nan, +nan] |
| Real-ESRNet x4plus (no GAN loss) | 0.720 | 0.596 | 0.922 | 0.74 | 0.88 | 0.91 | 120.7 | +0.144 [+nan, +nan] |
| Real-ESRGAN x4plus | 0.703 | 0.594 | 0.882 | 0.73 | 0.84 | 0.89 | 90.1 | +0.128 [+nan, +nan] |

#### x10, sensor degradation (`sensor`), `robust` detector

| Method | Mask F1 | Precision | Recall | Outlined: small (20-100 m²) | Outlined: medium (100-400 m²) | Outlined: large (≥400 m²) | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubic (OpenCV) | 0.358 | 0.831 | 0.243 | 0.12 | 0.20 | 0.18 | 15.0 | - |
| Lanczos-4 (OpenCV) | 0.368 | 0.828 | 0.252 | 0.13 | 0.20 | 0.17 | 15.7 | +0.010 [+nan, +nan] |
| IMDN, DIV2K weights (off the shelf) | 0.467 | 0.825 | 0.345 | 0.18 | 0.30 | 0.26 | 21.8 | +0.109 [+nan, +nan] |
| IMDN, DIV2K weights, cascaded x2 steps | 0.477 | 0.826 | 0.354 | 0.19 | 0.31 | 0.30 | 21.5 | +0.119 [+nan, +nan] |
| IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 0.650 | 0.736 | 0.596 | 0.41 | 0.54 | 0.54 | 67.9 | +0.292 [+nan, +nan] |
| IMDN, fine-tuned on real satellite pairs (this repo) | 0.424 | 0.821 | 0.304 | 0.14 | 0.25 | 0.24 | 19.4 | +0.066 [+nan, +nan] |
| IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 0.600 | 0.772 | 0.509 | 0.31 | 0.47 | 0.45 | 40.5 | +0.242 [+nan, +nan] |
| SwinIR-M, classical (DF2K) | 0.481 | 0.830 | 0.357 | 0.24 | 0.33 | 0.30 | 20.3 | +0.123 [+nan, +nan] |
| SwinIR-M, real-world degradations, PSNR loss | 0.622 | 0.656 | 0.608 | 0.40 | 0.57 | 0.59 | 75.5 | +0.264 [+nan, +nan] |
| HAT, ImageNet-pretrained (x4) | 0.483 | 0.834 | 0.358 | 0.21 | 0.34 | 0.30 | 19.0 | +0.126 [+nan, +nan] |
| Real-ESRNet x4plus (no GAN loss) | 0.613 | 0.703 | 0.552 | 0.27 | 0.49 | 0.53 | 62.1 | +0.255 [+nan, +nan] |
| Real-ESRGAN x4plus | 0.542 | 0.705 | 0.457 | 0.46 | 0.47 | 0.45 | 48.3 | +0.184 [+nan, +nan] |

## Speed

| Scale | Method | LR -> SR (px) | Device | Precision | Median / p95 (ms) | FPS |
|:---:|:---|:---:|:---:|:---:|---:|---:|
| x2 | Bicubic (OpenCV) | 500x500 -> 1000x1000 | CPU | fp32 | 0.48 / 0.51 | 2098 |
| x2 | Lanczos-4 (OpenCV) | 500x500 -> 1000x1000 | CPU | fp32 | 1.74 / 1.76 | 576 |
| x2 | IMDN, DIV2K weights (off the shelf) | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 81.11 / 129.88 | 12 |
| x2 | IMDN, DIV2K weights (off the shelf) | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 207.50 / 280.01 | 5 |
| x2 | IMDN, DIV2K weights, cascaded x2 steps | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 88.11 / 93.41 | 11 |
| x2 | IMDN, DIV2K weights, cascaded x2 steps | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 215.67 / 267.08 | 5 |
| x2 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 70.76 / 108.98 | 14 |
| x2 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 180.06 / 225.89 | 6 |
| x2 | SwinIR-M, classical (DF2K) | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 4044.30 / 4103.96 | 0 |
| x2 | SwinIR-M, classical (DF2K) | 500x500 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 7219.52 / 7231.46 | 0 |
| x4 | Bicubic (OpenCV) | 250x250 -> 1000x1000 | CPU | fp32 | 0.46 / 0.50 | 2180 |
| x4 | Lanczos-4 (OpenCV) | 250x250 -> 1000x1000 | CPU | fp32 | 1.43 / 1.48 | 698 |
| x4 | IMDN, DIV2K weights (off the shelf) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 16.20 / 17.27 | 62 |
| x4 | IMDN, DIV2K weights (off the shelf) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 46.97 / 58.19 | 21 |
| x4 | IMDN, DIV2K weights, cascaded x2 steps | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 105.18 / 107.27 | 10 |
| x4 | IMDN, DIV2K weights, cascaded x2 steps | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 268.75 / 271.98 | 4 |
| x4 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 14.26 / 14.41 | 70 |
| x4 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 37.76 / 71.83 | 26 |
| x4 | IMDN, fine-tuned on real satellite pairs (this repo) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 14.31 / 14.56 | 70 |
| x4 | IMDN, fine-tuned on real satellite pairs (this repo) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 37.47 / 62.25 | 27 |
| x4 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 19.33 / 25.31 | 52 |
| x4 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 37.95 / 73.21 | 26 |
| x4 | SwinIR-M, classical (DF2K) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 877.35 / 907.84 | 1 |
| x4 | SwinIR-M, classical (DF2K) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 1648.07 / 1653.09 | 1 |
| x4 | SwinIR-M, real-world degradations, PSNR loss | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 893.81 / 896.16 | 1 |
| x4 | SwinIR-M, real-world degradations, PSNR loss | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 1710.07 / 1714.01 | 1 |
| x4 | HAT, ImageNet-pretrained (x4) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 2484.68 / 2487.50 | 0 |
| x4 | HAT, ImageNet-pretrained (x4) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 4040.19 / 4042.97 | 0 |
| x4 | Real-ESRNet x4plus (no GAN loss) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 328.43 / 334.05 | 3 |
| x4 | Real-ESRNet x4plus (no GAN loss) | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 1141.14 / 1156.12 | 1 |
| x4 | Real-ESRGAN x4plus | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 330.40 / 333.46 | 3 |
| x4 | Real-ESRGAN x4plus | 250x250 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 1147.14 / 1156.73 | 1 |
| x10 | Bicubic (OpenCV) | 100x100 -> 1000x1000 | CPU | fp32 | 0.65 / 0.68 | 1547 |
| x10 | Lanczos-4 (OpenCV) | 100x100 -> 1000x1000 | CPU | fp32 | 1.28 / 1.34 | 779 |
| x10 | IMDN, DIV2K weights (off the shelf) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 3.73 / 3.85 | 268 |
| x10 | IMDN, DIV2K weights (off the shelf) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 8.01 / 8.53 | 125 |
| x10 | IMDN, DIV2K weights, cascaded x2 steps | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 61.57 / 63.18 | 16 |
| x10 | IMDN, DIV2K weights, cascaded x2 steps | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 174.69 / 176.17 | 6 |
| x10 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 3.96 / 4.22 | 252 |
| x10 | IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 9.09 / 11.64 | 110 |
| x10 | IMDN, fine-tuned on real satellite pairs (this repo) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 4.51 / 4.80 | 222 |
| x10 | IMDN, fine-tuned on real satellite pairs (this repo) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 8.27 / 10.72 | 121 |
| x10 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 3.29 / 3.53 | 304 |
| x10 | IMDN, fine-tuned on real pairs + random blur and noise (this repo) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 7.51 / 7.56 | 133 |
| x10 | SwinIR-M, classical (DF2K) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 115.79 / 117.59 | 9 |
| x10 | SwinIR-M, classical (DF2K) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 211.09 / 214.82 | 5 |
| x10 | SwinIR-M, real-world degradations, PSNR loss | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 108.47 / 110.11 | 9 |
| x10 | SwinIR-M, real-world degradations, PSNR loss | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 196.49 / 197.84 | 5 |
| x10 | HAT, ImageNet-pretrained (x4) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 308.85 / 310.14 | 3 |
| x10 | HAT, ImageNet-pretrained (x4) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 498.68 / 500.56 | 2 |
| x10 | Real-ESRNet x4plus (no GAN loss) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 45.61 / 46.37 | 22 |
| x10 | Real-ESRNet x4plus (no GAN loss) | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 154.62 / 156.34 | 6 |
| x10 | Real-ESRGAN x4plus | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp16 | 45.66 / 46.52 | 22 |
| x10 | Real-ESRGAN x4plus | 100x100 -> 1000x1000 | NVIDIA GeForce RTX 5050 Laptop GPU | fp32 | 155.43 / 157.03 | 6 |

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

Where a method's steps fall short of the target scale, OpenCV bicubic covers the rest (for example IMDN x4 then bicubic x2.5 for x10).

Hardware and software: gpu NVIDIA GeForce RTX 5050 Laptop GPU, cpu 13th Gen Intel(R) Core(TM) i7-13650HX, torch 2.9.1+cu128, cuda 12.8, python 3.12.3.
