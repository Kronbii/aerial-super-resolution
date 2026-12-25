# Aerial Super-Resolution

**Sharper drone and satellite imagery, live from a video feed or as a georeferenced batch job, measured against real aircraft photos rather than only simulations.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-red.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-67%20passing-brightgreen.svg)](tests/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<p align="center"><img src="results/figures/readme/swipe.gif" width="480" alt="A swipe between bicubic and this project's model on a real 50 cm WorldView-2 image of mobile homes and a road in North Carolina, enlarged to 20 cm"></p>
<p align="center"><sub>A real 50 cm WorldView-2 image after Hurricane Helene, enlarged to 20 cm: bicubic on one side, this project on the other.</sub></p>

<table>
<tr>
<td align="center" width="25%"><b>Real detail</b><br><sub>agreement with the aircraft photo at the finest scales up from 0.116 to 0.128 at 20 cm, on 65 real satellite tiles; plain sharpening adds nothing</sub></td>
<td align="center" width="25%"><b>18 fps</b><br><sub>live video, 640×360 to 1280×720, on an entry-level laptop GPU (RTX 5050)</sub></td>
<td align="center" width="25%"><b>0.7 M</b><br><sub>parameters, 29× fewer than HAT</sub></td>
<td align="center" width="25%"><b>16 methods</b><br><sub>benchmarked on 4 test sets, with a blind human review</sub></td>
</tr>
</table>

A drone flying higher, a cheaper camera, or a 50 cm satellite pass all trade ground detail for coverage. This project takes some of it back: it enlarges aerial imagery by 1.25× to 4× (50 cm pixels to 40, 30 or 20 cm) with a small network that runs on a video stream in real time and on whole orthomosaics without losing their place on the map.

The part that took the most work is knowing whether it is right. Most super-resolution results are scored on images the authors blurred themselves, which rewards models that learned that blur. Here the exam is **real**: satellite images from Maxar paired with NOAA aircraft photos of the same ground taken the same day to a few weeks later, at 7.5 to 15 cm. Every method is scored on how much real detail it recovers *and* how much it invents, and a blind visual review sits on top of the numbers.

---

## Results

### On real satellite imagery the model never saw

![50 cm satellite to 20 cm on real test pairs: input, bicubic, pretrained HAT, this project, and the aircraft photo](results/figures/readme/real_compare.jpg)

### On held-out drone imagery, 5× (50 cm to 10 cm)

![50 cm to 10 cm on held-out drone mosaics: a parking lot and trees](results/figures/readme/drone_compare.jpg)

The drone tests start from 5 cm drone mosaics (OpenAerialMap), shrunk to 50 cm by a model of the satellite sensor, in places never used for training. The cars, kerbs and rooftop units come back; bicubic and the large pretrained models stay soft.

### True detail versus invented detail

![True detail against invented detail for every method on the real test set at 20 cm, with sharpened bicubic as a control](results/figures/readme/fidelity_20cm.png)

Sharper is easy; sharper *and true* is the job. **True detail** is how well the output's finest structure agrees with the aircraft photo (Fourier ring correlation at 0.3 to 0.5 cycles per input pixel, just below what the input can hold). Sharpening cannot raise it: a sharpening filter scales each frequency, and the correlation ignores scale. The sharpened-bicubic controls prove the point. They "lose" as little contrast as the best models and recover no detail at all.

| 20 cm from 50 cm, 65 real test tiles | True detail ↑ | Gain over bicubic, ×1000 (95% interval, by satellite image) | Invented ↓ | LPIPS ↓ |
|:---|---:|---:|---:|---:|
| Bicubic | 0.116 | | 0.3 | 0.606 |
| Bicubic, sharpened (control) | 0.116 | 0.0 [−0.8, +0.8] | 1.5 | 0.532 |
| HAT, pretrained (20.8 M parameters) | 0.120 | +3.5 [+1.9, +5.2] | 0.5 | 0.581 |
| SwinIR, pretrained for messy inputs | 0.136 | +22.0 [+10.5, +33.5] | 1.9 | 0.480 |
| Real-ESRGAN (GAN), pretrained for messy inputs | 0.135 | +21.5 [+10.2, +32.9] | 2.7 | 0.394 |
| HAT, retrained here like imdn_p2 | **0.139** | **+24.5** [+15.3, +33.7] | 2.3 | 0.462 |
| imdn_p2, synthetic training only (0.7 M) | 0.127 | +12.2 [+7.0, +17.3] | 2.4 | 0.474 |
| **imdn_p2c, this project's default (0.7 M)** | 0.128 | +13.3 [+7.4, +19.3] | **0.8** | 0.490 |

So the default recovers real detail, almost four times what the pretrained HAT adds, with little invented. The gain is small in absolute terms: most of what looks crisper is contrast. Two routes recover more, and both invent two to three times as much: HAT retrained here, at 29 times the size and about 150 times the run time, and public models that were trained on random blur, noise and compression (SwinIR's and Real-ESRGAN's real-world versions).

> **Corrected 22 December 2026.** This page used to lead with "43% less real detail lost". That measure counts contrast, and sharpening bicubic scores just as well on it ([AUDIT.md](AUDIT.md), F1).

| Drone test, gain over bicubic (95% interval, by place) | 30 cm | 20 cm | 10 cm |
|:---|---:|---:|---:|
| HAT, pretrained | +2.15 dB | +2.07 dB | +1.61 dB |
| LIIF, continuous scale | **+3.50 dB** | +2.29 dB | +1.46 dB |
| **imdn_p2c, this project** | +2.28 dB | **+2.81 dB** [+2.44, +3.21] | **+2.11 dB** [+1.73, +2.51] |

Full tables with every method and measure: [results/fine_real.md](results/fine_real.md) (real pairs) and [results/fine.md](results/fine.md) (drone tests).

---

## Speed

Measured on a laptop RTX 5050 ([results/speed.md](results/speed.md), [scripts/speed.py](scripts/speed.py)): everything per frame except reading and writing files, median of 50 frames.

| Input frame | Output | IMDN (imdn_p2c), float16 | IMDN, float32 | HAT, float16 |
|:---|:---|---:|---:|---:|
| 640×360 | 1280×720 (×2) | **18.4 fps** (54 ms) | 8.0 fps | 0.12 fps (8.5 s) |
| 640×360 | 2560×1440 (×4) | **17.5 fps** (57 ms) | 8.0 fps | 0.12 fps |
| 960×540 | 1920×1080 (×2) | 7.3 fps | 3.6 fps | |
| 1280×720 | 2560×1440 (×2) | 4.1 fps | 2.0 fps | |

The small network is about **150× faster than HAT** at the same job, and HAT trained the same way is not more accurate. Live use means a 640×360 feed at about 18 frames per second on this entry-level GPU; larger frames are a post-processing job, or a faster GPU (TensorRT is not used yet).

On a drone this runs on the ground station or a companion computer; for post-processing, `satsr.enhance` works through a GeoTIFF of any size window by window.

---

## Use it

```bash
git clone https://github.com/Kronbii/aerial-super-resolution.git
cd aerial-super-resolution
pip install -e .            # PyTorch with CUDA recommended

python -m satsr.enhance photo.jpg --scale 2.5          # photo_x2.5.png
python -m satsr.enhance orthomosaic.tif --scale 2      # GeoTIFF in, GeoTIFF out, still on the map
python -m satsr.enhance flight.mp4 --scale 2           # video, frame by frame, reports the frame rate
python -m satsr.enhance 0 --scale 2 --out live.mp4     # camera 0, live
```

The default model's weights (2.9 MB) download from the [release](https://github.com/Kronbii/aerial-super-resolution/releases) on first use. GeoTIFFs keep their coordinate system and footprint with pixels `scale` times smaller; 16-bit inputs are stretched to 8 bits first and the stretch is recorded in the file.

---

## Watch an area change over time

One sharp image does not say what happened to a place. `satsr.monitor` follows an area through years of free 10 m Sentinel-2 images and reports what changed, where, between which two dates, and whether it is still changed: each pixel is compared with its own normal year, and a few labelled examples are enough to look for one kind of change in particular.

```bash
python -m satsr.monitor areas/eaton.json     # a web report, a GeoTIFF of changes, a GeoJSON of dated patches
```

Tested on houses that inspectors visited one by one after the January 2025 Los Angeles fires, with every choice made on one fire and the other scored once: a destroyed house outranks an undamaged one 97% of the time from the first image after the fire. It was tuned on fire. On war damage (Khan Younis, against the UN's damage points) it sees that a place has changed and when, for about half of the destroyed buildings, but not which building is gone. Enlarging the images before looking for change helps little, so the pipeline detects at 10 m and uses super-resolution to show what it found. Results, limits and how to rerun them: [MONITORING.md](MONITORING.md).

---

## How it is evaluated

The benchmark is the project. Things it does that most super-resolution results do not:

- **Real pairs as the exam.** 65 test tiles from 17 satellite images (WorldView-2 and GeoEye-1 over North Carolina after Hurricane Helene and Los Angeles after the January 2025 fires), each matched to a NOAA aircraft photo at 7.5 to 15 cm. Tiles are chosen where Microsoft's building footprints say there are buildings, located by cross-correlation, colour-matched, and the reference is warped onto the satellite's own geometry in 8 m patches, because roofs lean differently from different viewing angles. The warp is computed from the plain bicubic enlargement, so no model's output steers it ([satsr/realfine.py](satsr/realfine.py), [satsr/fidelity.py](satsr/fidelity.py)).
- **Measures beyond PSNR.** True detail (above), sharpness against the reference, contrast lost, detail invented, and whether the output still agrees with its input. On real pairs PSNR barely separates methods and even favours blur, because light and shadows differ between two photographs; these measures and the eyes decide.
- **Sharpening as a control.** Bicubic followed by an unsharp mask runs through the whole benchmark. A measure it can win is a measure of contrast.
- **Intervals that count images, not tiles.** Tiles cut from one satellite image are not independent, so each interval is a Student-t interval over whole images (or places).
- **The sensor blur is measured, not assumed.** Fitting the power spectrum of real 50 cm images against their aircraft references gives a blur of 0.40 to 0.65 input pixels, against the 0.39 usually assumed. A pixel-matching fit was tried first and is wrong for real pairs: leftover misplacement pushes it to the largest blur tried ([satsr/calibrate.py](satsr/calibrate.py)).
- **A blind visual review.** A self-contained review pack shows each scene's outputs shuffled behind letters, with bicubic, a GAN and the true reference hidden among them as controls ([satsr/review.py](satsr/review.py)).
- **A light table for looking closely.** Up to six methods side by side with synced zoom and a shared cursor, a swipe, a blink comparator that catches invented detail, every output size at once, and per-panel ratings and notes ([satsr/dashboard.py](satsr/dashboard.py)):

![The light table: four methods side by side on a real test tile, with per-method scores and ratings](results/figures/readme/light_table.png)

### What the benchmark found

- **Real pairs teach restraint, if their lighting is kept out.** Fine-tuning on 122 real satellite/aircraft pairs (Hurricane Melissa, Jamaica, 15 cm photos) with a plain pixel loss made the model blur (the photos are a different moment and angle, so blur is the safe bet). A loss that forgives a few pixels of misplacement fixed that, but the model then learned the aircraft photos' lighting and lifted shadows by 20 grey levels. Teaching only fine detail from the photos, and tying the output's brightness to the input, gave the default: the same true detail as before, a third of the invented detail, shadows unchanged.
- **Training data first, then size.** Trained on aerial imagery with the measured blur, the 0.7 M IMDN recovers more true detail on real satellite images than the 20.8 M HAT does as published (+8.6 [+4.2, +13.0], ×1000 at 20 cm). Given the same training, HAT recovers about twice as much as IMDN again (+12.3 [+6.9, +17.8] over it), though its training stopped at 6,000 iterations. An earlier version of this page said the opposite; it relied on the contrast measure.
- **What a pretrained model was trained on decides whether it transfers.** HAT, HAT-L, SwinIR and DAT, trained on cleanly shrunk photos, all land within 0.05 dB of bicubic and add little true detail (+3.5, ×1000 at 20 cm). The versions of SwinIR and Real-ESRNet trained on random blur, noise and compression add +22, without any training on aerial images here.
- **Simulated scores flatter the models trained on the same simulation.** A phase-1 model scored +2.15 dB on simulated inputs and +0.73 dB on real ones. That gap is why the real pairs exist.
- **The best checkpoint by validation PSNR was the untrained one.** On real pairs PSNR rewards blur, so the trainer ships the last checkpoint and logs sharpness and invented detail at every validation instead.

---

## Models

| Model | What it is | Use |
|:---|:---|:---|
| **`imdn_p2c`** (default) | `imdn_p2` fine-tuned with 122 real satellite/aircraft pairs (a quarter of each batch) that teach fine detail only, with the output's brightness tied to the input | real time and batch, 1.25× to 4×; weights CC BY-NC 4.0 |
| `imdn_p2` | IMDN, 0.7 M parameters, trained on 1,200 tiles of 10 cm Catalan orthophotos (ICGC, CC BY 4.0) degraded to 50 cm with the measured blur, noise and compression | crisper edges, more invented detail; weights CC BY 4.0, so usable commercially |
| `imdn_mix` | IMDN trained on real satellite band pairs mixed with simulated blur (phase 1) | the least invented detail of the trained models |
| `hat_p2` | HAT (20.8 M) trained exactly like `imdn_p2`, stopped at 6,000 iterations | the fair large-model comparison |
| 13 others | bicubic, Lanczos, IMDN, SwinIR, HAT, HAT-L, DAT, LIIF, Real-ESRGAN, Real-ESRNet, Real-SR and more, all hash-locked in [satsr/weights.lock.json](satsr/weights.lock.json) | benchmark baselines |

---

## Repository

```
satsr/
  enhance.py      photos, GeoTIFFs, video and cameras: the tool to use
  train2.py       the training recipe (one recipe for every network)
  traindata2.py   10 cm training tiles from ICGC Catalonia
  realfine.py     the real satellite-aircraft test pairs
  finedata.py     the drone test tiles (OpenAerialMap)
  finerun.py      the benchmark: every method, every output size, every measure
  fidelity.py     sharpness, invented and lost detail, input consistency, local alignment, intervals
  calibrate.py    the measured sensor blur
  review.py       the blind review pack
  dashboard.py    the light table
  methods.py      every method behind one interface
  monitor/        change monitoring over a Sentinel-2 series
areas/            areas to monitor, one small file each
results/          benchmark tables (Markdown and JSON), speed, figures
scripts/          phase scripts, figures, speed
tests/            67 tests
```

Reproduce: `python -m satsr.weights` (third-party weights, hash-checked), `python -m satsr.realfine build --event helene` and the other events, `python -m satsr.finerun --data real`, `python -m satsr.dashboard`. Heavy jobs on a shared machine go through `tools/heavy.sh`.

## Limits

- **10 cm from a single 50 cm image is not faithful.** At 5× every method loses most of the real detail; the 10 cm drone figure is the best case, on simulated inputs. The tool stops at 4×.
- **The drone tests use simulated inputs.** The real-pair tests are satellite (WorldView-2 and GeoEye-1). A real low-altitude/high-altitude drone pair set is the next test.
- **Trained on aerial orthophotos.** Oblique views and very different terrain are untested.
- **Licences.** The satellite imagery in the figures is Maxar Open Data, CC BY-NC 4.0, so the figures are for non-commercial use. The default `imdn_p2c` was fine-tuned on Maxar satellite images, so its weights are CC BY-NC 4.0 too; `imdn_p2` (`--model imdn_p2`) is trained only on CC BY 4.0 imagery and is the one for commercial use. Details in [NOTICE.md](NOTICE.md).

## Credits

Built by [Rami Kronbi](https://github.com/Kronbii), starting as an R&D project at CNRS-L (the National Council for Scientific Research, Lebanon). IMDN is by Hui et al. (ACM MM 2019); see [NOTICE.md](NOTICE.md) for every model, dataset and licence. A companion project, [thermal-super-resolution](https://github.com/Kronbii/thermal-super-resolution), runs IMDN on drone thermal cameras on a Jetson Orin.
