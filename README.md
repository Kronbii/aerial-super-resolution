# Aerial Super-Resolution

**Sharper drone and satellite imagery, live from a video feed or as a georeferenced batch job, measured against real aircraft photos rather than only simulations.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-red.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-42%20passing-brightgreen.svg)](tests/test_core.py)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<p align="center"><img src="results/figures/readme/swipe.gif" width="480" alt="A swipe between bicubic and this project's model on a real 50 cm WorldView-2 image of mobile homes and a road in North Carolina, enlarged to 20 cm"></p>
<p align="center"><sub>A real 50 cm WorldView-2 image after Hurricane Helene, enlarged to 20 cm: bicubic on one side, this project on the other.</sub></p>

<table>
<tr>
<td align="center" width="25%"><b>43% less</b><br><sub>real detail lost than bicubic at 20 cm, inventing a third as much as before, on 65 real satellite tiles</sub></td>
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

### Recovered versus invented

![Detail lost against detail invented for every method on the real test set at 20 cm](results/figures/readme/fidelity_20cm.png)

Sharper is easy; sharper *and true* is the job. Each dot is a method. The large pretrained transformers (HAT, SwinIR, DAT) sit next to bicubic: on real satellite input they barely change it. The GAN (Real-ESRGAN) recovers the most detail but invents the most. The default model recovers 43% of what bicubic loses and invents little more than the pretrained ones. It got there in two steps: training on aerial imagery with the measured sensor blur recovered the detail (the "synthetic training only" dot), then fine-tuning on real satellite/aircraft pairs cut what it invents to a third while keeping the detail.

| 20 cm from 50 cm, 65 real test tiles | Detail lost ↓ | Invented ↓ | LPIPS ↓ |
|:---|---:|---:|---:|
| Bicubic | 50.6 | 0.3 | 0.606 |
| HAT, pretrained (20.8 M parameters) | 44.8 | 0.5 | 0.581 |
| HAT, retrained here like imdn_p2 | 35.2 | 2.3 | 0.462 |
| Real-ESRGAN (GAN) | 20.8 | 2.7 | 0.394 |
| imdn_p2, synthetic training only | 26.9 | 2.4 | 0.474 |
| **imdn_p2c, this project's default (0.7 M)** | **28.8** | **0.8** | 0.490 |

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

## How it is evaluated

The benchmark is the project. Things it does that most super-resolution results do not:

- **Real pairs as the exam.** 65 test tiles from 17 satellite images (WorldView-2 and GeoEye-1 over North Carolina after Hurricane Helene and Los Angeles after the January 2025 fires), each matched to a NOAA aircraft photo at 7.5 to 15 cm. Tiles are chosen where Microsoft's building footprints say there are buildings, located by cross-correlation, colour-matched, and the reference is warped onto the satellite's own geometry in 8 m patches, because roofs lean differently from different viewing angles. The warp is computed from the plain bicubic enlargement, so no model's output steers it ([satsr/realfine.py](satsr/realfine.py), [satsr/fidelity.py](satsr/fidelity.py)).
- **Measures beyond PSNR.** Sharpness against the reference, real detail lost, detail invented, and whether the output still agrees with its input. On real pairs PSNR barely separates methods and even favours blur, because light and shadows differ between two photographs; these measures and the eyes decide.
- **Intervals that count images, not tiles.** Tiles cut from one satellite image are not independent, so confidence intervals resample whole images (or places).
- **The sensor blur is measured, not assumed.** Fitting the power spectrum of real 50 cm images against their aircraft references gives a blur of 0.40 to 0.65 input pixels, against the 0.39 usually assumed. A pixel-matching fit was tried first and is wrong for real pairs: leftover misplacement pushes it to the largest blur tried ([satsr/calibrate.py](satsr/calibrate.py)).
- **A blind visual review.** A self-contained review pack shows each scene's outputs shuffled behind letters, with bicubic, a GAN and the true reference hidden among them as controls ([satsr/review.py](satsr/review.py)).
- **A light table for looking closely.** Up to six methods side by side with synced zoom and a shared cursor, a swipe, a blink comparator that catches invented detail, every output size at once, and per-panel ratings and notes ([satsr/dashboard.py](satsr/dashboard.py)):

![The light table: four methods side by side on a real test tile, with per-method scores and ratings](results/figures/readme/light_table.png)

### What the benchmark found

- **Real pairs teach restraint, if their lighting is kept out.** Fine-tuning on 122 real satellite/aircraft pairs (Hurricane Melissa, Jamaica, 15 cm photos) with a plain pixel loss made the model blur (the photos are a different moment and angle, so blur is the safe bet). A loss that forgives a few pixels of misplacement fixed that, but the model then learned the aircraft photos' lighting and lifted shadows by 20 grey levels. Teaching only fine detail from the photos, and tying the output's brightness to the input, gave the default: nearly the same real detail as before, a third of the invented detail, shadows unchanged.
- **Training data beats architecture.** The same small IMDN goes from no better than bicubic to recovering half the lost detail when trained on aerial imagery with the measured blur. HAT, retrained the same way (stopped at 6,000 iterations once its validation curve had been flat since 2,000), improves a lot on its pretrained self but still loses more real detail than IMDN on the real test (35.2 against 26.9 per 100 at 20 cm), invents about as much, and is about 150× slower.
- **Big pretrained models do not transfer to real satellite input.** HAT, HAT-L, SwinIR and DAT land within 0.05 dB of each other and of bicubic.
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
results/          benchmark tables (Markdown and JSON), speed, figures
scripts/          phase scripts, figures, speed
tests/            42 tests
```

Reproduce: `python -m satsr.weights` (third-party weights, hash-checked), `python -m satsr.realfine build --event helene` and the other events, `python -m satsr.finerun --data real`, `python -m satsr.dashboard`. Heavy jobs on a shared machine go through `tools/heavy.sh`.

## Limits

- **10 cm from a single 50 cm image is not faithful.** At 5× every method loses most of the real detail; the 10 cm drone figure is the best case, on simulated inputs. The tool stops at 4×.
- **The drone tests use simulated inputs.** The real-pair tests are satellite (WorldView-2 and GeoEye-1). A real low-altitude/high-altitude drone pair set is the next test.
- **Trained on aerial orthophotos.** Oblique views and very different terrain are untested.
- **Licences.** The satellite imagery in the figures is Maxar Open Data, CC BY-NC 4.0, so the figures are for non-commercial use. The default `imdn_p2c` was fine-tuned on Maxar satellite images, so its weights are CC BY-NC 4.0 too; `imdn_p2` (`--model imdn_p2`) is trained only on CC BY 4.0 imagery and is the one for commercial use. Details in [NOTICE.md](NOTICE.md).

## Credits

Built by [Rami Kronbi](https://github.com/Kronbii), starting as an R&D project at CNRS-L (the National Council for Scientific Research, Lebanon). IMDN is by Hui et al. (ACM MM 2019); see [NOTICE.md](NOTICE.md) for every model, dataset and licence. A companion project, [thermal-super-resolution](https://github.com/Kronbii/thermal-super-resolution), runs IMDN on drone thermal cameras on a Jetson Orin.
