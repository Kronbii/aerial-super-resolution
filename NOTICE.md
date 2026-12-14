# Third-party code, weights and data

This repository's own code is MIT-licensed (see LICENSE). It uses,
but does not redistribute, the following. Check each licence before any
operational or commercial use.

## Imagery (downloaded by `python -m satsr.data`, never committed)

| Source | Used for | Licence |
|:---|:---|:---|
| [Maxar Open Data Program](https://www.maxar.com/open-data) (`s3://maxar-opendata`) | test, val and train tiles | CC BY-NC 4.0 |
| [OpenAerialMap](https://openaerialmap.org), Maxar image of Beirut, 2020-06-09 | the `beirut` test split | CC BY-NC 4.0 |
| [OpenAerialMap](https://openaerialmap.org) drone and aerial mosaics (item ids in `satsr/manifests/fine.json`) | phase-2 ground truth at 0.05 m | CC BY 4.0 per item; each tile's licence and provider are in the manifest |
| [ICGC orto-local](https://datacloud.icgc.cat/datacloud/orto-local/tif_unzip/), 10 cm orthophotos of Catalan towns (files in `satsr/manifests/train2.json`) | phase-2 training tiles | CC BY 4.0 (Institut Cartogràfic i Geològic de Catalunya) |
| [NOAA Emergency Response Imagery](https://noaa-eri-pds.s3.amazonaws.com/) (files in `satsr/manifests/realfine.json`) | phase-2 real-pair references | public domain (U.S. government work) |

Both are non-commercial licences. A model trained on these tiles inherits
that restriction for anything derived from the data; for an operational
system, retrain on imagery the operator is licensed to use.

## Building footprints

[Microsoft Global ML Building Footprints](https://github.com/microsoft/GlobalMLBuildingFootprints),
CDLA-Permissive-2.0. Used to choose test tiles that contain buildings, and to train and
score the building detectors (`satsr/labels.py`, `satsr/segment.py`, `satsr/buildscore.py`).

## Code

- `satsr/models/imdn_arch.py` follows the IMDN network of Hui et al. (ACM MM
  2019) as published at https://github.com/Zheng222/IMDN, with the same
  parameter names so the authors' checkpoints load. That repository declares
  no licence.
- `satsr/models/liif_arch.py` follows LIIF (Chen et al., CVPR 2021) as published at
  https://github.com/yinboc/liif (BSD 3-Clause, Copyright (c) 2020 Yinbo Chen), with the
  same parameter names so the authors' checkpoint loads.
- [spandrel](https://github.com/chaiNNer-org/spandrel) (MIT) loads the
  third-party checkpoints below.
- [LPIPS](https://github.com/richzhang/PerceptualSimilarity) (BSD-2-Clause).

## Weights (downloaded by `python -m satsr.weights`, never committed)

| Model | Source | Licence |
|:---|:---|:---|
| IMDN x2/x3/x4 (DIV2K) | https://github.com/Zheng222/IMDN | none declared |
| SwinIR-M classical x2/x4/x8, real-world x4 (PSNR) | https://github.com/JingyunLiang/SwinIR | Apache-2.0 |
| HAT x4 (ImageNet-pretrained) | https://github.com/XPixelGroup/HAT | Apache-2.0 |
| Real-ESRGAN / Real-ESRNet x4plus | https://github.com/xinntao/Real-ESRGAN | BSD-3-Clause |

SHA-256 of every downloaded file is pinned in `satsr/weights.lock.json`.
All of these were trained on DIV2K/Flickr2K/ImageNet-style photos, whose own
terms apply to the training data.

## This project's weights

- `imdn_p2c` (release v1.1, the default) is `imdn_p2` fine-tuned with real pairs: Maxar Open Data
  satellite images (CC BY-NC 4.0) of Hurricane Melissa against NOAA aerial photos (public domain).
  Its weights inherit CC BY-NC 4.0: non-commercial use, with credit to Maxar Technologies (Maxar
  Open Data Program), the ICGC and NOAA.
- `imdn_p2` (release v1.0) was trained only on ICGC orthophotos (CC BY 4.0, Institut Cartogràfic i
  Geològic de Catalunya), starting from the IMDN authors' DIV2K weights. Credit the ICGC. It is the
  one to use commercially.
- The phase-1 models (`imdn_real`, `imdn_mix`, `imdn_sat`) were trained on Maxar Open Data
  (CC BY-NC 4.0) and are not published.
