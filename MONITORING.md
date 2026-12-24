# Change monitoring with Sentinel-2

`satsr/monitor/` follows an area over years of free 10 m satellite images and reports what changed, where, and between which two dates. It was built around one question: super-resolution makes a single image nicer to look at, but does it help to see what happened to a place?

```bash
python -m satsr.monitor areas/eaton.json     # writes data/monitor/eaton/out/report.html, change.tif, patches.geojson, pois.csv
```

An area is a small JSON file: a box, a start date, the date from which to look for change, optional points of interest and an optional signature to look for (see [area.py](satsr/monitor/area.py)).

## How it works

| Step | What it does | Why |
|:---|:---|:---|
| **Images** ([stack.py](satsr/monitor/stack.py)) | Every usable Sentinel-2 L2A image of the box from the public archive, ten bands, clouds masked. Stops and continues at any point; `--update` adds new images. | L2A is surface reflectance, so the atmosphere is already removed. |
| **Corrections** ([correct.py](satsr/monitor/correct.py)) | Finds each image's shift against the series to 1/100 pixel and undoes it. | A shift looks like change along every edge. |
| **Normal year** ([detect.py](satsr/monitor/detect.py)) | Fits each pixel's own yearly cycle in every band to the images before the checking period. | Season, sun height and drying soil change every pixel without anything happening. |
| **Departure** | Observed minus expected, measured in units of the area's ordinary variation and of that pixel's own restlessness. | A field that always changes needs a larger change to count than a roof that never does. |
| **Alarm** | Two of the next three clear images must show the same change, stronger than a fixed level. Where the history is longer than about two and a quarter years, the run also says how much land that level would have flagged in the area's own past year. | One missed cloud raises no alarm. Strength is measured in units of each pixel's ordinary variation, so the same level can be tried on different places. |
| **Signature** ([signature.py](satsr/monitor/signature.py)) | Optionally looks for one kind of change, learned from a few labelled examples. | A new white roof is a stronger change than a burned house, so strength alone cannot tell them apart. A change must also resemble the signature, not only be large. |
| **Report** ([report.py](satsr/monitor/report.py)) | Dated patches, points of interest over time, and a before/now picture enlarged with super-resolution. | |

## Does it work?

It was tested on houses that inspectors visited one by one after the January 2025 Los Angeles fires (CAL FIRE's public records, "No Damage" included). Every choice was made on the Palisades fire, and the table below is the only time these methods were scored on the Eaton fire. AUC is the chance that a destroyed house scores higher than an undamaged one: 0.5 is guessing, 1 is perfect.

| AUC on Eaton: 8,676 destroyed, 6,096 undamaged | First image after | All 25 images after | First image, only undamaged houses within 40 m of a destroyed one | Same on Palisades |
|:---|---:|---:|---:|---:|
| Own history, in units of its usual variation (this project) | 0.967 [0.960, 0.972] | 0.983 [0.979, 0.987] | 0.926 [0.914, 0.936] | 0.925 |
| Own history, in units of the area's variation | 0.959 [0.951, 0.966] | 0.984 [0.980, 0.987] | 0.926 [0.914, 0.936] | 0.898 |
| Own history, plain size of the departure | 0.939 [0.924, 0.950] | 0.981 [0.977, 0.985] | 0.847 [0.823, 0.866] | 0.740 |
| Median of the period against the same season a year earlier | 0.941 [0.926, 0.952] | 0.981 [0.976, 0.984] | 0.854 [0.833, 0.872] | 0.715 |
| Drop in the burn index (NBR), same season | 0.948 [0.937, 0.958] | 0.957 [0.948, 0.965] | 0.869 [0.850, 0.889] | 0.820 |
| Drop in the vegetation index (NDVI), same season | 0.925 [0.909, 0.939] | 0.926 [0.912, 0.938] | 0.856 [0.834, 0.876] | 0.808 |
| t-test against the year before (as used on radar) | 0.721 [0.687, 0.754] | 0.969 [0.963, 0.975] | 0.556 [0.518, 0.597] | 0.461 |
| Last image before against first image after | 0.959 [0.948, 0.968] | - | 0.890 [0.870, 0.906] | 0.820 |

**When nobody says when.** This is the pipeline as it runs. It learns on the images up to a year before the fire, then watches that quiet year and the months after the fire as one stream. Its two alarm levels, and the rules for when a change counts as resembling the signature, were chosen on Palisades. That happened after the table above had been read, so Eaton is a fair test of them but not a blind one. Every third strip of each area was used.

| Palisades / Eaton (1,885 / 2,742 destroyed houses) | Months of history | Quiet ground alarmed in a year | Destroyed: found in the first image | Found by the end | Undamaged, over 40 m away: alarmed after the fire |
|:---|---:|---:|---:|---:|---:|
| Any strong change, all land | 19 | 4.9% / 8.6% | 22% / 35% | 85% / 92% | 5% / 3% |
| Any strong change, all land | 15 | 9.3% / 8.2% | 38% / 49% | 92% / 96% | 7% / 4% |
| Any strong change, all land | 12 | 26.1% / 13.2% | 62% / 69% | 96% / 97% | 10% / 5% |
| Any strong change, all land | 9 | 35.0% / 14.1% | 77% / 79% | 97% / 98% | 13% / 6% |
| Like a destroyed house, on mapped roofs | 19 | 1.1% / 0.4% | 80% / 91% | 93% / 97% | 11% / 6% |
| Like a destroyed house, on mapped roofs | 15 | 2.1% / 1.3% | 86% / 92% | 95% / 98% | 22% / 12% |
| Like a destroyed house, on mapped roofs | 12 | 7.5% / 6.4% | 91% / 95% | 95% / 97% | 36% / 28% |
| Like a destroyed house, on mapped roofs | 9 | 13.5% / 13.7% | 92% / 96% | 95% / 98% | 49% / 46% |

- **The false-alarm rate does not carry over exactly.** The level for any strong change was chosen to flag 5% of quiet land on Palisades, and flags 9% on Eaton. For a new area, treat it as a starting point.
- **History decides the false alarms.** With less than a full cycle of seasons behind it, the model has to guess the missing part of the year, and quiet land alarms. The pipeline asks for at least 15 months; two years or more is better, and lets it check its alarm level on the area's own past.
- **A few labelled houses are enough.** At the same false-alarm rate on Eaton, a signature from ten labelled houses there finds 95% of the destroyed ones in the first image, and the signature learned on the other fire finds 95% without any local label.
- **Undamaged houses near a fire also raise alarms afterwards** (last column): ash, burned gardens and clean-up are real changes. The method points to places to check; it does not certify a house as destroyed.

**How small?**

Changes of known size were added to the real series of places where nothing happened. With 1% of quiet places alarmed per year:

| Change | Looked for by | Half are seen from (Palisades / Eaton) | 9 in 10 are seen from |
|:---|:---|---:|---:|
| Roof lost to fire (measured) | strength | over 30 m / over 30 m | over 30 m / over 30 m |
| Roof lost to fire (measured) | signature | 24 m / 22 m | 30 m / 27 m |
| Slightly brighter or darker, 0.05 in every band | strength | over 30 m / over 30 m | over 30 m / over 30 m |
| Slightly brighter or darker, 0.05 in every band | signature | over 30 m / 24 m | over 30 m / 29 m |
| Strongly brighter or darker, 0.15 in every band | strength | 27 m / 18 m | over 30 m / 22 m |
| Strongly brighter or darker, 0.15 in every band | signature | 20 m / 14 m | 24 m / 18 m |

Sizes are the side of a square.

**Does super-resolution belong before the detection?** It helps a little, with our own model, and not equally on both fires. Every image was enlarged to 2.5 m first, and change was then detected on the enlarged series. Bicubic enlargement, plain and sharpened, is the control: it has the finer grid without any added detail. The enlargement models take four bands (red, green, blue, near infrared), so the comparison uses those four.

| Order, each building read over about 30 m | Palisades: gain in AUC | Eaton: gain in AUC |
|:---|---:|---:|
| Detect on the 10 m images, four bands | AUC 0.968 | AUC 0.946 |
| Detect on the 10 m images, all ten bands (the pipeline) | +0.006 [+0.002, +0.009] | +0.010 [+0.004, +0.016] |
| Bicubic to 2.5 m, then detect (control) | +0.003 [-0.000, +0.005] | +0.008 [+0.005, +0.010] |
| Bicubic and mild sharpening to 2.5 m, then detect (control) | +0.004 [+0.001, +0.007] | +0.008 [+0.005, +0.011] |
| Bicubic and strong sharpening to 2.5 m, then detect (control) | +0.005 [+0.002, +0.008] | +0.008 [+0.005, +0.012] |
| SEN2SR to 2.5 m, then detect | +0.002 [-0.002, +0.006] | +0.006 [+0.003, +0.008] |
| Our IMDN to 2.5 m, then detect | +0.006 [+0.002, +0.011] | +0.018 [+0.012, +0.025] |

Against the better sharpened control, our IMDN scores +0.001 [-0.002, +0.005] on Palisades (within the noise) and +0.010 [+0.006, +0.014] on Eaton (a real gain). SEN2SR, which was trained for exactly this step, scores -0.003 [-0.005, -0.001] and -0.003 [-0.004, -0.001]. So the pipeline detects at 10 m, on all ten bands, and uses super-resolution at the end, to look at what was found. Running our model over the whole series first means sixteen times as many pixels; it is worth trying again where the changes are smaller than a house in Los Angeles.

**Is the shift correction worth it?** Hardly, for these images. They arrive aligned to about a metre, and correcting that changes nothing measurable. The step stays as a safeguard: half a pixel (5 m) of error would cost accuracy on the first image.

| Palisades, AUC | Own history, first image | Last image before against first image after |
|:---|---:|---:|
| Shifts corrected | 0.966 | 0.941 |
| Shifts left in | 0.967 | 0.941 |
| Shifts left in, plus 0.5 pixel of error | 0.950 | 0.938 |

## What it cannot do yet

- **It has only been tested on fire.** Burned suburbs in one city, two fires on the same day, single-family wooden houses. Collapsed concrete, single strikes and demolition look different and have not been tested against ground truth.
- **The kind of change is a hint.** Except for burned ground, the labels in the report (vegetation lost, surface brighter and so on) follow simple colour rules that have not been validated. Plastic greenhouses, new roofs, rubble and cleared soil all count as "surface brighter" until local examples teach it otherwise.
- **Clouds decide the delay.** Three clear images took 45 days here. In a cloudy winter it takes longer. Radar (Sentinel-1) sees through clouds and is the obvious next source.
- **The history must be quiet, and long enough.** Whatever happened before the checking period counts as ordinary life.
- **A building signature needs a building map.** It only looks where OpenStreetMap shows buildings, and those maps have gaps. The search for any strong change covers all land.

## Reproduce

```bash
tools/heavy.sh python -m satsr.monitor.bench areas/palisades.json --save-signature
tools/heavy.sh python -m satsr.monitor.bench areas/eaton.json
tools/heavy.sh python -m satsr.monitor.alarmtest areas/eaton.json
tools/heavy.sh python -m satsr.monitor.srtest areas/eaton.json
tools/heavy.sh python -m satsr.monitor.limits areas/palisades.json areas/eaton.json
tools/heavy.sh python scripts/monitor_shift_test.py areas/palisades.json
```

Data: modified Copernicus Sentinel-2 data (2022 to 2025), read from the [Earth Search](https://earth-search.aws.element84.com/v1) catalogue; CAL FIRE damage inspection (DINS) public records; building footprints © OpenStreetMap contributors (ODbL).
