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

@@DETECTORS@@

**When nobody says when.** This is the pipeline as it runs. It learns on the images up to a year before the fire, then watches that quiet year and the months after the fire as one stream. Its two alarm levels, and the rules for when a change counts as resembling the signature, were chosen on Palisades. That happened after the table above had been read, so Eaton is a fair test of them but not a blind one. Every third strip of each area was used.

@@ALARMS@@

- **The false-alarm rate does not carry over exactly.** The level for any strong change was chosen to flag 5% of quiet land on Palisades, and flags 9% on Eaton. For a new area, treat it as a starting point.
- **History decides the false alarms.** With less than a full cycle of seasons behind it, the model has to guess the missing part of the year, and quiet land alarms. The pipeline asks for at least 15 months; two years or more is better, and lets it check its alarm level on the area's own past.
- **A few labelled houses are enough.** @@LABELS@@
- **Undamaged houses near a fire also raise alarms afterwards** (last column): ash, burned gardens and clean-up are real changes. The method points to places to check; it does not certify a house as destroyed.

**How small?**

@@LIMITS@@

**Does super-resolution belong before the detection?** It helps a little, with our own model, and not equally on both fires. Every image was enlarged to 2.5 m first, and change was then detected on the enlarged series. Bicubic enlargement, plain and sharpened, is the control: it has the finer grid without any added detail. The enlargement models take four bands (red, green, blue, near infrared), so the comparison uses those four.

@@SR@@

@@SRGAIN@@ So the pipeline detects at 10 m, on all ten bands, and uses super-resolution at the end, to look at what was found. Running our model over the whole series first means sixteen times as many pixels; it is worth trying again where the changes are smaller than a house in Los Angeles.

**Is the shift correction worth it?** Hardly, for these images. They arrive aligned to about a metre, and correcting that changes nothing measurable. The step stays as a safeguard: half a pixel (5 m) of error would cost accuracy on the first image.

@@SHIFT@@

## What it cannot do yet

- **It has only been tested on fire.** Burned suburbs in one city, two fires on the same day, single-family wooden houses. Collapsed concrete, single strikes and demolition look different and have not been tested against ground truth.
- **The kind of change is a hint.** Except for burned ground, the labels in the report (vegetation lost, surface brighter and so on) follow simple colour rules that have not been validated. Plastic greenhouses, new roofs, rubble and cleared soil all count as "surface brighter" until local examples teach it otherwise.
- **Clouds decide the delay.** Three clear images took @@DELAY@@ here. In a cloudy winter it takes longer. Radar (Sentinel-1) sees through clouds and is the obvious next source.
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
