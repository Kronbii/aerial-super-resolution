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
| **Still there?** | Every change is followed to the latest images: at least half of it must still show in the last five clear ones to count as still changed. A pixel whose change has passed is watched again. | A wet winter or a flooded field raises an alarm and passes. A lost roof does not. Over years of watching, what passes would otherwise pile up on the map, and would hide what happens to the same pixel later. |
| **Places** | For a village or a neighbourhood: date by date, the share of its roofs (or of its ground) that is in a changed state, further from its normal year than 95% of untouched ground gets. | An alarm needs a strong change. A concrete house and its rubble have nearly the same colour, so most of a wrecked village stays under the alarm level, yet the village as a whole is plainly not where it was. |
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

**Does it last?** The pipeline keeps apart what is still changed and what has passed.

| | Palisades (rule chosen here) | Eaton (test) |
|:---|---:|---:|
| Quiet land that raises an alarm in a year | 5.2% | 9.6% |
| ... and still shows the change at the end of that year | 2.4% | 5.1% |
| Destroyed houses that raise an alarm after the fire | 85.1% | 92.2% |
| ... and still show the change six months later | 80.9%, and 3.0% too recent to say | 90.0%, and 1.1% too recent to say |
| Undamaged houses, over 40 m away, that raise an alarm after the fire / still show it | 5.5% / 4.4% | 2.6% / 1.4% |
| With only two images a month: quiet land that alarms / destroyed houses that do | 4.4% / 86.6% | 6.4% / 91.1% |

- **About half of the alarms on quiet land pass within the year**, and nearly every destroyed house that was found still shows the change six months later. The report shows what is still changed and lists the rest apart.
- **A change that passed does not hide a later one.** The figures above already include watching a pixel again after its change has passed.
- **Two images a month are enough to find the houses.** The series was thinned to the two clearest images of each month, history included. Fewer images make the dating coarser: a change is confirmed by three clear images, which then span about six weeks.

**How much of a place has changed?** An alarm asks for a strong change in three images in a row. Counting over a place can use a weaker sign: the middle of five clear images, compared with the level that 5% of untouched ground passes.

| In a changed state | Palisades (levels chosen here) | Eaton (test) |
|:---|---:|---:|
| Untouched roofs, at the end of the quiet year | 5.2% | 4.1% |
| Untouched land of any kind, at the end of the quiet year | 4.8% | 8.2% |
| Destroyed houses, six months after the fire | 99.3% | 99.2% |
| Undamaged houses over 40 m away, six months after the fire | 20.2% | 12.7% |

- **Nearly every destroyed house is in a changed state**, including those too faint for an alarm, at a false count of about 5% on roofs. Open land is less steady: its level let 5% through where it was chosen and more on the other fire.
- **This is for counting, not for pointing.** One pixel in a changed state proves little, since one in twenty untouched pixels is too. Half the roofs of a village is another matter. The report gives each place this share over time, next to the share with a strong, dated change.
- **It has no date of its own.** The report says between which dates most of a place's rise happened.

**And war damage?** It was tried on Khan Younis in the Gaza Strip, where the United Nations' satellite centre (UNOSAT) marked damaged buildings on very sharp images at fourteen dates up to October 2025. Nearly everything there changed, so destroyed buildings cannot be compared with untouched ones. They can be compared with themselves: buildings first seen destroyed in different periods should each move in their own period.

| Buildings the UN first saw destroyed | How many | In a changed state just before that period | Two months after it | At the end (2025-09) |
|:---|---:|---:|---:|---:|
| between 2023-11-26 and 2024-01-07 | 3,276 | 10% | 36% | 40% |
| between 2024-01-07 and 2024-02-29 | 4,553 | 9% | 27% | 38% |
| between 2024-05-03 and 2024-07-06 | 676 | 5% | 50% | 51% |
| between 2025-04-04 and 2025-07-08 | 16,746 | 6% | 50% | 51% |
| between 2025-07-08 and 2025-10-11 | 4,867 | 52% | - | 49% |
| damaged, never seen destroyed | 15,272 | | | 40% |

The strong, dated alarm fires at 7% of the 32,039 buildings listed as destroyed. Where it fires, its dates meet the analysts' 48% of the time, against 32% for dates dealt out at random.

- **It responds to destruction, at the right time, for a third to a half of the buildings.** Four of the five groups sit near the 5 to 10% of untouched roofs until their own period and then jump: to about half in summer, to about a third in winter, when wet rubble and weeds look more like the ground did before. The fifth group had already moved one period before the analysts marked it.
- **The alarm tuned on fires misses concrete.** A burned wooden house turns from roof to ash. A concrete house and its rubble have nearly the same colour, so the strong, dated alarm finds few of them. The weaker changed-state count is what carries over.
- **It does not say which building is gone.** Half found is a coin toss for one building. By the end, buildings that were only damaged, and buildings among tents, score like destroyed ones. What it gives is how much of a place has changed and when.

**Does radar do better there?** Yes. A concrete building and its rubble have the same colour, but radar answers to shape and roughness, not colour: flat roofs and walls reflect a pulse in a few directions, a heap of rubble in all of them. Sentinel-1 passes over every few days, through clouds, and is as free as Sentinel-2. The idea is that of [Ballinger's pixel-wise t-test](https://arxiv.org/abs/2405.06323): compare the mean echo of many passes before and after, track by track, with the scatter between passes. Before is May to 6 October 2023, after is 8 July to 12 October 2025; these rules were fixed before the first radar result, the comparison with moderately damaged buildings included.

| AUC, 0.5 is a coin toss | Destroyed against intact | the same, neighbours only | the same, equal size | Destroyed against moderately damaged | the same, neighbours only |
|:---|---:|---:|---:|---:|---:|
| Radar, before the war against summer 2025 | 0.84 | 0.79 | 0.87 | 0.73 | 0.60 |
| Radar, control: two halves of the quiet year | 0.64 | 0.59 | 0.62 | 0.44 | 0.51 |
| Colour (Sentinel-2), the pipeline's alarm | 0.42 | 0.39 | 0.47 | 0.52 | 0.52 |

14,114 destroyed, 4,557 moderately damaged and 1,274 intact buildings, each measured over its mapped outline, from 60 radar passes on three tracks. Radar clearly sees what colour does not: over destroyed buildings the echo rose by 1.3 dB (VV, median), over moderately damaged ones by 0.5, and over intact ones it fell by 0.4. Two cautions. The control is not at 0.50: the buildings that were later destroyed already varied more in the quiet year, so part of the first column belongs to the place, not to the building. And a good ranking is not yet a map: with the level set so that 5% of the intact buildings are flagged, it flags 18% of those destroyed by April 2025. Per cell of 250 m, the share of flagged buildings follows the share the UN marked destroyed with a rank correlation of 0.57. So radar says which neighbourhoods were destroyed, and only leans the right way for one building. Its real resolution is about 20 m, and the median building here is 160 m2.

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

**Can a model draw the buildings directly?** [MOSS](https://arxiv.org/abs/2612.24898) (Chenu, 2026) skips the sharper image and predicts a 0.6 m building map from a season of 10 m images. Its published model for American buildings was fed our images of January to June of each year, unchanged: the input settings were chosen on Palisades by the mapped roofs alone, and Eaton was the test. Without any training here (whether its American training data include Los Angeles is not known), its map of 2024 tells roofed from open ground 91% of the time, and over the houses that burned its building probability falls from 0.30 to 0.00 (median). As a detector it is weaker than comparing every pixel with its own past: AUC 0.768 for destroyed against undamaged houses, where the pipeline's own measure reaches 0.967 with a single image; 0.67 for houses under 100 m2 and 0.88 for those over 400. In the quiet year before, it is at chance (0.50), as it should be. Looked at afterwards, its weak side is finding houses at all, not noticing that they are gone: it gave only 25% of the houses that later burned a probability over one half, but 95% of those then lost most of it (undamaged ones: 10%). That makes it a way to show what stood where, and a second opinion on large buildings, rather than a replacement for the alarm. Its code and weights are not in this repository: their licence forbids military, intelligence and surveillance uses and extends to whatever is made with them.

On the war damage of Khan Younis (the UN's points, as above) the picture is different. MOSS sees less there: its map of 2023 tells roofed from open ground 79% of the time. The number fixed beforehand, destroyed against intact buildings, is AUC 0.62 (0.65 between neighbours), but it is not a fair yardstick: the few intact buildings were hardly seen in 2023 either, and the same comparison gives 0.41 in the quiet year instead of 0.50. Destroyed against moderately damaged buildings is fairer, since both were seen equally well before the war (0.50). There the share of the building that is left on the map gives AUC 0.70 (0.69 between neighbours, 0.51 in the quiet year), where our own measure gives 0.54. Of the buildings it saw reasonably well, 86% of the destroyed, 72% of the severely and 55% of the moderately damaged lost most of their probability, against 6% in the quiet year. This comparison was chosen after the first result, so it needs to be confirmed on another town.

**Is the shift correction worth it?** Hardly, for these images. They arrive aligned to about a metre, and correcting that changes nothing measurable. The step stays as a safeguard: half a pixel (5 m) of error would cost accuracy on the first image.

| Palisades, AUC | Own history, first image | Last image before against first image after |
|:---|---:|---:|
| Shifts corrected | 0.966 | 0.941 |
| Shifts left in | 0.967 | 0.941 |
| Shifts left in, plus 0.5 pixel of error | 0.950 | 0.938 |

## What it cannot do yet

- **It was tuned on fire and tested once on war damage.** Burned suburbs of wooden houses are the easy case. On collapsed concrete (Khan Younis, above) it sees that a place has changed and when, not which building is gone. Single strikes on single buildings have not been tested.
- **The kind of change is a hint.** Except for burned ground, the labels in the report (vegetation lost, surface brighter and so on) follow simple colour rules that have not been validated. Plastic greenhouses, new roofs, rubble and cleared soil all count as "surface brighter" until local examples teach it otherwise.
- **Clouds decide the delay.** Three clear images took 45 days here. In a cloudy winter it takes longer. Radar (Sentinel-1) sees through clouds; it is tested above and shown in the report beside colour (`--compare`), but it does not date a change yet.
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
tools/heavy.sh python -m satsr.monitor.radar areas/khan_younis.json              # 1.6 GB of Sentinel-1
tools/heavy.sh python -m satsr.monitor.radar areas/khan_younis.json --compare    # adds radar to the report, no download
tools/heavy.sh python scripts/audit/radar_conflict.py areas/khan_younis.json data/unosat_gaza/points.csv
tools/heavy.sh python scripts/audit/moss_test.py setup areas/palisades.json      # needs MOSS in data/moss/, see scripts/audit/moss_model.py
tools/heavy.sh python scripts/audit/moss_test.py test areas/eaton.json smooth
tools/heavy.sh python scripts/audit/moss_conflict.py areas/khan_younis.json data/unosat_gaza/points.csv
tools/heavy.sh python scripts/audit/radar_and_moss.py areas/khan_younis.json data/unosat_gaza/points.csv
tools/heavy.sh python scripts/audit/lasting.py areas/eaton.json --again    # and with --per-month 2
tools/heavy.sh python -m satsr.monitor areas/khan_younis.json && python -m satsr.monitor.conflict areas/khan_younis.json points.csv
tools/heavy.sh python scripts/audit/conflict_timing.py areas/khan_younis.json points.csv
```

Data: modified Copernicus Sentinel-2 data (2022 to 2025), read from the [Earth Search](https://earth-search.aws.element84.com/v1) catalogue; CAL FIRE damage inspection (DINS) public records; UNITAR-UNOSAT, Gaza Strip comprehensive damage assessment, 11 October 2025; building footprints © OpenStreetMap contributors (ODbL).
