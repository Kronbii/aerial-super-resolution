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

@@DETECTORS@@

**When nobody says when.** This is the pipeline as it runs. It learns on the images up to a year before the fire, then watches that quiet year and the months after the fire as one stream. Its two alarm levels, and the rules for when a change counts as resembling the signature, were chosen on Palisades. That happened after the table above had been read, so Eaton is a fair test of them but not a blind one. Every third strip of each area was used.

@@ALARMS@@

- **The false-alarm rate does not carry over exactly.** The level for any strong change was chosen to flag 5% of quiet land on Palisades, and flags 9% on Eaton. For a new area, treat it as a starting point.
- **History decides the false alarms.** With less than a full cycle of seasons behind it, the model has to guess the missing part of the year, and quiet land alarms. The pipeline asks for at least 15 months; two years or more is better, and lets it check its alarm level on the area's own past.
- **A few labelled houses are enough.** @@LABELS@@
- **Undamaged houses near a fire also raise alarms afterwards** (last column): ash, burned gardens and clean-up are real changes. The method points to places to check; it does not certify a house as destroyed.

**Does it last?** The pipeline keeps apart what is still changed and what has passed.

@@LASTING@@

- **About half of the alarms on quiet land pass within the year**, and nearly every destroyed house that was found still shows the change six months later. The report shows what is still changed and lists the rest apart.
- **A change that passed does not hide a later one.** The figures above already include watching a pixel again after its change has passed.
- **Two images a month are enough to find the houses.** The series was thinned to the two clearest images of each month, history included. Fewer images make the dating coarser: a change is confirmed by three clear images, which then span about six weeks.

**How much of a place has changed?** An alarm asks for a strong change in three images in a row. Counting over a place can use a weaker sign: the middle of five clear images, compared with the level that 5% of untouched ground passes.

@@STATE@@

- **Nearly every destroyed house is in a changed state**, including those too faint for an alarm, at a false count of about 5% on roofs. Open land is less steady: its level let 5% through where it was chosen and more on the other fire.
- **This is for counting, not for pointing.** One pixel in a changed state proves little, since one in twenty untouched pixels is too. Half the roofs of a village is another matter. The report gives each place this share over time, next to the share with a strong, dated change.
- **It has no date of its own.** The report says between which dates most of a place's rise happened.

**And war damage?** It was tried on Khan Younis in the Gaza Strip, where the United Nations' satellite centre (UNOSAT) marked damaged buildings on very sharp images at fourteen dates up to October 2025. Nearly everything there changed, so destroyed buildings cannot be compared with untouched ones. They can be compared with themselves: buildings first seen destroyed in different periods should each move in their own period.

@@WAR@@

- **It responds to destruction, at the right time, for a third to a half of the buildings.** Four of the five groups sit near the 5 to 10% of untouched roofs until their own period and then jump: to about half in summer, to about a third in winter, when wet rubble and weeds look more like the ground did before. The fifth group had already moved one period before the analysts marked it.
- **The alarm tuned on fires misses concrete.** A burned wooden house turns from roof to ash. A concrete house and its rubble have nearly the same colour, so the strong, dated alarm finds few of them. The weaker changed-state count is what carries over.
- **It does not say which building is gone.** Half found is a coin toss for one building. By the end, buildings that were only damaged, and buildings among tents, score like destroyed ones. What it gives is how much of a place has changed and when.

**Does radar do better there?** Yes. A concrete building and its rubble have the same colour, but radar answers to shape and roughness, not colour: flat roofs and walls reflect a pulse in a few directions, a heap of rubble in all of them. Sentinel-1 passes over every few days, through clouds, and is as free as Sentinel-2. The idea is that of [Ballinger's pixel-wise t-test](https://arxiv.org/abs/2405.06323): compare the mean echo of many passes before and after, track by track, with the scatter between passes. Before is May to 6 October 2023, after is 8 July to 12 October 2025; these rules were fixed before the first radar result, the comparison with moderately damaged buildings included.

@@RADAR@@

**How small?**

@@LIMITS@@

**Does super-resolution belong before the detection?** It helps a little, with our own model, and not equally on both fires. Every image was enlarged to 2.5 m first, and change was then detected on the enlarged series. Bicubic enlargement, plain and sharpened, is the control: it has the finer grid without any added detail. The enlargement models take four bands (red, green, blue, near infrared), so the comparison uses those four.

@@SR@@

@@SRGAIN@@ So the pipeline detects at 10 m, on all ten bands, and uses super-resolution at the end, to look at what was found. Running our model over the whole series first means sixteen times as many pixels; it is worth trying again where the changes are smaller than a house in Los Angeles.

**Can a model draw the buildings directly?** [MOSS](https://arxiv.org/abs/2612.24898) (Chenu, 2026) skips the sharper image and predicts a 0.6 m building map from a season of 10 m images. Its published model for American buildings was fed our images of January to June of each year, unchanged: the input settings were chosen on Palisades by the mapped roofs alone, and Eaton was the test. @@MOSS@@ That makes it a way to show what stood where, and a second opinion on large buildings, rather than a replacement for the alarm. Its code and weights are not in this repository: their licence forbids military, intelligence and surveillance uses and extends to whatever is made with them.

On the war damage of Khan Younis (the UN's points, as above) the picture is different. @@MOSSWAR@@

**Is the shift correction worth it?** Hardly, for these images. They arrive aligned to about a metre, and correcting that changes nothing measurable. The step stays as a safeguard: half a pixel (5 m) of error would cost accuracy on the first image.

@@SHIFT@@

## What it cannot do yet

- **It was tuned on fire and tested once on war damage.** Burned suburbs of wooden houses are the easy case. On collapsed concrete (Khan Younis, above) it sees that a place has changed and when, not which building is gone. Single strikes on single buildings have not been tested.
- **The kind of change is a hint.** Except for burned ground, the labels in the report (vegetation lost, surface brighter and so on) follow simple colour rules that have not been validated. Plastic greenhouses, new roofs, rubble and cleared soil all count as "surface brighter" until local examples teach it otherwise.
- **Clouds decide the delay.** Three clear images took @@DELAY@@ here. In a cloudy winter it takes longer. Radar (Sentinel-1) sees through clouds; it is tested above and shown in the report beside colour (`--compare`), but it does not date a change yet.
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
