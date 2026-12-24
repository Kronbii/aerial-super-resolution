# Audit of the benchmark

In December 2026, halfway through the project, the whole pipeline was audited for anything that
makes a result look better than it is: an independent code review plus a pass of my own. This is
the list it produced, kept public on purpose. Each item says what it affects and whether it has
been fixed, flagged in the reports, or is still open. Phase 1 is ×4 and ×10 on satellite band
pairs; phase 2 is 50 cm imagery to 40, 30, 20 and 10 cm. Step numbers refer to the plan the
audit fed into; the fixes since are in the git history and the [README](README.md).

## 1. Mistakes and weak points

Ranked by how much they could change a conclusion. "Status" says whether it is fixed, flagged
in the reports, or still open.

### A. Results that look better than they are

| # | Problem | What it affects | Status |
|:-:|:---|:---|:---|
| A1 | **A model trained on our own simulated blur is tested on the same simulated blur.** `imdn_sat` was trained with the exact sensor model that makes the test inputs. Its scores on simulated inputs are circular. Phase 1 proved it: +2.47 dB on simulated ×4 inputs, **−1.33 dB on real ones**. | Every simulated-input table. In phase 2 it is the "tuned" model that leads from 30 cm down; that lead is an upper bound, not a result. | Flagged in the reports, but it was still shown as the headline column in the phase-2 summary. Treat it as a ceiling only. The same applies to `imdn_mix` (see E4). |
| A2 | **Phase 2 is simulated at both ends.** The 50 cm input and the references at 40/30/20/10 cm are all made from drone imagery with our own blur model. No real satellite image is involved. Drone images also differ from satellite ones: no atmosphere, different viewing angle, different noise, and JPEG compression in the sources. | All of `results/fine.md`. It can rank methods; it cannot say what happens on real 50 cm imagery. | Addressed: a real satellite-aircraft test set now exists (65 tiles, 17 images); the drone tests stay as a second, simulated benchmark. |
| A3 | **The 40 cm ranking depends on a choice I made.** The reference at each size is blurred by our sensor model. Scored against an unblurred average instead (3 tiles, `scripts/phase2/ref_sensitivity.py`), the 40 cm order flips: LIIF's lead disappears and our models move to the top (`imdn_mix` goes from +0.4 to +3.1 dB). At 30, 20 and 10 cm the order is unchanged. | The claim "LIIF wins at 40 cm", and any conclusion about writing output directly at the target size. | Open. The benchmark should report both references, on all tiles. |
| A4 | **Our models are tuned; the large competitors are not.** HAT, SwinIR, DAT and the others run with their original weights. "Ours beats HAT" means "a small tuned model beats a large untuned one". | Phase-1 ranking, the Sentinel-2 ranking, and any sentence comparing us with HAT. | Addressed in phase 2: HAT retrained with the same recipe as our IMDN (`hat_p2`) came out softer than it (validation detail lost 30 against 21). |
| A5 | **The "real" inputs of phase 1 are not fully real.** They are the satellite's own colour bands, but (a) their colours were matched per tile to the reference image, which uses the answer key's colour histogram; (b) at ×10 most of the blur comes from our own averaging, not the sensor; (c) the target is Maxar's processed pan-sharpened product, so the task is partly "imitate Maxar's processing". | Phase-1 real-input gains (+0.73 dB at ×4, +0.56 at ×10). Direction unknown for (a); (b) makes ×10 optimistic. | Flagged in the code and reports. The effect of the colour matching was never measured. |
| A6 | **Our real-pair models were trained and tested on inputs built by the same pipeline.** `imdn_real` and `imdn_mix` may have learned quirks of our resampling and colour matching, not only the sensor. | The same gains as A5. They may not carry over to imagery prepared differently, such as another provider's. | Open. Only a differently-built test (another provider, or a client's own sample) can tell. |
| A7 | **The Sentinel-2 ranking favoured our model.** That test shrank a client's Sentinel-2 image with our blur model and asked models to restore it at 40 m and 100 m, far from what SEN2SR and LDSR-S2 were built for (10 m → 2.5 m). | The statement that our IMDN "ranks first on both datasets". | Said as a caveat at the time; the ranking should not be quoted. |
| A8 | **Scores reward blur.** PSNR and SSIM are highest for a slightly soft image. Real-ESRGAN scores below bicubic although many people would call it the best-looking; our ×10 output scores best and looks soft. Neither number says whether shapes are right. | Every ranking so far. | Open. Part 3 adds the human review; step 2 adds sharpness and invented-detail measures. |

### B. Choices made after seeing results

| # | Problem | Status |
|:-:|:---|:---|
| B1 | **The training recipe "mix" was chosen by looking at test-set results.** I compared the "real" and "mix" models on the 44 test tiles and then recommended "mix". The validation set existed for picking checkpoints, but the recipe choice used the test set. | Open. The difference between the two (+0.07 dB) is too small to matter; the lesson is to keep future choices on validation data. E6 shows the test set was used more widely than this. |
| B2 | **The building-detection score was adjusted three times after seeing numbers:** one detector became two, "found" became "outlined", and the alignment search was widened from 3 m to 6 m to 10 m. One threshold (3 m → 4 m) was changed to make a unit test pass. | Flagged here. The definitions are now written in `protocol.BUILDINGS`, but they were not fixed in advance. Read those numbers as indicative. |
| B3 | **The building score measures agreement with a detector, not with the ground.** Each detector is compared with its own output on the real image. The "sharp-image" detector rewards sharp-looking output; the "blur-trained" one was trained on bicubic upscales and leans toward them. The detectors themselves only reach F1 0.48 against noisy outlines. | Flagged in the report. Useful for "invented buildings" counts, weak as a ranking. |

### C. Thin or uneven evidence

| # | Problem | Status |
|:-:|:---|:---|
| C1 | **Small test sets.** Phase 1: 44 tiles, two events, three sensors. Phase 2: 31 tiles from 8 places, one place with a single tile, two over-exposed Antakya tiles. | Open. |
| C2 | **Phase-2 tiles were picked for being busy** (most edges per mosaic), so they over-represent dense urban scenes. | Open. |
| C3 | **Three flawed tiles were in the phase-2 run** (white blank areas at a mosaic edge). They were removed from the scores afterwards and the check was fixed. | Fixed. |
| C4 | **Thirteen downloaded tiles from three more places were deleted** to keep files and scores consistent, and four places are missing from the tile set (Ios, Bozcaada, Göynük, Chibayish). | Open. Re-fetch with `python -m satsr.finedata --places ...`. |
| C5 | **No validation set for phase 2.** There is only a test set. Training will need separate places for picking checkpoints. | Open. |
| C6 | **Speed figures for phase 2 are rough.** They were measured while another job shared the laptop, in full precision, and LIIF has no timing. | Open. |
| C7 | **SEN2SR and LDSR-S2 were judged by eye and by the biased test in A7 only.** | Open. The reviewer confirmed the band order and value range fed to both are right; their quality is still unmeasured. |
| C8 | **The blur model was never calibrated.** It assumes one blur strength for every sensor and no noise. Phase 1 showed it does not match real imagery. Phase 2 reuses it unchanged. | Measured (satsr/calibrate.py, spectral fit). Real WorldView-2 0.5 m imagery is a little blurrier than assumed: sigma 0.65 input px on the Texas validation image, 0.40 to 0.53 on the five Helene test images (protocol 0.39), with noise of 0 to 1.4 DN. A pixel-matching fit was tried first and is wrong for real pairs: leftover misplacement pushed it to the largest blur tried (1.6) on every tile. Training now draws sigma from 0.31 to 0.78 (results/calibration_val.json, widened to keep 0.39 because validation is one image). |

### D. Process

| # | Problem | Status |
|:-:|:---|:---|
| D3 | **Training data licences.** Phase-1 models were trained on Maxar Open Data (CC BY-NC, non-commercial). A model trained on it carries that restriction. Phase-2 training data should be chosen with the intended use in mind (phase 2 uses CC BY 4.0 orthophotos only). | Flagged in `NOTICE.md`. |

### E. Findings from the independent code review

A separate reviewer read the code and results without my conclusions and ran its own small
checks. I re-checked E1 and E2 myself (`scripts/phase2/check_registration.py`); both hold. The
rest are the reviewer's findings, marked as it marked them.

| # | Problem | What it affects | Status |
|:-:|:---|:---|:---|
| E1 | **The phase-1 "real" test inputs are misaligned with their answers.** They sit about 0.6 of a 0.5 m pixel (30 cm) below the reference images, on most tiles; the simulated inputs show zero. My own alignment check measured this in input pixels, where it looked negligible (0.05). The cause is not known; the code is symmetric, so it may come from how Maxar aligns its colour bands with its sharpened product. The same offset is in the training pairs, and training flips turned it into jitter. | Every real-input number in phase 1. Shifting the output back recovers +0.1 to +0.2 dB for bicubic and +0.24 to +0.33 dB for the networks, so sharper models are penalised more. Gaps between models smaller than 0.3 dB cannot be trusted. Part of "simulated training fails on real inputs" is this offset, though not most of it (−1.33 dB is far larger). | **Fixed 12 Dec.** Offsets measured per image at the HR-pixel level (`satsr/align.py`, `satsr/manifests/realpairs_offsets.json`), pairs rebuilt with the footprint moved, residual 0.00 ± 0.03 px (`results/realpairs_offsets_after_fix.json`). Re-scored: HAT and SwinIR now gain +0.56 dB over bicubic on real ×4 (was +0.37), ours +0.73 (unchanged). Training pairs not rebuilt yet. |
| E2 | **Our model's lead over the large models comes from one of two towns.** Against HAT on real ×4 inputs: +0.52 dB on the Morocco tiles, +0.04 dB on the Libya tiles. The report printed the per-town table only for simulated inputs. | "Ours beats HAT/SwinIR on real inputs." It holds in Morocco only. The lead over bicubic holds in both (+0.84 and +0.47 dB). | Re-scored after E1: our lead over HAT is +0.17 dB overall; Libya 24.18 vs HAT 24.21 (tie), Morocco 26.98 vs 26.74. The report now prints the per-town table for real inputs too. |
| E3 | **The test set is 7 satellite images, not 44 independent tiles.** 13 of the 14 Libya tiles come from one image. The ± values treat tiles as independent. Counted per image, the gain over bicubic is +0.54 to +0.96 dB, not +0.73 ± 0.12. Phase 2 has the same weakness: many tiles are neighbours in one mosaic. | Every confidence interval in every report: all too narrow. | Verified by the reviewer. Open. |
| E4 | **`imdn_mix` is also trained on our simulated blur.** Half of its training patches use the same blur family as the simulated tests. So its simulated scores are circular too, not only `imdn_sat`'s: phase-1 simulated results, the Beirut split, all of phase 2, and the Sentinel-2 shrink-and-restore test. Evidence: it beats the real-only model by +1.40 dB on simulated ×4 inputs and by +0.07 dB on real ones. | Widens A1 and A7. Nothing about Lebanon (the Beirut split) was ever measured on real inputs. | Verified by the reviewer. Open. |
| E5 | **The ×10 comparison is unequal by construction.** Every other model runs at ×4 and is then stretched; only ours has a real ×10 output. And the "real" ×10 input is closer to a plain average of the answer than even the simulated input is, built by the same pipeline our models trained on. Our ×10 outputs are also far blurrier than the others' (about half their edge strength). | "Only ours beats bicubic at ×10" is largely an effect of the setup. | Verified by the reviewer. Open. |
| E6 | **The test set was looked at while designing the models,** more than B1 says: the simulated-blur model was scored on the real test pairs first, the real and mix variants were designed in response, and partly-trained versions were scored on the test set twice before the final run. The tile filter was also tuned by eye on test and validation windows. | The test set is not untouched. The numbers moved by at most 0.05 dB between looks, so the bias is small. | Verified from the logs. Lesson for phase 2: a validation set first, test set once. |
| E7 | **Building score, further defects.** (a) On real ×4 inputs ours scores *below* SwinIR and HAT with both detectors (0.53 against 0.58 and 0.56; 0.76 against 0.78). (b) When a model outputs no buildings at all, precision is scored as a perfect 1.0, which is the case for bicubic on every ×10 tile. (c) The least accurate model gets the best score from the sharp-image detector, so that detector rewards sharpness. (d) Outlines are drawn one pixel too large on two sides. (e) In Beirut the detector outlines only 23% of the buildings, so that table covers a minority. | The building tables. They do not support "better for labelling buildings" for any model. | Verified by the reviewer. Open. |
| E8 | **Statements in reports and images that the code does not back.** (a) Comparison images made for a client said "Every column gets the same input"; the Sentinel-2 models got four-band reflectance and the others 8-bit colour, and at ×10 only ours is native. (b) The "consistency" column in the real-input tables is measured against the simulated sensor and has no caveat. (c) The reports are stamped "commit None" and were assembled from results cached across several versions of the code. (d) The protocol says 630 training and 60 test tiles; the real counts are 467 and 44. | Wording and traceability. (a) matters most because that image was already shared. | (b) and a wrong sentence in `NOTICE.md` are fixed. (a), (c), (d) open. |
| E9 | **Phase-2 scenes overlap in kind with phase-1 training.** 12 of the 31 phase-2 tiles are drone images of the 2023 Turkey earthquake, the same event and week as 70 satellite training tiles of our phase-1 models (18–31 km apart, no shared ground). | A mild advantage for our phase-1 models in phase 2. | Verified by the reviewer. Open. |

### F. Second audit, 22 December 2026

A pass over all of the code and the public claims, before the project moved on to change monitoring. Checks are in `tests/test_core.py` and `scripts/audit/`.

| # | Problem | What it affects | Status |
|:-:|:---|:---|:---|
| F1 | **"Real detail lost" measures contrast, not detail.** Bicubic followed by an unsharp mask (no model at all) scores 20.1 lost and 1.5 invented at 20 cm on the real pairs, as good as the best models (`imdn_p2c`: 28.8 and 0.8). | The headline "43% less real detail lost", the README chart, and "training data beats architecture". | **Fixed.** New measure `true_detail` (Fourier ring correlation with the reference), which sharpening cannot raise: the control gains 0.0 [−0.8, +0.8] ×1000. Our models do gain: `imdn_p2c` +13.3 [+7.4, +19.3], pretrained HAT +3.5 [+1.9, +5.2]. HAT retrained here gains most, +24.5 [+15.3, +33.7], so the earlier choice of the small model over it rests on speed and invented detail, not on recovered detail. Two sharpened controls are now part of every run. |
| F2 | **Tiled output had seams.** IMDN's channel attention uses the mean and spread of its whole input, so each window of a large image got its own correction. Against a single pass the output differed by up to 77 grey levels, with steps of 14 to 21 at window borders. The earlier line "tiled inference is exact" was wrong. | Large images and GeoTIFFs from `satsr.enhance`; not the benchmark, whose tiles run whole. | **Fixed.** Attention is measured per window first and applied as a smooth field, so windows meet without a step. |
| F3 | **Intervals were too narrow.** A percentile bootstrap over 5 to 17 images covers the truth 84 to 93% of the time, not 95%. | Every interval in the phase-2 reports. | **Fixed.** Student-t intervals over images; 95% coverage in simulation. |
| F4 | **The tool did not produce what the benchmark scored** at ×1.25, ×1.67 and ×2.5: it resized with a different filter (up to 16 grey levels apart). | `satsr.enhance` at fractional factors. | **Fixed.** Same area weights in both, tested. |
| F5 | **GeoTIFF handling.** No-data pixels were enlarged as black and bled into the image; the first three bands were taken as red, green, blue whatever the file said. | `satsr.enhance` on real scenes. | **Fixed.** Mask kept, bands read from the file or given with `--bands`. |
| F6 | **Benchmark results could outlive the weights that made them.** Resuming matched on the method's name only. | Any re-run after retraining under the same name. | **Fixed.** Results carry a fingerprint of the weights and the version of the measures. |
| F7 | **Training noise was not seeded,** so a training run could not be repeated exactly. | Phase-2 training. | **Fixed** for future runs. |
| F8 | **`--consistency` in `train2` ignores the sensor's blur.** It compares a box-shrunk output with an input that was blurred first, which pushes the model towards soft output. | Probably part of why `imdn_p2c` is softer than `imdn_p2` (sharpness 0.61 against 0.79 at 20 cm). Not tested. | Open. |

**Checked and found correct by the reviewer:** no shared image, place or pixel between
training, validation and test; the stored scores reproduce with the current code; the
resampling steps are aligned to within 0.02 pixel (so E1 is in the data, not the resizing);
colour and band order are right everywhere, including the
Sentinel-2 bands fed to SEN2SR and LDSR-S2; the metric formulas match their definitions.

---

## 2. What is accurate and what is not

**You can rely on these** (the direction is safe; exact values will move once E1 is fixed):

- Training on simulated blur alone does badly on real imagery (−1.33 dB at ×4, −2.91 dB at ×10; a few tenths of that are the misalignment in E1).
- Off-the-shelf models beat a plain resize on real ×4 inputs by about +0.55 dB once the pairs are aligned (IMDN, SwinIR, HAT alike).
- Our real-pair model beats a plain resize on real ×4 inputs in both test towns (+0.81 and +0.48 dB, aligned pairs).
- Generative models (Real-ESRGAN, Real-SR, LDSR-S2) look sharpest and are the least accurate; on real inputs the GAN-style ones invent 5–7 times more buildings.
- ×10 from one image does not recover individual buildings, for any method.
- Training, validation and test images do not overlap, and the resizing code is correctly aligned.
- In phase 2, five general models from 0.7 to 41 million parameters land within 0.4 dB of each other: model size is not what decides the result.
- Industry practice stops at ×2 at this resolution (30 → 15 cm, and 50 → 30 cm).

**Treat these as provisional:**

- The size of our real-pair model's gain: +0.73 dB [+0.56, +0.90] at ×4, by image, on aligned pairs. Still 7 images in 2 towns (E3), and see A4–A6.
- "None of the off-the-shelf models beats a plain resize at ×10." The setup is unequal (E5).
- Phase-2 gains of general models over bicubic (about +2 dB at every size). Simulated inputs.

**Do not quote these:**

- "Ours beats HAT" or "ours beats SwinIR" on real inputs. After alignment the lead is +0.17 dB, a tie in one of two towns (E2), with HAT untuned (A4).
- "Only ours beats bicubic at ×10" (E5).
- Anything from the building-detection tables as a ranking. On them, ours is behind SwinIR and HAT (E7).
- Any ± value in the phase-1 tables. They are too narrow (E3). Phase-2 intervals count images since 22 December (F3).
- "43% less real detail lost", or any ranking by detail lost (F1).
- Any simulated-input score of `imdn_sat` or `imdn_mix`, including the Beirut split (A1, E4).
- The phase-2 lead of the tuned model (A1).
- "LIIF wins at 40 cm" (A3).
- Any ranking of models on the client's Sentinel-2 data (A7).
- Any statement about how results will look on real 50 cm imagery. We have not tested one.

---

## 3. The human visual review

Numbers alone have misled us twice: the highest-scoring ×10 output is soft, and the
best-looking outputs are the least true. From now on, a model is accepted at a pixel size only
if it passes **both** the numbers and a blind visual review.

### What reviewers judge

Each output gets a score from 1 (bad) to 5 (good) on four things:

| Criterion | The question | Typical failure |
|:---|:---|:---|
| **Sharpness** | Are edges and small objects crisp? | Soft, smeared output |
| **Shape fidelity** | Are straight edges straight, corners square, objects the right size and in the right place compared with the input? | Wavy roof lines, merged buildings, bent roads |
| **Naturalness** | Does it look like a photograph taken by a sensor, with no painted texture, halos, ringing or repeated patterns? | "AI look", halos around roofs, checkerboard |
| **Trust** | Would you label or measure from this image? (yes / no) | Looks good but you would not rely on it |

Sharpness is the tie-breaker. Shape fidelity, naturalness and trust are the gates.

### Two rounds

- **Round 1, without the answer.** This is how the tool will really be used: on new
  imagery there is no finer picture to compare with. The reviewer sees the 50 cm input and the
  outputs, and scores the four criteria.
- **Round 2, with the answer** (benchmark scenes only). The finer reference is revealed. The
  reviewer marks, per output: details that were **invented** (in the output, not in reality),
  **lost** (visible in the input, gone in the output) and **distorted** (there, but the wrong shape).

### How to keep it honest

- **Blind and shuffled.** Outputs are labelled A, B, C… in a different random order on every
  screen. No model names.
- **Hidden controls on every screen:** the plain resize (bicubic), the true finer image
  (should score best), and one known inventor (Real-ESRGAN). If reviewers rate the inventor as
  the most faithful, or the true image poorly, the review is not telling us anything and the
  instructions need fixing.
- **Same display for everything:** every panel at its own pixel size with no smoothing by the
  viewer, the same brightness stretch, the same ground area, and a flicker toggle between
  input and output.
- **Chosen scenes, fixed in advance:** 12 scenes covering dense buildings, parked vehicles,
  road markings, vegetation edges, rubble or damage, and coastline. Three pixel sizes each
  (30, 20, 10 cm). About 36 screens, 30–40 minutes.
- **At least three reviewers:** the author and two image analysts. Scores are averaged per model and
  criterion; we also report how much the reviewers agree with each other.

### The acceptance rule

A model is accepted at a pixel size only if all four hold, **on real satellite inputs**:

1. **Accuracy:** it beats the plain resize on the real-pair test (step 3), on most tiles.
2. **Shape fidelity and naturalness:** its average scores are at least as good as the plain resize.
3. **Trust:** most reviewers answer "yes".
4. **Invented detail:** no more than the plain resize, within a small tolerance, both in the
   reviewers' round-2 counts and in the automatic count.

If no model passes at 10 cm, the honest answer is "20 cm is the limit", with 10 cm
offered only as a labelled, display-only layer if they want one.

### What has to be built

A small "review pack" generator: it takes the benchmark outputs, makes the blinded screens,
records the scores to a file, and produces the summary table. It is `satsr/review.py`.
