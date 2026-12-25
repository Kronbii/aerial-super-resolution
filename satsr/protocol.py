"""The evaluation protocol, defined in one place.

Every number the benchmark reports is produced under the settings below. Change
them here and bump PROTOCOL_VERSION, or not at all: the rest of the package only
reads these values.
"""

from pathlib import Path

PROTOCOL_VERSION = "0.1"
SEED = 0

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
WEIGHTS_DIR = REPO_ROOT / "weights"
RESULTS_DIR = REPO_ROOT / "results"
MANIFEST_DIR = REPO_ROOT / "satsr" / "manifests"

# x10 is the largest factor asked for; x2 and x4 are where published SR models
# are trained and where the physics leaves the most information to recover.
SCALES = (2, 4, 10)

# --------------------------------------------------------------------------
# Imagery
# --------------------------------------------------------------------------
SOURCE = {
    "name": "Maxar Open Data Program",
    "catalog": "https://maxar-opendata.s3.amazonaws.com/events/catalog.json",
    "asset": "visual (pan-sharpened RGB, 8-bit, cloud-optimised GeoTIFF)",
    "licence": "CC BY-NC 4.0",
}

# Splits are by event, so no test tile shares a city, an acquisition or a
# neighbouring tile with any training tile. The test events are the
# Mediterranean and North African cities closest in look to Lebanon; the
# "beirut" split (BEIRUT below) is a separate test on Lebanon itself.
SPLITS = {
    "test": ["Libya-Floods-Sept-2023", "Morocco-Earthquake-Sept-2023"],
    # Valencia (Floods-Spain-Oct24) was tried first: its images that meet
    # max_gsd_nominal_m have their buildings only in no-data areas.
    "val": ["Emilia-Romagna-Italy-flooding-may23"],
    "train": [
        "Kahramanmaras-turkey-earthquake-23",
        "Japan-Earthquake-Jan-2024",
        "WildFires-LosAngeles-Jan-2025",
        "Maui-Hawaii-fires-Aug-23",
        "Brazil-Flooding-May24",
        "afghanistan-earthquake22",
        "Earthquake-Myanmar-March-2025",
        "Kenya-Flooding-May24",
        "southafrica-flooding22",
    ],
    "beirut": [],
}

# Beirut, from OpenAerialMap: a Maxar image of 2020-06-09 (0.42 m, CC BY-NC 4.0),
# found with https://api.openaerialmap.org/meta?bbox=35.1,33.05,36.65,34.7
BEIRUT = {
    "name": "OpenAerialMap, Maxar 2020-06-09, Beirut",
    "url": "https://oin-hotosm-temp.s3.amazonaws.com/5f3350077ef1c4000631d8cd/0/5f3350077ef1c4000631d8ce.tif",
    "licence": "CC BY-NC 4.0",
}

# Every HR tile is resampled (area average) to one ground sample distance.
# The visual product sits on a 0.305 m grid whatever the satellite, but
# WorldView-2 and GeoEye-1 see 0.42-0.5 m natively, so at 0.305 m their 'HR'
# would hold detail that was never measured. At 0.5 m every sensor used here
# (native GSD <= 0.5 m) is genuinely sampled. Then x2, x4 and x10 mean
# 1 m, 2 m and 5 m inputs.
HR_GSD_M = 0.5

# HR tiles are TILE x TILE pixels: divisible by every scale, so each LR tile
# has an integer size (500, 250, 100).
TILE = 1000
# Quota per event = TILES_PER_SPLIT / number of events. An event with fewer
# qualifying tiles contributes what it has (Libya: 14 of 30).
TILES_PER_SPLIT = {"test": 60, "val": 20, "train": 630, "beirut": 30}
MAX_TILES_PER_ITEM = {"test": 3, "val": 3, "train": 10, "beirut": 30}
# The use case is labelling buildings and small objects, so every test and val
# tile must contain at least this many building footprints (Microsoft Global ML
# Building Footprints, centroid inside the tile). Training tiles are not
# required to contain buildings.
MIN_BUILDINGS = {"test": 20, "val": 20, "train": 0, "beirut": 20}

# A window is kept only if it is fully inside the image footprint and looks
# like land with structure (buildings, roads, field edges, trees), not sea,
# cloud or empty desert. Thresholds were set by eye on 104 windows from the
# test and val events (satsr/data.py, tile_stats). They are computed on the
# resampled HR tile, on the 8-bit grey image (ITU-R BT.601 luma) unless noted.
TILE_FILTER = {
    "nodata": "no pixel equal to (0, 0, 0)",
    # Pixels that are bright (luma > 140), unsaturated (HSV S < 45) and smooth
    # (gradient < 6 after a sigma-3 blur): cloud and haze. White roofs reach ~0.06.
    "max_cloud_fraction": 0.08,
    # Std of the image after downscaling to 125 px and a sigma-4 blur. Open
    # water, even with wave texture, stays at or below ~4; land is above 8.
    "min_low_freq_std": 8.0,
    # Straight segments (Canny 100/200, probabilistic Hough) at least 7.5 m long:
    # buildings, roads and field boundaries produce them, clouds, water and bare
    # desert do not.
    "min_line_segments": 60,
    "min_segment_length_m": 7.5,
    "max_gsd_nominal_m": HR_GSD_M,
    "max_item_clouds_percent": 10,
    "platforms_excluded": ["WV01"],  # panchromatic only
}

# --------------------------------------------------------------------------
# Degradation: how an LR image is made from an HR tile
# --------------------------------------------------------------------------
# Satellites do not see a bicubic downscale. The primary operator models the
# sensor: a Gaussian optical PSF followed by the detector integrating over
# each LR pixel (a box average). Sigma is chosen so the total MTF at the LR
# Nyquist frequency is 0.30, a typical value for Earth-observation sensors:
#   MTF_box(f_N) = sinc(1/2) = 0.637, so the Gaussian supplies 0.30 / 0.637,
#   exp(-2 pi^2 sigma^2 f_N^2) = 0.471 with f_N = 1 / (2 s)  =>  sigma = 0.3905 s.
MTF_AT_NYQUIST = 0.30
DEGRADATIONS = {
    "sensor": {
        "description": "Gaussian PSF (sigma = 0.39 x scale HR px, total MTF 0.30 at LR Nyquist) "
        "then box average over each s x s block (cv2.INTER_AREA), uint8",
        "primary": True,
    },
    "bicubic": {
        "description": "PIL bicubic with antialiasing (MATLAB imresize-like), uint8: the DIV2K "
        "degradation that upstream IMDN and most SR checkpoints were trained on",
        "primary": False,
    },
    "real_ms": {
        "description": "not simulated: the satellite's own multispectral R, G, B bands (GeoEye-1, "
        "WorldView-3/4, native 1.3-1.7 m) area-resampled onto the tile's footprint at 2 m (x4) or "
        "5 m (x10), colours histogram-matched per band to the reference (satsr/realpairs.py)",
        "primary": False,
        "real": True,
        "scales": [4, 10],
        "splits": ["test"],
        # LR-consistency needs a forward model; for real inputs it is measured against the
        # simulated sensor, so it says how well the output fits that model, not the real sensor.
        "consistency_model": "sensor",
    },
}
PRIMARY_DEGRADATION = "sensor"

# --------------------------------------------------------------------------
# Methods and I/O
# --------------------------------------------------------------------------
IO = {
    "input": "uint8 RGB (H, W, 3); networks get float32 tensor = uint8 / 255 in [0, 1]",
    "output": "clamp to [0, 1], x255, round half to even, uint8 (sH, sW, 3)",
    "non_integer_steps": "when a method's native scale does not divide the target, the remaining "
    "factor is OpenCV bicubic (e.g. IMDN x4 then bicubic x2.5 for x10)",
}

# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
METRICS = {
    "border_crop": "scale pixels on each side of the SR and HR images",
    "psnr": "10 log10(255^2 / MSE), MSE over all three bands of the cropped image, float64",
    "ssim": "skimage structural_similarity, Gaussian window sigma 1.5, population covariance, "
    "data_range 255, mean over the three bands",
    "lpips": "LPIPS v0.1 with AlexNet features (Zhang et al. 2018), inputs in [-1, 1]; lower is better",
    "ergas": "100 / s x sqrt(mean over bands of (RMSE_b / mean_b)^2) (Wald 2000); lower is better",
    "sam": "mean spectral angle between SR and HR pixel vectors, degrees; lower is better",
    "lr_psnr": "PSNR between the LR input and the SR output degraded again by the same operator: "
    "how consistent the SR output is with what the sensor actually saw",
    "aggregation": "mean over tiles of per-tile values",
}

# --------------------------------------------------------------------------
# Building detection on the outputs
# --------------------------------------------------------------------------
# One use is labelling buildings, and PSNR or LPIPS do not say whether an output helps
# with that: sharper is not the same as more correct (Sen4x, arXiv 2505.24799; the
# invented-building counts in arXiv 2311.18082). So every output also goes through two
# frozen building detectors (satsr/segment.py), and what each finds there is compared with
# what the same detector finds on the real 0.5 m image of the same place.
BUILDINGS = {
    "labels": "Microsoft Global ML Building Footprints (CDLA-Permissive-2.0), rasterised onto each tile "
    "(satsr/labels.py); footprints over 20,000 m2 or with solidity under 0.4 are dropped as not buildings",
    "detectors": {
        "hr": "U-Net, ResNet-34 encoder (torchvision ImageNet weights), trained only on real 0.5 m train "
        "tiles against the footprints, then frozen: does the output look enough like a real 0.5 m image "
        "for a detector built for such images?",
        "robust": "the same network trained on the same tiles and, 60% of the time, on their simulated-sensor "
        "(x2, x4, x10) or real multispectral (x4, x10) inputs bicubic-upscaled to 0.5 m, against the same "
        "0.5 m footprints: how much building information does the output carry? On the bicubic output this "
        "is the detect-directly-from-low-resolution baseline; having trained on bicubic upscales, it slightly "
        "favours them over sharper outputs",
    },
    # Burned houses keep their footprints, so these events would teach that ash is a building.
    "detector_excluded_events": ["WildFires-LosAngeles-Jan-2025", "Maui-Hawaii-fires-Aug-23"],
    "threshold": 0.5,
    "reference": "the same detector's mask on the real 0.5 m image of the same tile",
    "mask_scores": "pixel precision, recall and F1 of the output's building mask against the reference "
    "mask, after the same border crop as the image metrics",
    # A footprint is "outlined" by a mask when its outline IoU is at least 0.5: the footprint
    # pixels the mask covers, over the footprint plus the mask's pixels within 4 m of it that
    # lie in no footprint. A blob over a whole block covers each building but also the streets
    # and yards around it, so it does not outline them; a neighbouring building does not count
    # against it. Only footprints the detector outlines on the real image are asked for, so
    # footprints of buildings that are gone, hidden or mislabelled are left out.
    "visible_if": "outlined by the detector's mask on the real 0.5 m image (outline IoU >= 0.5)",
    "found_if": "outlined by the detector's mask on the output (outline IoU >= 0.5)",
    "size_classes_m2": {"small": [20, 100], "medium": [100, 400], "large": [400, None]},
    "alignment": "the footprints of each image (all its tiles together) are shifted by the whole-pixel "
    "offset, up to 10 m, that best matches the first detector's map on the real image: Microsoft's footprints "
    "and a given Maxar image can be misregistered by several metres, the same across that image",
    "invented_if": "a connected region of the output's mask of at least 20 m2 with under 10% of its "
    "area inside the reference mask grown by 1 m",
    "aggregation": "recall pooled over all footprints of a class in the split; invented regions per km2 "
    "pooled over the split; mask scores averaged over tiles",
}

# --------------------------------------------------------------------------
# Speed
# --------------------------------------------------------------------------
SPEED = {
    "batch": 1,
    "warmup_iters": 5,
    "timed_iters": 30,
    "time_budget_s": 20,  # stop early once this much time is spent, if at least min_iters ran
    "min_iters": 5,
    "lr_size": "TILE / scale square (the LR size of one benchmark tile)",
    "sync": "torch.cuda.synchronize() before and after each timed forward; time.perf_counter",
    "precisions": ["fp32", "fp16"],
    "fp32": "float32, TF32 disabled",
    "fp16": "torch.autocast(float16) with float32 weights",
    "fps": "1000 / median latency (ms)",
}

# --------------------------------------------------------------------------
# Phase 2: from 0.5 m down to 0.4, 0.3, 0.2 and 0.1 m
# --------------------------------------------------------------------------
# The input is what a 0.5 m satellite delivers; the question is how far below 0.5 m an
# image can be taken and still be right. Ground truth has to be much finer than any target,
# so it comes from drone and aerial mosaics (2-5 cm) rather than from satellites.
FINE = {
    "input_gsd_m": 0.5,
    "targets_gsd_m": [0.4, 0.3, 0.2, 0.1],     # zoom factors x1.25, x1.67, x2.5, x5
    "truth_gsd_m": 0.05,
    "tile_m": 120,                              # truth 2400 px; input 240 px; targets 300, 400, 600, 1200 px
    "source": {
        "name": "OpenAerialMap drone and aerial mosaics",
        "api": "https://api.openaerialmap.org/meta",
        "licence": "CC BY 4.0 (each item's own licence is recorded in the manifest)",
    },
    "max_source_gsd_m": 0.0505,
    "truth": "the mosaic's full-resolution pixels area-averaged onto a 0.05 m UTM grid",
    # Every level is the same truth through the same sensor model (DEGRADATIONS['sensor']) at an
    # integer factor: 0.5 m x10, 0.4 m x8, 0.3 m x6, 0.2 m x4, 0.1 m x2. So the reference at each
    # target is what that sensor would deliver at that pixel size, and the task at every level is
    # the same one: turn the 0.5 m image into the image a finer satellite would have taken.
    "levels": "sensor model on the truth at factor gsd / 0.05",
    "resampling": "a method runs at its native x2 or x4, whichever is the smallest that reaches the target, "
    "and its output is resampled to the target grid: area average when shrinking, bicubic when enlarging",
    "border_crop": "4 input pixels' worth (2 m) on each side of the output and the reference",
    "metrics": ["psnr", "ssim", "lpips"],
    "simulated": "the 0.5 m inputs are simulated from drone imagery, not taken by a satellite; phase 1 "
    "showed that gains on simulated inputs can vanish on real ones, so these results rank methods "
    "and bound what is possible, and do not predict results on real 0.5 m imagery",
    # Test places: Eastern Mediterranean and nearby, by OpenAerialMap item id. Tiles from one
    # place never appear in training.
    "places": {
        "nahariya": ["5ad28fff91b5310010e0d509", "5aecb2d217721d00111b72a6"],
        "antakya": ["63eb78a0ca43600005f4d920", "63eb87afca43600005f4d931", "63eb829fca43600005f4d927"],
        "kahramanmaras": ["63eb7f38ca43600005f4d924"],
        "douma": ["695780da7a6cf4cc4f7e0e13"],
        "rehovot": ["5a9f91865a9ef7cb5da8122e", "5a852cc95a9ef7cb5d61cd55", "5a831c2d5a9ef7cb5d5c3fb2"],
        "kanot": ["5b5d6c3bfb9b12de9d9dac90"],
        "ios": ["66e58749cd0baa0001b62167", "671228b0cc9fff0001b4b583"],
        "bozcaada": ["613b6cee18b2fb000574fb62", "613b769b18b2fb000574fb6b", "613b7a6018b2fb000574fb71"],
        "kotor": ["694117844675445a7743f48c"],
        "goynuk": ["5f9669838ff39200079920d0"],
        "karakutuk": ["5c2b850056c6c70005867c59"],
        "chibayish": ["60c44a21338cc80005cfdd0b", "60c05ff4ace22e0007396bbd"],
        "los_bates": ["6807bd47cd738b2388b0ff9f", "6830cbf643c4d68ed0d01bca"],
    },
    # Places used only for choices (checkpoints, recipes, thresholds). The test places are looked
    # at once, at the end (AUDIT.md, E6). Validation is Mediterranean too, but away from Lebanon.
    "val_places": ["ios", "bozcaada", "kotor", "chibayish", "los_bates"],
    "tiles_per_place": 6,
    # Tiles of one place are kept at least one tile apart, so neighbours do not count twice (E3).
    "min_spacing_tiles": 2,
}

# --------------------------------------------------------------------------
# Phase 2, real pairs: a ~0.5 m satellite image against a finer aerial image of the same ground
# --------------------------------------------------------------------------
# The phase-2 benchmark above simulates its inputs. This is the exam: the
# input is what a 0.5 m class satellite delivered, the reference is an aerial camera days later.
REAL_FINE = {
    "input_gsd_m": 0.5,
    "satellite": "Maxar Open Data Program, 'visual' product (pan-sharpened RGB, 8-bit); only WorldView-2 and "
    "GeoEye-1, whose native resolution is 0.4-0.55 m, so the input is close to a true 0.5 m image",
    "platforms": ["WV02", "GE01"],
    "max_off_nadir_deg": 30,
    "max_clouds_percent": 10,
    "aerial": "NOAA Emergency Response Imagery (public domain), 15 cm or 7.5 cm, 8-bit RGB",
    "tile_m": 60,                     # input 120 px; 0.4 m 150, 0.3 m 200, 0.2 m 300, 0.1 m 600 px
    "targets_gsd_m": [0.4, 0.3, 0.2, 0.1],
    "min_ratio": 1.3,                 # a target needs aerial pixels at least 1.3x finer: 15 cm -> 0.4, 0.3, 0.2 m
    "registration": "the input is located in the aerial image (shrunk to 0.5 m) by normalised cross-correlation "
    "over +-25 m, refined to sub-pixel at 0.25 m; tiles whose correlation peak is under min_ncc are dropped. "
    "This depends only on the input and the aerial image, never on any method's output",
    "min_ncc": 0.6,
    "colour": "each band of the reference is mapped onto the input's colours (quantile matching on the reference "
    "shrunk to 0.5 m, then the same mapping applied at every target), so methods are judged on detail, "
    "not on the two cameras' colour processing",
    "caveats": "days to weeks between the two images (debris, cars, vegetation, shadows from a different sun "
    "position); different viewing angles (tall objects lean differently). Both affect every method alike, so "
    "they lower absolute scores and widen intervals but do not favour a method",
    "events": {
        "helene": {"maxar": "HurricaneHelene-Oct24", "noaa": "2024_Hurricane_Helene",
                   "dates": ["2024-09-27", "2024-10-12"], "split": "test"},
        "milton": {"maxar": "HurricaneMilton-Oct24", "noaa": "2024_Hurricane_Milton",
                   "dates": ["2024-10-09", "2024-10-16"], "split": "test"},
        "la_fires": {"maxar": "WildFires-LosAngeles-Jan-2025", "noaa": "2025_California_Fires",
                     "dates": ["2025-01-07", "2025-02-05"], "split": "test"},
        "texas_flood": {"maxar": "Texas-Flooding-July-2025", "noaa": "2025_Texas_Flood",
                        "dates": ["2025-07-05", "2025-07-25"], "split": "val"},
        # Training pairs (real-pair fine-tuning): events that share no place or date with test or val.
        "ian": {"maxar": "Hurricane-Ian-9-26-2022", "noaa": "2022_Hurricane_Ian",
                "dates": ["2022-09-28", "2022-10-20"], "split": "train"},
        "idalia": {"maxar": "Hurricane-Idalia-Florida-Aug23", "noaa": "2023_Hurricane_Idalia",
                   "dates": ["2023-08-30", "2023-09-20"], "split": "train"},
        "maria": {"maxar": "Hurricane-Maria-PuertoRico-Oct-2017", "noaa": "2017_Hurricane_Maria",
                  "dates": ["2017-09-20", "2017-11-15"], "split": "train"},
        "melissa": {"maxar": "Hurricane-Melissa-Oct-2025", "noaa": "2025_Hurricane_Melissa",
                    "dates": ["2025-10-28", "2025-11-30"], "split": "train"},
    },
    "tiles_per_image": 6,
    "max_noaa_gap_days": 21,
}
