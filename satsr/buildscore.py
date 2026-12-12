"""Building scores for super-resolved images, as defined in protocol.BUILDINGS.

The detector (satsr/segment.py) runs once on each real 0.5 m tile. Its mask there is the
reference, and the footprints it also sees there are the buildings an output should let
it find. For each output the detector runs again, and three things are counted:
  - how well its mask matches the reference mask (pixel precision, recall, F1);
  - which footprints it still outlines, by size: it must cover the footprint and stay mostly
    off the ground around it, so a blob over a whole block does not count as finding each
    building in it;
  - how many building-sized regions it reports where the real image has none (invented).
The pure functions below take probability maps, so tests can check them without a model.
"""

import cv2
import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

from . import protocol
from .labels import load_labels
from .metrics import border_crop

B = protocol.BUILDINGS
PX_M2 = protocol.HR_GSD_M ** 2
MIN_PX = round(B["size_classes_m2"]["small"][0] / PX_M2)          # 20 m2 = 80 px at 0.5 m
GROW_PX = max(1, round(1.0 / protocol.HR_GSD_M))                  # 1 m
MAX_SHIFT_PX = round(10.0 / protocol.HR_GSD_M)                     # 10 m
WINDOW_PX = round(4.0 / protocol.HR_GSD_M)                         # 4 m around each footprint
OUTLINE_IOU = 0.5
CLASSES = tuple(B["size_classes_m2"])


def shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """a moved by (dy, dx) pixels, zero filled."""
    out = np.zeros_like(a)
    h, w = a.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
    return out


def overlap_by_offset(lab: np.ndarray, p: np.ndarray, max_shift: int = MAX_SHIFT_PX) -> np.ndarray:
    """(2K+1, 2K+1) array: entry [K + dy, K + dx] is the sum of p over the footprints moved by (dy, dx)."""
    f = (lab > 0).astype(np.float64)
    k = max_shift
    if not f.any():
        return np.zeros((2 * k + 1, 2 * k + 1))
    h, w = f.shape
    corr = fftconvolve(p.astype(np.float64), f[::-1, ::-1], mode="full")
    return corr[h - 1 - k:h + k, w - 1 - k:w + k]


def best_offset(overlap: np.ndarray) -> tuple[int, int]:
    k = overlap.shape[0] // 2
    dy, dx = np.unravel_index(int(np.argmax(overlap)), overlap.shape)
    return int(dy) - k, int(dx) - k


def align(lab: np.ndarray, p: np.ndarray, max_shift: int = MAX_SHIFT_PX) -> tuple[np.ndarray, tuple[int, int]]:
    """Footprint instances moved by the whole-pixel offset where they best cover the probability map."""
    arg = best_offset(overlap_by_offset(lab, p, max_shift))
    return shift(lab, *arg), arg


def mean_per_instance(lab: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(pixel count, mean of p) for every instance id 0..max(lab); id 0 is background."""
    n = np.bincount(lab.ravel(), minlength=int(lab.max()) + 1)
    s = np.bincount(lab.ravel(), weights=p.ravel().astype(np.float64), minlength=len(n))
    return n, np.divide(s, n, out=np.zeros_like(s), where=n > 0)


def windows(lab: np.ndarray, reach: int = WINDOW_PX) -> np.ndarray:
    """Every pixel within `reach` of a footprint, labelled with the nearest footprint (0 elsewhere).
    Footprint pixels keep their own id."""
    bg = lab == 0
    if bg.all():
        return np.zeros_like(lab)
    dist, (iy, ix) = ndimage.distance_transform_edt(bg, return_indices=True)
    near = lab[iy, ix]
    near[dist > reach] = 0
    return near


def outline_iou(lab: np.ndarray, win: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Per footprint id: the footprint pixels the mask covers, over the footprint plus the mask's
    pixels in its window that lie in no footprint. A neighbouring building does not count against
    it; the yard, street or field around it does."""
    n = int(lab.max()) + 1
    area = np.bincount(lab.ravel(), minlength=n).astype(np.float64)
    inter = np.bincount(lab[m], minlength=n).astype(np.float64)
    extra = np.bincount(win[m & (lab == 0)], minlength=n).astype(np.float64)
    return np.divide(inter, area + extra, out=np.zeros(n), where=area > 0)


def size_class(area_px: np.ndarray) -> np.ndarray:
    m2 = area_px * PX_M2
    out = np.full(len(m2), "", dtype=object)
    for name, (lo, hi) in B["size_classes_m2"].items():
        out[(m2 >= lo) & ((m2 < hi) if hi else True)] = name
    return out


def mask_scores(m: np.ndarray, ref: np.ndarray) -> dict:
    tp = int((m & ref).sum())
    fp = int((m & ~ref).sum())
    fn = int((~m & ref).sum())
    # Precision is undefined for an empty mask (an output in which nothing looks like a building);
    # it used to be scored 1.0, which made empty outputs look precise (NEXT_STEPS.md, E7).
    return {"b_precision": tp / (tp + fp) if tp + fp else float("nan"),
            "b_recall": tp / (tp + fn) if tp + fn else 1.0,
            "b_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0}


def invented(m: np.ndarray, ref_grown: np.ndarray) -> int:
    """Connected regions of m of at least MIN_PX with under 10% of their area in ref_grown."""
    n, comp, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return 0
    inside = np.bincount(comp.ravel(), weights=ref_grown.ravel().astype(np.float64), minlength=n)
    area = stats[:, cv2.CC_STAT_AREA]
    keep = (np.arange(n) > 0) & (area >= MIN_PX)
    return int(np.sum(keep & (inside < 0.1 * area)))


class Reference:
    """What the detector sees on one real 0.5 m tile."""

    def __init__(self, p_hr: np.ndarray, lab: np.ndarray, offset: tuple[int, int] | None = None):
        t = B["threshold"]
        if offset is None:
            self.lab, self.shift = align(lab, p_hr)
        else:
            self.lab, self.shift = shift(lab, *offset), tuple(offset)
        self.mask = p_hr >= t
        k = np.ones((2 * GROW_PX + 1, 2 * GROW_PX + 1), np.uint8)
        self.grown = cv2.dilate(self.mask.astype(np.uint8), k) > 0
        self.win = windows(self.lab)
        area = np.bincount(self.lab.ravel(), minlength=int(self.lab.max()) + 1)
        ids = np.arange(len(area))
        cls = size_class(area)
        ok = outline_iou(self.lab, self.win, self.mask) >= OUTLINE_IOU
        self.ids = {c: ids[(ids > 0) & (cls == c) & ok] for c in CLASSES}   # outlined on the real image
        self.all = {c: int(np.sum((ids > 0) & (cls == c))) for c in CLASSES}
        self.footprint_f1 = mask_scores(self.mask, self.lab > 0)["b_f1"]

    def summary(self) -> dict:
        return {"shift_px": list(self.shift), "detector_f1_vs_footprints": self.footprint_f1,
                **{f"footprints_{c}": self.all[c] for c in CLASSES},
                **{f"visible_{c}": int(len(self.ids[c])) for c in CLASSES}}


def score(ref: Reference, p_out: np.ndarray, crop: int) -> dict:
    """Building scores of one output (its detector probability map) against the reference."""
    m = p_out >= B["threshold"]
    out = mask_scores(border_crop(m, crop), border_crop(ref.mask, crop))
    iou = outline_iou(ref.lab, ref.win, m)
    for c in CLASSES:
        out[f"visible_{c}"] = int(len(ref.ids[c]))
        out[f"found_{c}"] = int(np.sum(iou[ref.ids[c]] >= OUTLINE_IOU))
    mc = border_crop(m, crop)
    out["invented"] = invented(mc, border_crop(ref.grown, crop))
    out["area_km2"] = mc.size * PX_M2 / 1e6
    return out


def summarise(per_tile: list[dict]) -> dict:
    out = {}
    for k in ("b_precision", "b_recall", "b_f1"):
        v = np.array([t[k] for t in per_tile], float)
        ok = v[~np.isnan(v)]
        out[k], out[k + "_std"] = (float(ok.mean()), float(ok.std())) if len(ok) else (float("nan"), float("nan"))
    out["empty_tiles"] = int(sum(np.isnan(t["b_precision"]) for t in per_tile))
    for c in CLASSES:
        vis = sum(t[f"visible_{c}"] for t in per_tile)
        out[f"recall_{c}"] = sum(t[f"found_{c}"] for t in per_tile) / vis if vis else float("nan")
        out[f"visible_{c}"] = vis
    out["invented_per_km2"] = sum(t["invented"] for t in per_tile) / sum(t["area_km2"] for t in per_tile)
    return out


def record_kind(detector: str) -> str:
    """The benchmark record kind for one detector's scores ("buildings", "buildings_robust", ...)."""
    return "buildings" if detector == "hr" else f"buildings_{detector}"


class Scorer:
    """Holds the detectors and every tile's reference, per detector, for one split."""

    def __init__(self, detectors: dict, split: str, tiles: list[tuple[dict, np.ndarray]]):
        self.dets = detectors
        labels = [load_labels(split, meta) for meta, _ in tiles]
        # The footprints' offset against the imagery is a property of each image (acquisition),
        # so it is found once per image, from all its tiles together, with the first detector.
        first = next(iter(detectors.values()))
        sums: dict[str, np.ndarray] = {}
        for (meta, hr), lab in zip(tiles, labels):
            o = overlap_by_offset(lab, first.prob(hr))
            sums[meta["catalog_id"]] = sums.get(meta["catalog_id"], 0) + o
        offsets = {cid: best_offset(o) for cid, o in sums.items()}
        self.refs = {k: [Reference(d.prob(hr), lab, offsets[meta["catalog_id"]])
                         for (meta, hr), lab in zip(tiles, labels)] for k, d in detectors.items()}

    def __call__(self, kind: str, i: int, sr: np.ndarray, scale: int) -> tuple[dict, np.ndarray]:
        p = self.dets[kind].prob(sr)
        return score(self.refs[kind][i], p, scale), p >= B["threshold"]

    def reference_record(self, kind: str, tiles) -> dict:
        per_tile = [{"file": meta["file"], "event": meta["event"], **r.summary()} for (meta, _), r in zip(tiles, self.refs[kind])]
        mean = {"detector_f1_vs_footprints": float(np.mean([t["detector_f1_vs_footprints"] for t in per_tile])),
                "median_shift_m": float(np.median([np.hypot(*t["shift_px"]) for t in per_tile]) * protocol.HR_GSD_M)}
        for c in CLASSES:
            mean[f"footprints_{c}"] = sum(t[f"footprints_{c}"] for t in per_tile)
            mean[f"visible_{c}"] = sum(t[f"visible_{c}"] for t in per_tile)
        return {"kind": record_kind(kind) + "_ref", "method": "reference", "scale": 0, "detector": kind,
                "n": len(per_tile), "mean": mean, "per_tile": per_tile}
