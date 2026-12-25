"""Does super-resolution belong before change detection? The same detector on the same buildings, on 10 m images
and on every image of the series enlarged to 2.5 m first.

    tools/heavy.sh python -m satsr.monitor.srtest areas/palisades.json

Only red, green, blue and near infrared are used (what the enlargement models take). Bicubic enlargement is the
control: it has the finer grid without any added detail, so only a gain over bicubic, plain and sharpened, is a gain
from super-resolution. The ten bands that the pipeline itself uses are read at 10 m for comparison. SEN2SR (Lite, RGBN) was trained for exactly this step, Sentinel-2 from 10 m to 2.5 m.
"""

import argparse
import json
import warnings

import cv2
import numpy as np
import torch

from .. import protocol
from . import correct, detect
from .area import Area
from .bench import Buildings, auc
from .stack import Stack

SIDE, SCALE, CROPS = 128, 4, 5
RGBN = [2, 1, 0, 3]                 # red, green, blue, near infrared in the stack's band order
METHODS = {"bicubic": "Bicubic to 2.5 m, then detect (control)", "bicubic_sharp1": "Bicubic and mild sharpening to 2.5 m, then detect (control)",
           "bicubic_sharp2": "Bicubic and strong sharpening to 2.5 m, then detect (control)", "sen2sr": "SEN2SR to 2.5 m, then detect", "imdn_mix": "Our IMDN to 2.5 m, then detect"}


def enlarger(name: str, device: str):
    """A function from one image (4, H, W) of reflectance (red, green, blue, near infrared) to (4, 4H, 4W)."""
    if name.startswith("bicubic"):
        amount = {"bicubic": 0.0, "bicubic_sharp1": 1.0, "bicubic_sharp2": 2.0}[name]          # the unsharp masks of methods.Interp

        def run(x):
            big = np.stack([cv2.resize(b, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC) for b in x])
            return big + amount * (big - np.stack([cv2.GaussianBlur(b, (0, 0), 0.4 * SCALE) for b in big])) if amount else big
        return run
    if name == "sen2sr":
        import mlstac
        net = mlstac.load(str(protocol.REPO_ROOT / "weights/sen2sr/SEN2SRLite_RGBN")).compiled_model(device=device)

        def run(x):
            with torch.no_grad():
                return net(torch.from_numpy(x).float().to(device)[None])[0].float().cpu().numpy()
        return run
    from ..methods import build
    net = build(name, device)

    def run(x):                      # an 8-bit colour model: colour as usual, near infrared as a grey image
        lo, hi = 0.0, 0.5
        q = np.clip((x - lo) / (hi - lo) * 255, 0, 255).round().astype(np.uint8)
        rgb = net.step(np.ascontiguousarray(q[:3].transpose(1, 2, 0)), SCALE)
        nir = net.step(np.repeat(q[3][..., None], 3, 2), SCALE).mean(2)
        return (np.concatenate([rgb.transpose(2, 0, 1).astype(np.float32), nir[None].astype(np.float32)]) / 255) * (hi - lo) + lo
    return run


def crops(b: Buildings, h: int, w: int) -> list[tuple[int, int]]:
    """The windows with the most destroyed and undamaged buildings side by side."""
    grid = [(r, c) for r in range(8, h - SIDE - 8, SIDE) for c in range(8, w - SIDE - 8, SIDE // 2)]
    inside = lambda r, c: (b.r > r + 3) & (b.r < r + SIDE - 4) & (b.c > c + 3) & (b.c < c + SIDE - 4)
    score = {g: min(b.gone[inside(*g)].sum(), (~b.gone[inside(*g)]).sum()) for g in grid}
    out = []
    for g in sorted(grid, key=lambda g: -score[g]):
        if len(out) < CROPS and all(abs(g[0] - o[0]) >= SIDE or abs(g[1] - o[1]) >= SIDE for o in out):
            out.append(g)
    return out


def detector(x: np.ndarray, ok: np.ndarray, X, before, after, device) -> np.ndarray:
    """Strength map from (row, date, band, column) uint16 and its clear mask."""
    normal = detect.Normal.learn(x, ok, X, before, device)
    out = np.zeros((x.shape[0], x.shape[3]), np.float32)
    for r0, r1, v, c in detect.strips(x, ok, device):
        r, usual = detect.departures(v, c, X, before, normal)
        out[r0:r1] = detect.strength(detect.middle(r[after], c[after]), usual, normal).view(r1 - r0, -1).cpu().numpy()
    return out


def run(area: Area, device: str) -> dict:
    s = Stack.open(area)
    aligned, ok = correct.align(s)
    b = Buildings(area)
    d = np.array(s.dates, "datetime64[D]")
    ev = np.datetime64(area.event)
    before, n_after = np.where(d < ev)[0], 3
    use = np.concatenate([before, np.where(d > ev)[0][:n_after]])
    X, hist, after = detect.cycle(detect.years([s.dates[i] for i in use])).to(device), np.arange(len(before)), np.arange(len(before), len(use))
    places = crops(b, *aligned.shape[::3])
    inside = [(b.r > r + 3) & (b.r < r + SIDE - 4) & (b.c > c + 3) & (b.c < c + SIDE - 4) for r, c in places]
    val: dict[str, np.ndarray] = {}

    def read(img, who, r, c, k, scale):                      # mean over a k x k window centred on each building
        img = cv2.blur(img, (k, k), borderType=cv2.BORDER_REPLICATE)
        at = lambda p, o: np.clip(np.round((p[who] - o + 0.5) * scale - 0.5).astype(int), 0, len(img) - 1)
        return img[at(b.r, r), at(b.c, c)]

    for (r, c), who in zip(places, inside):
        x = np.array(aligned[r:r + SIDE][:, use][:, :, RGBN, c:c + SIDE])
        k = np.array(ok[r:r + SIDE][:, use][:, :, c:c + SIDE])
        native = detector(x, k, X, hist, after, device)
        bands10 = detector(np.array(aligned[r:r + SIDE][:, use][..., c:c + SIDE]), k, X, hist, after, device)
        for name, img in (("native", native), ("native, ten bands", bands10)):
            for n in (1, 3):
                val.setdefault(f"{name}|{n * 10} m", np.full(len(b.r), np.nan))[who] = read(img, who, r, c, n, 1)
        fine_ok = k.repeat(SCALE, 0).repeat(SCALE, 2)
        for name in METHODS:
            net = enlarger(name, device)
            big = np.empty((SIDE * SCALE, len(use), 4, SIDE * SCALE), np.uint16)
            for t in range(len(use)):
                big[:, t] = np.clip(np.rint(net(x[:, t].transpose(1, 0, 2).astype(np.float32) / 1e4) * 1e4), 1, 65535).transpose(1, 0, 2)
            del net
            torch.cuda.empty_cache() if device == "cuda" else None
            img = detector(big, fine_ok, X, hist, after, device)
            for n, m in ((1, "2.5 m"), (5, "12.5 m"), (9, "22.5 m"), (13, "32.5 m")):
                val.setdefault(f"{name}|{m}", np.full(len(b.r), np.nan))[who] = read(img, who, r, c, n, SCALE)
        print(f"crop at {r}, {c}: {b.gone[who].sum()} destroyed, {(~b.gone[who]).sum()} undamaged", flush=True)
    pick = np.any(inside, 0)
    ids = np.unique(b.block[pick])
    rng = np.random.default_rng(0)
    draws = [np.concatenate([np.where(pick & (b.block == i))[0] for i in rng.choice(ids, len(ids))]) for _ in range(300)]
    score = {key: (auc(v[pick], b.gone[pick]), np.array([auc(v[j], b.gone[j]) for j in draws])) for key, v in val.items()}

    def gain(key, than):
        diff = score[key][1] - score[than][1]
        return dict(gain=score[key][0] - score[than][0], low=float(np.percentile(diff, 2.5)), high=float(np.percentile(diff, 97.5)))
    out = []
    for key in val:
        name, window = key.split("|")
        out.append(dict(method=name, read_over=window, auc=score[key][0], **gain(key, "native|30 m")))
        if name in ("sen2sr", "imdn_mix"):
            out[-1]["over_bicubic"] = gain(key, f"bicubic|{window}")
            best = max(("bicubic_sharp1", "bicubic_sharp2"), key=lambda m: score[f"{m}|{window}"][0])
            out[-1]["over_sharpened"] = gain(key, f"{best}|{window}")
    return dict(area=area.name, destroyed=int(b.gone[pick].sum()), undamaged=int((~b.gone[pick]).sum()), images_before=len(before), images_after=n_after, results=out)


def table(res: dict) -> str:
    L = [f"## {res['area']}: {res['destroyed']:,} destroyed and {res['undamaged']:,} undamaged buildings; {res['images_before']} images before, the first {res['images_after']} after; red, green, blue and near infrared", "",
         "| Order | Each building read over | AUC | Against 10 m images, read over 30 m (95% interval) | Against bicubic, read over the same | Against the better sharpened bicubic |", "|:---|---:|---:|---:|---:|---:|"]
    say = lambda g: f"{g['gain']:+.3f} [{g['low']:+.3f}, {g['high']:+.3f}]"
    for r in res["results"]:
        name = METHODS.get(r["method"], "Detect on the 10 m images" + (", all ten bands" if "ten" in r["method"] else ""))
        L.append(f"| {name} | {r['read_over']} | {r['auc']:.3f} | {say(r)} | {say(r['over_bicubic']) if 'over_bicubic' in r else ''} | {say(r['over_sharpened']) if 'over_sharpened' in r else ''} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("area")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    res = run(Area.load(a.area), a.device)
    out = protocol.RESULTS_DIR / f"monitor_sr_{res['area']}.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    out.with_suffix(".md").write_text(table(res))
    print(table(res))
