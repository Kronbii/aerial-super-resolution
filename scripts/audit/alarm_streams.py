"""Readings of quiet land and of destroyed houses under models with different histories, kept for choosing how the
alarm level is set (audit, 23 December 2026). Palisades only: Eaton stays untouched until the choice is made.

    tools/heavy.sh python scripts/audit/alarm_streams.py areas/palisades.json      # data/monitor/<area>/streams.npz
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
warnings.simplefilter("ignore")
from satsr.monitor import correct, detect, signature, truth  # noqa: E402
from satsr.monitor.__main__ import axes  # noqa: E402
from satsr.monitor.area import Area  # noqa: E402
from satsr.monitor.bench import Buildings  # noqa: E402
from satsr.monitor.stack import Stack  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
area = Area.load(sys.argv[1])
s, b = Stack.open(area), Buildings(area)
aligned, ok = correct.align(s)
d, ev, W, H = np.array(s.dates, "datetime64[D]"), np.datetime64(area.event), aligned.shape[3], aligned.shape[0]
change = signature.load(signature.__file__.replace("signature.py", "signatures/destroyed_buildings_palisades.json"))
look = truth.roofed(truth.building_share(area, area.event))
X = detect.cycle(detect.years(s.dates)).to(device)
h, year, after = np.where(d < ev - 365)[0], np.where((d >= ev - 365) & (d < ev))[0], np.where(d > ev)[0]
n = len(h)
models = {"learn first 60%, watch the other 40%": (h[:int(.6 * n)], h[int(.6 * n):]), "learn 3 parts, watch the 1st": (h[n // 4:], h[:n // 4]),
          "learn 3 parts, watch the 4th": (h[:3 * n // 4], h[3 * n // 4:]), "learn all, watch the quiet year": (h, year),
          "learn last 75%, watch the quiet year": (h[n // 4:], year), "learn last 60%, watch the quiet year": (h[-int(.6 * n):], year),
          "learn first 60%, watch the quiet year": (h[:int(.6 * n)], year), "learn all, watch after the fire": (h, after)}
rr, cc = np.round(b.r).astype(int), np.round(b.c).astype(int)
rng, out = np.random.default_rng(0), {}
for name, (learn, use) in models.items():
    normal, sample, got = detect.Normal.learn(aligned, ok, X, learn, device), [], {k: [] for k in ("land", "roof", "roof_sig", "gone_first", "gone_ever")}
    for step in (9, 3):
        for r0, r1, x, c in detect.strips(aligned, ok, device, every=step, edge=1):
            r, usual = detect.departures(x, c, X, learn, normal)
            on = learn if step == 9 else use              # everyday changes are taken from the history: the watched dates may hold the event
            z, near = detect.smooth(torch.einsum("db,tbn->tdn", normal.white, r[on]) / usual.clamp(min=0.3), c[on], W)
            dry = detect.land(detect.middle(x[h], c[h]))
            roofs = dry & torch.from_numpy(look[r0:r1].reshape(-1)).to(device)
            if step == 9:
                at = roofs.nonzero()[:, 0].cpu().numpy()
                if len(at):
                    t, p = rng.integers(0, len(on) - 2, 3000), rng.choice(at, 3000)
                    v = torch.stack([z[t + k, :, p] for k in range(3)]).median(0).values
                    sample.append(v[near[t, p] & near[t + 1, p] & near[t + 2, p]].cpu().numpy())
                continue
            size, sig = (detect.runs(z, near, match=m).nan_to_num(-99) for m in (None, way))
            for key, v, at in (("land", size, dry), ("roof", size, roofs), ("roof_sig", sig, roofs)):
                got[key].append(v.amax(0)[at].cpu().numpy())
            if "after" in name:
                a = r0 + 1 if r0 else 0
                mine = np.where((rr >= a) & (rr < min(a + detect.BLOCK, H)) & b.gone)[0]
                at = torch.as_tensor((rr[mine] - r0) * W + cc[mine], device=device)
                got["gone_first"].append(torch.stack([size[0, at], sig[0, at]], 1).cpu().numpy())
                got["gone_ever"].append(torch.stack([size[:, at].amax(0), sig[:, at].amax(0)], 1).cpu().numpy())
        if step == 9:
            way = axes(signature.matcher(change, normal.white.cpu().numpy(), np.concatenate(sample)), normal, device)["match"]
    span = (d[use][-1] - d[use][0]).astype(int) / 365.25
    out |= {f"{name}|{k}": np.concatenate(v) for k, v in got.items() if v}
    out[f"{name}|years"] = np.array([(d[learn][-1] - d[learn][0]).astype(int) / 365.25, span, len(learn), len(use)])
    q = np.quantile(out[f"{name}|land"], [.1, .5, .9, .95, .99])
    print(f"{name}: learned {out[f'{name}|years'][0]:.2f} y, watched {span:.2f} y; land {q.round(2)}; roof signature {np.quantile(out[f'{name}|roof_sig'], [.1, .5, .9, .95, .99]).round(2)}", flush=True)
np.savez(area.dir / "streams.npz", **out)
