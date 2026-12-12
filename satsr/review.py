"""Blind visual review pack (NEXT_STEPS.md, part 4).

    python -m satsr.review make --data real --methods imdn_mix hat liif --out review/round1
    python -m satsr.review summarise review/round1 scores_*.json

`make` picks scenes, runs every method on them, and writes:
  review/<name>/index.html  one self-contained page (images embedded), opened offline in a browser;
  review/<name>/key.json    which letter is which method on each screen. Do not send it to reviewers.

Each screen shows the 0.5 m input and the outputs for one scene and one target pixel size, all over
the same ground area at the same display size, without smoothing. The outputs are shuffled and
labelled A, B, C... afresh on every screen. Three controls hide among them: the plain resize
(bicubic), the true finer image (the reference) and a method known to invent detail
(Real-ESRGAN). Round 1 scores each output 1-5 for sharpness, shape fidelity and naturalness and
asks "would you label or measure from this?"; round 2 reveals the reference and asks, per output,
how much detail was invented, lost or distorted. Clicking a panel flickers it with the input.
Scores stay in the browser and are saved with the Download button as a JSON file to send back.

`summarise` reads the key and any number of score files and prints, per method and target, the
mean of each criterion, the share of "trust: yes", and how much reviewers agree; and whether the
controls behaved (the reference should beat everything on fidelity, Real-ESRGAN should not).
"""

import argparse
import base64
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from . import protocol
from .finerun import cases, native_for, to_grid
from .methods import ArbSR, NetSR, build

CONTROLS = ["bicubic", "reference", "realesrgan"]
VIEW_M = 40.0          # ground shown in every panel
PANEL_PX = 400         # display size of every panel: 10 cm of ground per screen pixel


def png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode()


def crop_m(img: np.ndarray, tile_m: float, x_m: float, y_m: float, size_m: float) -> np.ndarray:
    px = img.shape[0] / tile_m
    a, b, n = round(y_m * px), round(x_m * px), round(size_m * px)
    return img[a:a + n, b:b + n]


def outputs(method, x: np.ndarray, size: int) -> np.ndarray:
    if isinstance(method, NetSR):
        s = native_for(method, size / x.shape[0])
        return to_grid(method.step(x, s), size)
    if isinstance(method, ArbSR):
        return method.upscale_to(x, size, size)
    return cv2.resize(x, (size, size), interpolation=method.flag)


def pick_scenes(cs: list[dict], n: int, seed: int) -> list[tuple[int, float]]:
    """n (case index, target) pairs, spread over clusters and targets, chosen at random but fixed by seed.
    Chosen before any output exists, so the choice cannot favour a method."""
    rng = random.Random(seed)
    by: dict[str, list[int]] = {}
    for i, c in enumerate(cs):
        by.setdefault(c["cluster"], []).append(i)
    clusters = sorted(by)
    rng.shuffle(clusters)
    targets = sorted({g for c in cs for g in c["refs"]}, reverse=True)
    out = []
    k = 0
    while len(out) < n and k < 10 * n:
        cl = clusters[k % len(clusters)]
        i = rng.choice(by[cl])
        avail = [g for g in targets if g in cs[i]["refs"] and g <= 0.3]
        if avail:
            g = avail[len(out) % len(avail)]
            if (i, g) not in out:
                out.append((i, g))
        k += 1
    return out


def make(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cs = cases(a.split, a.data)
    scenes = pick_scenes(cs, a.scenes, a.seed)
    tile_m = protocol.REAL_FINE["tile_m"] if a.data == "real" else protocol.FINE["tile_m"]
    view = min(VIEW_M, tile_m)
    methods = list(dict.fromkeys(a.methods + [m for m in CONTROLS if m != "reference"]))
    panels: dict[tuple[int, float], dict[str, np.ndarray]] = {s: {} for s in scenes}
    for name in methods:
        m = build(name, a.device)
        for i, g in scenes:
            c = cs[i]
            size = c["refs"][g].shape[0]
            panels[(i, g)][name] = outputs(m, c["lr"], size)
        del m
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
    rng = random.Random(a.seed + 1)
    screens, key = [], {}
    for k, (i, g) in enumerate(scenes):
        c = cs[i]
        size = c["refs"][g].shape[0]
        off = (tile_m - view) / 2
        imgs = dict(panels[(i, g)], reference=c["refs"][g])
        names = list(imgs)
        rng.shuffle(names)
        letters = [chr(65 + j) for j in range(len(names))]
        inp = cv2.resize(crop_m(c["lr"], tile_m, off, off, view), (PANEL_PX, PANEL_PX), interpolation=cv2.INTER_NEAREST)
        sid = f"s{k + 1:02d}"
        key[sid] = {"tile": c["meta"]["file"], "cluster": c["cluster"], "target_gsd_m": g,
                    "letters": dict(zip(letters, names))}
        screens.append({"id": sid, "target_cm": round(g * 100), "input": png_b64(inp),
                        "panels": [{"letter": L, "img": png_b64(cv2.resize(crop_m(imgs[n], tile_m, off, off, view),
                                                                           (PANEL_PX, PANEL_PX),
                                                                           interpolation=cv2.INTER_NEAREST)),
                                    "is_ref": n == "reference"} for L, n in zip(letters, names)]})
    (out / "key.json").write_text(json.dumps({"data": a.data, "split": a.split, "seed": a.seed, "view_m": view,
                                               "screens": key}, indent=1) + "\n")
    (out / "index.html").write_text(page(screens, view))
    print(f"wrote {out / 'index.html'} ({len(screens)} screens) and {out / 'key.json'}")


def page(screens: list[dict], view: float) -> str:
    data = json.dumps([{"id": s["id"], "cm": s["target_cm"], "input": s["input"],
                        "panels": [{"L": p["letter"], "img": p["img"]} for p in s["panels"]],
                        "ref": next(p["letter"] for p in s["panels"] if p["is_ref"])} for s in screens])
    return TEMPLATE.replace("__DATA__", data).replace("__VIEW__", f"{view:g}")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Image review</title>
<style>
:root{--bg:#fff;--fg:#1b1f24;--muted:#5d6670;--line:#d8dde3;--acc:#1f5fbf}
@media (prefers-color-scheme:dark){:root{--bg:#15181c;--fg:#e8eaed;--muted:#9aa3ad;--line:#333a42;--acc:#7aa7ff}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
main{max-width:1400px;margin:0 auto;padding:16px}
h1{font-size:22px;margin:4px 0 8px}p{margin:6px 0;color:var(--muted)}
.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px 0}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);background:transparent;color:var(--fg);border-radius:6px;cursor:pointer}
button.on{border-color:var(--acc);color:var(--acc)}
.grid{display:flex;flex-wrap:wrap;gap:14px}
.card{border:1px solid var(--line);border-radius:8px;padding:8px;width:404px}
.card h3{margin:0 0 6px;font-size:16px}
img{width:400px;height:400px;image-rendering:pixelated;display:block;cursor:pointer}
.q{display:flex;justify-content:space-between;align-items:center;margin:4px 0;font-size:14px}
.q span{color:var(--muted)}.q label{margin-left:6px}
.done{color:var(--acc)}
</style></head><body><main>
<h1>Blind image review</h1>
<p>Each screen shows the same <b>__VIEW__ m × __VIEW__ m</b> of ground: the <b>50 cm input</b>, then several versions
made finer by different methods, in random order. Every image is shown at its own pixel size, without smoothing.
<b>Click any image</b> to flicker it with the input.</p>
<p><b>Round 1:</b> score each version 1 (bad) to 5 (good): <b>sharpness</b> (crisp edges and small objects),
<b>shape</b> (straight edges straight, corners square, objects where the input puts them), <b>natural</b>
(looks like a photograph, no painted texture, halos or repeated patterns), and <b>trust</b> (would you label or
measure from it?). <b>Round 2</b> shows the true finer image: mark how much each version <b>invented</b>, <b>lost</b>
or <b>distorted</b>. Your answers stay in this browser; press <b>Download scores</b> at the end and send the file.</p>
<div class="bar"><label>Your name or initials <input id="who" size="12"></label>
<button id="r1" class="on">Round 1</button><button id="r2">Round 2</button>
<button id="prev">◀ Previous</button><span id="pos"></span><button id="next">Next ▶</button>
<button id="dl">Download scores</button><span id="saved" class="done"></span></div>
<div id="screen"></div>
</main><script>
const S = __DATA__;
let i = 0, round = 1;
const KEY = "review-scores-v1";
let st = {}; try { st = JSON.parse(localStorage.getItem(KEY) || "{}") } catch (e) {}
const who = document.getElementById("who"); who.value = st.who || "";
who.oninput = () => { st.who = who.value; save() };
function save() { try { localStorage.setItem(KEY, JSON.stringify(st)) } catch (e) {} }
function get(s, L, q) { return ((st[s] || {})[L] || {})[q] }
function set(s, L, q, v) { st[s] = st[s] || {}; st[s][L] = st[s][L] || {}; st[s][L][q] = v; save(); draw() }
function scale(s, L, q, label, opts) {
  const v = get(s, L, q);
  return `<div class="q"><span>${label}</span><div>` + opts.map(o =>
    `<label><input type="radio" name="${s}${L}${q}" ${v == o ? "checked" : ""} onchange="set('${s}','${L}','${q}','${o}')">${o}</label>`).join("") + `</div></div>`;
}
function draw() {
  const s = S[i]; document.getElementById("pos").textContent = `Screen ${i + 1} of ${S.length} · target ${s.cm} cm`;
  const inp = "data:image/png;base64," + s.input;
  let h = `<div class="grid"><div class="card"><h3>50 cm input</h3><img src="${inp}" alt="input"></div>`;
  const panels = round == 2 ? s.panels.filter(p => p.L != s.ref) : s.panels;
  if (round == 2) { const r = s.panels.find(p => p.L == s.ref);
    h += `<div class="card"><h3>True finer image</h3><img src="data:image/png;base64,${r.img}" alt="reference"></div>` }
  for (const p of panels) {
    const src = "data:image/png;base64," + p.img;
    h += `<div class="card"><h3>${p.L}</h3><img src="${src}" data-a="${src}" data-b="${inp}" onclick="this.src=this.src==this.dataset.a?this.dataset.b:this.dataset.a" alt="${p.L}">`;
    if (round == 1) h += scale(s.id, p.L, "sharp", "Sharpness", [1,2,3,4,5]) + scale(s.id, p.L, "shape", "Shape", [1,2,3,4,5])
      + scale(s.id, p.L, "natural", "Natural", [1,2,3,4,5]) + scale(s.id, p.L, "trust", "Trust", ["yes","no"]);
    else h += scale(s.id, p.L, "invented", "Invented", ["none","few","many"]) + scale(s.id, p.L, "lost", "Lost", ["none","few","many"])
      + scale(s.id, p.L, "distorted", "Distorted", ["none","few","many"]);
    h += `</div>`;
  }
  document.getElementById("screen").innerHTML = h + `</div>`;
  const n = S.filter(x => x.panels.every(p => p.L == x.ref && round == 2 || get(x.id, p.L, round == 1 ? "trust" : "distorted"))).length;
  document.getElementById("saved").textContent = `${n} of ${S.length} screens complete in round ${round}`;
}
document.getElementById("prev").onclick = () => { i = Math.max(0, i - 1); draw(); scrollTo(0, 0) };
document.getElementById("next").onclick = () => { i = Math.min(S.length - 1, i + 1); draw(); scrollTo(0, 0) };
document.getElementById("r1").onclick = () => { round = 1; r1.className = "on"; r2.className = ""; draw() };
document.getElementById("r2").onclick = () => { round = 2; r2.className = "on"; r1.className = ""; draw() };
document.getElementById("dl").onclick = () => {
  const b = new Blob([JSON.stringify(st, null, 1)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(b);
  a.download = `scores_${(st.who || "anonymous").replace(/\W+/g, "_")}.json`; a.click();
};
draw();
</script></body></html>
"""


def summarise(a) -> None:
    key = json.loads((Path(a.dir) / "key.json").read_text())["screens"]
    num = {"sharp": None, "shape": None, "natural": None}
    rows: dict[tuple[str, float], dict[str, list]] = {}
    per_rev: dict[tuple[str, str], list[float]] = {}
    for f in a.scores:
        sc = json.loads(Path(f).read_text())
        who = sc.get("who") or Path(f).stem
        for sid, letters in sc.items():
            if sid not in key:
                continue
            g = key[sid]["target_gsd_m"]
            for L, ans in letters.items():
                m = key[sid]["letters"][L]
                r = rows.setdefault((m, g), {k: [] for k in ["sharp", "shape", "natural", "trust", "invented", "lost", "distorted"]})
                for q in num:
                    if q in ans:
                        r[q].append(float(ans[q]))
                        per_rev.setdefault((who, q), []).append(float(ans[q]))
                if "trust" in ans:
                    r["trust"].append(ans["trust"] == "yes")
                for q in ("invented", "lost", "distorted"):
                    if q in ans:
                        r[q].append({"none": 0, "few": 1, "many": 2}[ans[q]])
    print("method | target | sharp | shape | natural | trust yes | invented | lost | distorted | answers")
    for (m, g), r in sorted(rows.items(), key=lambda kv: (-kv[0][1], kv[0][0])):
        f = lambda v: f"{np.mean(v):.2f}" if v else "-"
        print(f"{m} | {round(g * 100)} cm | {f(r['sharp'])} | {f(r['shape'])} | {f(r['natural'])} | "
              f"{f(r['trust'])} | {f(r['invented'])} | {f(r['lost'])} | {f(r['distorted'])} | {len(r['shape'])}")
    ctrl = {m: np.mean([np.mean(r["shape"]) for (mm, _), r in rows.items() if mm == m and r["shape"]] or [np.nan])
            for m in CONTROLS}
    print(f"controls, mean shape score: reference {ctrl['reference']:.2f}, bicubic {ctrl['bicubic']:.2f}, "
          f"realesrgan {ctrl['realesrgan']:.2f}. The reference should be highest; if not, the review is not working.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--data", default="real", choices=["sim", "real"])
    m.add_argument("--split", default="test")
    m.add_argument("--methods", nargs="+", default=["imdn_mix", "hat", "liif"])
    m.add_argument("--scenes", type=int, default=12)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", default=str(protocol.REPO_ROOT / "review" / "round1"))
    m.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    s = sub.add_parser("summarise")
    s.add_argument("dir")
    s.add_argument("scores", nargs="+")
    a = ap.parse_args()
    make(a) if a.cmd == "make" else summarise(a)


if __name__ == "__main__":
    main()
