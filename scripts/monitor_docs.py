"""Write MONITORING.md: docs/monitoring.template.md with its tables filled from the result files, so that no number is
typed by hand.

    python scripts/monitor_docs.py
"""
import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = lambda n: json.loads((ROOT / "results" / f"{n}.json").read_text())
ci = lambda v: f"{v['auc']:.3f} [{v['low']:.3f}, {v['high']:.3f}]"
p, e = R("monitor_palisades"), R("monitor_eaton")


def detectors():
    from sys import path
    path.insert(0, str(ROOT))
    from satsr.monitor.bench import NAMES
    L = [f"| AUC on Eaton: {e['destroyed']:,} destroyed, {e['undamaged']:,} undamaged | First image after | All {e['images_after']} images after | First image, only undamaged houses within 40 m of a destroyed one | Same on Palisades |", "|:---|---:|---:|---:|---:|"]
    for k, v in e["detectors"].items():
        L.append(f"| {NAMES[k]} | {ci(v['1'])} | {ci(v['all']) if 'all' in v else '-'} | {v['1']['beside']:.3f} [{v['1']['beside_ci'][0]:.3f}, {v['1']['beside_ci'][1]:.3f}] | {p['detectors'][k]['1']['beside']:.3f} |")
    return "\n".join(L)


def labels():
    w = lambda k: e["unknown_date"][k]["at"]["0.01"]
    t, n = w("signature from destroyed buildings palisades"), w("signature from 10 labelled buildings here")
    return (f"At the same false-alarm rate on Eaton, a signature from ten labelled houses there finds {n['found_first']:.0%} of the destroyed ones in the first image, "
            f"and the signature learned on the other fire finds {t['found_first']:.0%} without any local label.")


def limits():
    L = ["Changes of known size were added to the real series of places where nothing happened. With 1% of quiet places alarmed per year:", "",
         "| Change | Looked for by | Half are seen from (Palisades / Eaton) | 9 in 10 are seen from |", "|:---|:---|---:|---:|"]
    f = lambda v: f"{v:.0f} m" if v else "over 30 m"
    a, b = R("monitor_limits")
    for r, q in zip(a["rows"], b["rows"]):
        if r["alarms"] == 0.01:
            L.append(f"| {r['change'][0].upper() + r['change'][1:]} | {r['how']} | {f(r['half'])} / {f(q['half'])} | {f(r['most'])} / {f(q['most'])} |")
    return "\n".join(L + ["", "Sizes are the side of a square."])


def sr_row(area, method):
    return next(r for r in R(f"monitor_sr_{area}")["results"] if r["method"] == method and r["read_over"] in ("30 m", "32.5 m"))


def say(g):
    return f"{g['gain']:+.3f} [{g['low']:+.3f}, {g['high']:+.3f}]"


def sr():
    from sys import path
    path.insert(0, str(ROOT))
    from satsr.monitor.srtest import METHODS
    two = ("palisades", "eaton")
    L = ["| Order, each building read over about 30 m | Palisades: gain in AUC | Eaton: gain in AUC |", "|:---|---:|---:|",
         "| Detect on the 10 m images, four bands | " + " | ".join(f"AUC {sr_row(a, 'native')['auc']:.3f}" for a in two) + " |",
         "| Detect on the 10 m images, all ten bands (the pipeline) | " + " | ".join(say(sr_row(a, "native, ten bands")) for a in two) + " |"]
    return "\n".join(L + [f"| {n} | " + " | ".join(say(sr_row(a, m)) for a in two) + " |" for m, n in METHODS.items()])


def srgain():
    p, e = (sr_row(a, "imdn_mix")["over_sharpened"] for a in ("palisades", "eaton"))
    q, f = (sr_row(a, "sen2sr")["over_sharpened"] for a in ("palisades", "eaton"))
    verdict = lambda g: "a real gain" if g["low"] > 0 else "a real loss" if g["high"] < 0 else "within the noise"
    return (f"Against the better sharpened control, our IMDN scores {say(p)} on Palisades ({verdict(p)}) and {say(e)} on Eaton ({verdict(e)}). "
            f"SEN2SR, which was trained for exactly this step, scores {say(q)} and {say(f)}.")


def shift():
    a = R("monitor_shift_palisades")
    L = ["| Palisades, AUC | Own history, first image | Last image before against first image after |", "|:---|---:|---:|"]
    return "\n".join(L + [f"| Shifts {k} | {v['history, 1']['auc']:.3f} | {v['last pair, 1']['auc']:.3f} |" for k, v in a.items()])


def alarms():
    a, b = R("monitor_alarms_palisades"), R("monitor_alarms_eaton")
    L = [f"| Palisades / Eaton ({a['destroyed']:,} / {b['destroyed']:,} destroyed houses) | Months of history | Quiet ground alarmed in a year | Destroyed: found in the first image | Found by the end | Undamaged, over 40 m away: alarmed after the fire |", "|:---|---:|---:|---:|---:|---:|"]
    for r, q in sorted(zip(a["rows"], b["rows"]), key=lambda v: (v[0]["looking_for"], -v[0]["history_months"])):
        two = lambda k, n=0: f"{r[k]:.{n}%} / {q[k]:.{n}%}"
        what = "Any strong change, all land" if r["looking_for"].startswith("any") else "Like a destroyed house, on mapped roofs"
        L.append(f"| {what} | {r['history_months']} | {two('quiet_year', 1)} | {two('found_first')} | {two('found_ever')} | {two('undamaged_after')} |")
    return "\n".join(L)


def lasting():
    get = lambda area, n="_again": {(r["window"], r["who"]): r for r in R(f"monitor_lasting_{area}{n}")["rows"]}
    two = lambda f, n="_again": " | ".join(f(get(a, n)) for a in ("palisades", "eaton"))
    q, d, u = ("quiet year", "land"), ("after the fire", "destroyed"), ("after the fire", "undamaged, away")
    L = ["| | Palisades (rule chosen here) | Eaton (test) |", "|:---|---:|---:|",
         "| Quiet land that raises an alarm in a year | " + two(lambda g: f"{g[q]['alarmed']:.1%}") + " |",
         "| ... and still shows the change at the end of that year | " + two(lambda g: f"{g[q]['half of it left']:.1%}") + " |",
         "| Destroyed houses that raise an alarm after the fire | " + two(lambda g: f"{g[d]['alarmed']:.1%}") + " |",
         "| ... and still show the change six months later | " + two(lambda g: f"{g[d]['half of it left']:.1%}, and {g[d]['too_early_to_say']:.1%} too recent to say") + " |",
         "| Undamaged houses, over 40 m away, that raise an alarm after the fire / still show it | " + two(lambda g: f"{g[u]['alarmed']:.1%} / {g[u]['half of it left']:.1%}") + " |",
         "| With only two images a month: quiet land that alarms / destroyed houses that do | " + two(lambda g: f"{g[q]['alarmed']:.1%} / {g[d]['alarmed']:.1%}", "_2") + " |"]
    return "\n".join(L)


def state():
    from sys import path
    path.insert(0, str(ROOT))
    from satsr.monitor.detect import STATE
    get = lambda area: {(r["window"], r["who"]): r for r in R(f"monitor_lasting_{area}_again")["rows"]}
    two = lambda f: " | ".join(f(get(a)) for a in ("palisades", "eaton"))
    over = lambda g, k, level: f"{g[k]['end state over'][f'{level:.1f}']:.1%}"
    L = ["| In a changed state | Palisades (levels chosen here) | Eaton (test) |", "|:---|---:|---:|",
         "| Untouched roofs, at the end of the quiet year | " + two(lambda g: over(g, ("quiet year", "roofs"), STATE["roofs"])) + " |",
         "| Untouched land of any kind, at the end of the quiet year | " + two(lambda g: over(g, ("quiet year", "land"), STATE["land"])) + " |",
         "| Destroyed houses, six months after the fire | " + two(lambda g: over(g, ("after the fire", "destroyed"), STATE["roofs"])) + " |",
         "| Undamaged houses over 40 m away, six months after the fire | " + two(lambda g: over(g, ("after the fire", "undamaged, away"), STATE["roofs"])) + " |"]
    return "\n".join(L)


def war():
    c, t = R("monitor_conflict_khan_younis"), R("monitor_conflict_timing_khan_younis")
    d, days = c["classes"]["Destroyed"], t["dates"]
    L = [f"| Buildings the UN first saw destroyed | How many | In a changed state just before that period | Two months after it | At the end ({days[-3][:7]}) |", "|:---|---:|---:|---:|---:|"]
    at = lambda v, when, back=False: next((x for q, x in (zip(reversed(days), reversed(v)) if back else zip(days, v)) if x is not None and (q < when if back else q >= when)), None)
    pct = lambda x: "-" if x is None else f"{x:.0%}"
    for k, g in t["groups"].items():
        if g["between"] and g["buildings"] >= 600 and g["between"][0] > "2023-10-07":
            a, b = g["between"]
            later = str(dt.date.fromisoformat(b) + dt.timedelta(days=60))
            L.append(f"| between {a} and {b} | {g['buildings']:,} | {pct(at(g['state'], a, True))} | {pct(at(g['state'], later))} | {pct(at(g['state'], days[-3]))} |")
    rest = t["groups"]["damaged, never seen destroyed"]
    L.append(f"| damaged, never seen destroyed | {rest['buildings']:,} | | | {pct(at(rest['state'], days[-3]))} |")
    return ("\n".join(L) + f"\n\nThe strong, dated alarm fires at {d['found']:.0%} of the {d['points']:,} buildings listed as destroyed. Where it fires, its dates meet the analysts' "
            f"{c['dates']['agree']:.0%} of the time, against {c['dates']['agree_by_chance']:.0%} for dates dealt out at random.")


def delay():
    d = [dt.date.fromisoformat(q["date"]) for q in json.loads((ROOT / "data/monitor/eaton/dates.json").read_text())]
    after = [x for x in d if x > dt.date.fromisoformat(e["event"])][:3]
    return f"{(after[-1] - dt.date.fromisoformat(e['event'])).days} days"


text = (ROOT / "docs/monitoring.template.md").read_text()
for k, f in dict(DETECTORS=detectors, LABELS=labels, ALARMS=alarms, LIMITS=limits, SR=sr, SRGAIN=srgain, SHIFT=shift, LASTING=lasting, STATE=state, WAR=war, DELAY=delay).items():
    try:
        text = text.replace(f"@@{k}@@", f())
    except FileNotFoundError as x:
        print(f"{k}: no {Path(x.filename).name} yet")
(ROOT / "MONITORING.md").write_text(text)
