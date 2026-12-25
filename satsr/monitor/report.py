"""report.html: the area before and now with the changes on top, the largest changes, and a time line per point.

The two large pictures are medians of the last clear images before the checking period and of the latest ones. Each
change has its own pair: the last clear images before it and the first ones that show it, because a change that has
passed is not in the latest picture any more. All are enlarged four times by this repo's model. They are for looking;
every number comes from the 10 m images.
"""

import base64
import html
import json

import cv2
import numpy as np
import rasterio

COLOURS = {"vegetation lost": "#e8a13a", "vegetation gained": "#58b368", "burned": "#e4572e", "surface brighter": "#4aa3ff", "surface darker": "#a879e0", "other change": "#b9b9b9"}
RADAR = "#ff7ac6"
WIDTH, THUMB = 4, 24        # enlargement; half-width of a card's crop in 10 m pixels


def picture(aligned, ok, use) -> np.ndarray:
    """Median colour image of the chosen dates, 8 bit."""
    H, W = aligned.shape[0], aligned.shape[3]
    out = np.zeros((H, W, 3), np.float32)
    for r0 in range(0, H, 64):
        v = np.array(aligned[r0:r0 + 64][:, use][:, :, :3]).astype(np.float32)
        v[~np.array(ok[r0:r0 + 64][:, use])[:, :, None].repeat(3, 2)] = np.nan
        with np.errstate(all="ignore"):
            out[r0:r0 + 64] = np.nanmedian(v, 1).transpose(0, 2, 1)[..., ::-1]
    return (np.clip(np.nan_to_num(out) / 1e4 / 0.26, 0, 1) ** (1 / 1.5) * 255).round().astype(np.uint8)


def around(aligned, ok, at: int, rows: slice, cols: slice, n: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """A patch just before and just after its change: medians of the last n mostly clear images before date index
    `at` and of the first n from it on."""
    seen = np.array(ok[rows, :, cols]).mean((0, 2)) > 0.7
    before, after = np.where(seen[:at])[0][-n:], at + np.where(seen[at:])[0][:n]
    part = lambda use: picture(aligned[rows, :, :, cols], ok[rows, :, cols], use if len(use) else [at])
    return part(before), part(after)


def jpg(img: np.ndarray, q: int = 86) -> bytes:
    return cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def write(area, s, aligned, ok, m, found, check, history, lines, alarm, summary, device):
    from ..enhance import Enhancer
    out = area.dir / "out"
    was, now = picture(aligned, ok, history[-8:]), picture(aligned, ok, check[-8:])
    enh = Enhancer("imdn_mix", WIDTH, device, half=device == "cuda")
    was, now = enh(was), enh(now)
    (out / "before.jpg").write_bytes(jpg(was))
    (out / "now.jpg").write_bytes(jpg(now))
    H, W = m["kind"].shape
    layers = {}
    for k, (name, col) in enumerate(COLOURS.items(), 1):
        for key, which in ((name, m["state"] != 2), (name + "|passed", m["state"] == 2)):          # what has passed is drawn apart
            a = cv2.resize(((m["kind"] == k) & which).astype(np.uint8) * 255, (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)
            rgba = np.dstack([np.full_like(a, int(col[i:i + 2], 16)) for i in (5, 3, 1)] + [a])
            layers[key] = "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", rgba)[1]).decode()
    if summary["signature"]:
        a = cv2.resize((m["match"] > 0).astype(np.uint8) * 255, (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)
        edge = cv2.morphologyEx(a, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        layers["match"] = "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", np.dstack([np.full_like(a, 255)] * 3 + [edge]))[1]).decode()
    cards = []
    for n, p in enumerate(found[:60]):
        x, y, w, h = p["box"]
        cx, cy, half = x + w / 2, y + h / 2, max(THUMB, max(w, h) // 2 + 6)
        half = min(half, 80)
        a, b = int(np.clip(cy - half, 0, max(H - 2 * half, 0))), int(np.clip(cx - half, 0, max(W - 2 * half, 0)))
        pic = lambda im: "data:image/jpeg;base64," + base64.b64encode(jpg(cv2.resize(enh(im), (260, 260), interpolation=cv2.INTER_AREA), 80)).decode()
        before, after = around(aligned, ok, p["at"], slice(a, a + 2 * half), slice(b, b + 2 * half))
        cards.append(dict(p, n=n + 1, before=pic(before), after=pic(after)))
    layers |= radar_layer(area)
    data = dict(radar=radar(area), extra=extra(area), summary=summary, colours=COLOURS, layers=layers, cards=cards, lines=lines, alarm=alarm, start=str(area.check_from(s.dates)), w=W, h=H)
    page(area, data)


def page(area, data: dict) -> None:
    text = PAGE.replace("__TITLE__", html.escape(area.name.replace("_", " "))).replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    (area.dir / "out" / "report.html").write_text(text)


def radar(area) -> dict | None:
    """What radar.compare found, if it has been run."""
    path = area.dir / "out" / "radar.json"
    return json.loads(path.read_text()) if path.exists() else None


def extra(area) -> list[dict]:
    """Further columns for the table of places, from any other source: out/extra.json, a list of
    {"title": "...", "note": "...", "places": {"name of the place": share}}."""
    path = area.dir / "out" / "extra.json"
    return json.loads(path.read_text()) if path.exists() else []


def radar_layer(area) -> dict:
    path = area.dir / "out" / "radar.tif"
    if not path.exists():
        return {}
    with rasterio.open(path) as src:
        a = cv2.resize((src.read(3) > 0).astype(np.uint8) * 255, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    rgba = np.dstack([np.full_like(a, int(RADAR[i:i + 2], 16)) for i in (5, 3, 1)] + [a])
    return {"radar": "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", rgba)[1]).decode()}


def refresh(area) -> None:
    """Put the latest radar result and extra columns into a report that is already there, without going through the images again."""
    path = area.dir / "out" / "report.html"
    if not path.exists():
        return print("no report yet: the next run of python -m satsr.monitor will show the radar result")
    text = path.read_text()
    data = json.JSONDecoder().raw_decode(text, text.index("const D=") + len("const D="))[0]
    data["radar"], data["extra"], data["layers"] = radar(area), extra(area), {k: v for k, v in data["layers"].items() if k != "radar"} | radar_layer(area)
    page(area, data)
    print(f"brought up to date: {path}")


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__: what changed</title>
<style>
:root{--bg:#141517;--panel:#1c1e21;--line:#2d3035;--ink:#eceded;--mute:#9aa0a6;--acc:#4aa3ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "IBM Plex Sans",system-ui,sans-serif}
header,main{max-width:1240px;margin:0 auto;padding:0 20px}header{padding-top:28px}h1{font-size:26px;font-weight:600;margin:0 0 4px;text-transform:capitalize}h2{font-size:17px;font-weight:600;margin:34px 0 10px}
.mute{color:var(--mute)}.map{position:relative;border:1px solid var(--line);border-radius:6px;overflow:hidden;background:#000;touch-action:none;cursor:ew-resize;user-select:none}
.map img{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.map .lay{image-rendering:pixelated;opacity:.62}.cut{position:absolute;top:0;bottom:0;width:2px;background:#fff;pointer-events:none}
.tag{position:absolute;top:10px;padding:2px 9px;border-radius:4px;background:#000a;font-size:13px;pointer-events:none}.ring{position:absolute;border:2px solid #fff;border-radius:50%;pointer-events:none;transform:translate(-50%,-50%)}
.keys{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}.keys button{display:flex;align-items:center;gap:8px;background:var(--panel);color:var(--ink);border:1px solid var(--line);border-radius:5px;padding:6px 11px;font:inherit;font-size:14px;cursor:pointer}
.keys button[aria-pressed=false]{opacity:.45}.keys i{width:11px;height:11px;border-radius:2px}button:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:14px}.card{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:10px;text-align:left;color:inherit;font:inherit;cursor:pointer;display:flex;flex-direction:column;justify-content:flex-start}
.card .two{display:grid;grid-template-columns:1fr 1fr;gap:6px}.card img{width:100%;display:block;border-radius:3px}.card b{font-weight:600}.card p{margin:8px 0 0;font-size:14px}.poi{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:10px 14px;margin-bottom:10px}
table{border-collapse:collapse;margin:4px 0 16px;font-variant-numeric:tabular-nums}th,td{padding:6px 18px 6px 0;text-align:right;border-bottom:1px solid var(--line);font-weight:400}th{color:var(--mute);font-size:14px;vertical-align:bottom;max-width:150px}th:first-child,td:first-child{text-align:left}.wide{overflow-x:auto}
.line{overflow-x:auto;margin-top:4px}svg{display:block;width:100%;min-width:760px;height:auto}</style>
<header><h1>__TITLE__</h1><div class="mute" id="sub"></div></header><main>
<h2>Before and now</h2><p class="mute" style="margin:-4px 0 10px">Drag across the picture. Colours mark what changed and is still changed.</p><div class="map" id="map"></div><div class="keys" id="keys"></div>
<section id="pois"></section><h2>Largest changes</h2><p class="mute" style="margin:-4px 0 10px">Each pair shows the place just before and just after its change. What is still changed comes first.</p><div class="cards" id="cards"></div>
<p class="mute" style="margin:26px 0 50px">Contains modified Copernicus Sentinel data. Pictures are enlarged four times by a model for viewing; dates, sizes and strengths come from the 10 m images. The kind of change follows from simple colour rules and is a hint, not a finding.</p></main>
<script>const D=__DATA__,$=(q)=>document.querySelector(q),S=D.summary;
const pct=v=>(v*100).toFixed(1)+'%';
$('#sub').textContent=`${S.images} Sentinel-2 images, ${S.first} to ${S.last}. Since ${S.checked_from}, ${pct(S.still_changed_share+S.too_recent_to_say_share)} of the area changed and is still changed; ${pct(S.has_passed_share)} changed and is back to normal.`;
const R=D.radar;if(R)$('#sub').append(` Radar compares ${R.before[2]} Sentinel-1 passes from ${R.before[0]} to ${R.before[1]} with ${R.after[2]} from ${R.after[0]} to ${R.after[1]}.`);
const map=$('#map');map.style.aspectRatio=D.w+'/'+D.h;
const im=(src,c)=>{const i=new Image();i.src=src;i.className=c||'';i.alt='';map.append(i);return i};
im('before.jpg').alt='Before';const now=im('now.jpg');now.alt='Now';const lay={};for(const k in D.layers)lay[k]=im(D.layers[k],'lay');
const M=S.signature?(S.signature_label||S.signature.replace(/_/g,' ')):'';const cut=document.createElement('div');cut.className='cut';map.append(cut);map.insertAdjacentHTML('beforeend','<span class="tag" style="left:10px">Before</span><span class="tag" style="right:10px">Now</span>');
const set=x=>{const c=`inset(0 0 0 ${x*100}%)`;now.style.clipPath=c;for(const k in lay)lay[k].style.clipPath=c;cut.style.left=x*100+'%'};set(.5);
const mv=e=>{const r=map.getBoundingClientRect();set(Math.min(1,Math.max(0,(e.clientX-r.left)/r.width)))};map.onpointerdown=e=>{map.setPointerCapture(e.pointerId);mv(e)};map.onpointermove=e=>{if(e.buttons)mv(e)};
const ha=v=>(v/1e4).toLocaleString(undefined,{maximumFractionDigits:1})+' ha',shown={},show=()=>{for(const k in D.colours){lay[k].style.display=shown[k]?'':'none';const p=lay[k+'|passed'];p.style.display=shown[k]&&shown.passed?'':'none';p.style.opacity=.34}};
const key=(id,on,label)=>{const b=document.createElement('button');shown[id]=on;b.setAttribute('aria-pressed',on);b.innerHTML=label;b.onclick=()=>{shown[id]=!shown[id];b.setAttribute('aria-pressed',shown[id]);show()};$('#keys').append(b)};
for(const k in D.colours)key(k,true,`<i style="background:${D.colours[k]}"></i>${k[0].toUpperCase()+k.slice(1)} <span class="mute">${ha(S.by_kind[k])}</span>`);
key('passed',false,`<i style="background:#fff5;border:1px dashed #fff"></i>Also show what has passed <span class="mute">${ha(S.passed_m2)}</span>`);show();
if(M){const b=document.createElement('button');b.setAttribute('aria-pressed','true');b.innerHTML=`<i style="border:2px solid #fff"></i>Looks like: ${M}${S.signature_on=='all land'?'':', only on mapped buildings'} <span class="mute">${(S.matching_m2/1e4).toLocaleString(undefined,{maximumFractionDigits:1})} ha</span>`;b.onclick=()=>{const on=b.getAttribute('aria-pressed')!=='true';b.setAttribute('aria-pressed',on);lay.match.style.display=on?'':'none'};$('#keys').append(b)}
if(R){lay.radar.style.display='none';lay.radar.style.opacity=.9;const b=document.createElement('button');b.setAttribute('aria-pressed','false');b.innerHTML=`<i style="background:__RADAR__"></i>Radar: roofs that changed <span class="mute">${ha(R.changed_m2)}</span>`;b.onclick=()=>{const on=b.getAttribute('aria-pressed')!=='true';b.setAttribute('aria-pressed',on);lay.radar.style.display=on?'':'none'};$('#keys').append(b)}
let ring;for(const c of D.cards){const b=document.createElement('button');b.className='card';b.innerHTML=`<div class="two"><img alt="Just before the change" src="${c.before}"><img alt="Just after the change" src="${c.after}"></div><p><b style="color:${D.colours[c.kind]}">${c.kind[0].toUpperCase()+c.kind.slice(1)}</b>, ${(c.area_m2).toLocaleString()} m²${c.built_share>.05?', '+Math.round(c.built_share*100)+'% roofed before':''}${M&&c.matches>.05&&(S.signature_on=='all land'||c.built_share>.05)?`, ${Math.round(c.matches*100)}%${S.signature_on=='all land'?'':' of its buildings'} like “${M}”`:''}<br><span class="mute">Between ${c.last_before||'?'} and ${c.first_seen}. ${c.state=='has passed'?'Back to normal in the latest images':c.state=='too recent to say'?'Too recent to say whether it lasts':c.still+c.recent>.9?'Still changed':'Still changed on '+Math.round((c.still+c.recent)*100)+'% of it'}. ${c.lat.toFixed(5)}, ${c.lon.toFixed(5)}</span></p>`;
b.onclick=()=>{ring?.remove();ring=document.createElement('div');ring.className='ring';const [x,y,w,h]=c.box;ring.style.left=(x+w/2)/D.w*100+'%';ring.style.top=(y+h/2)/D.h*100+'%';ring.style.width=Math.max(26,Math.max(w,h)/D.w*map.clientWidth*1.3)+'px';ring.style.aspectRatio='1';map.append(ring);set(0);map.scrollIntoView({behavior:'smooth',block:'center'})};$('#cards').append(b)}
if(D.lines.length){$('#pois').innerHTML='<h2>Points of interest</h2><p class="mute">A point shows its distance from its own normal year, one dot per clear image, with the alarm level as a dashed line. A place shows, date by date, how much of its ground is in a changed state: further from its normal year than untouched ground gets. About 5% is usual (the faint line). The dashed line counts only strong changes that have a date and are still there.</p>';
const E=D.extra||[],RP=R?R.places:{},both=D.lines.filter(l=>l.what!=='point'&&(RP[l.name]||E.some(e=>l.name in e.places))),esc=t=>String(t).replace(/</g,'&lt;');
if(both.length){const cols=[['Colour: ground in a changed state',l=>l.value]];if(R)cols.push(['Radar: roofs that changed',l=>RP[l.name]?.changed],['Radar, inside the quiet period',l=>RP[l.name]?.quiet]);for(const e of E)cols.push([e.title,l=>e.places[l.name]]);
$('#pois').insertAdjacentHTML('beforeend',`<div class="wide"><table><tr><th>Place</th>${cols.map(c=>`<th>${esc(c[0])}</th>`).join('')}</tr>${both.map(l=>`<tr><td>${esc(l.name)}${RP[l.name]?.intact?' <span class="mute">(taken as intact)</span>':''}</td>${cols.map(c=>`<td>${c[1](l)==null?'':pct(c[1](l))}</td>`).join('')}</tr>`).join('')}</table></div>`);
if(R)$('#pois').insertAdjacentHTML('beforeend',`<p class="mute">Radar sees shape and roughness, not colour, so the two are independent. It says how much of a place changed, not which building: it sees about 20 m at a time. ${R.level_from=='the quiet period'?'No place here is marked as intact, so a roof counts as changed when it differs more than 95% of all roofs did inside the quiet period. That is far too generous: the years going by alone lifted undamaged villages elsewhere to 28 to 53%. Use this column only to compare places with each other.':'A roof counts as changed when it differs more than 95% of those in the places taken as intact.'}</p>`);
for(const e of E)if(e.note)$('#pois').insertAdjacentHTML('beforeend',`<p class="mute">${esc(e.note)}</p>`)}
for(const l of D.lines){const place=l.what!=='point',T=l.t.map(d=>+new Date(d)),a=T[0],z=T[T.length-1],W=1100,H=120,X=t=>48+(t-a)/(z-a)*(W-58),mx=place?Math.max(.2,...l.v.filter(v=>v!=null),...l.dated)*1.1:Math.max(D.alarm*1.6,...l.v.filter(v=>v!=null)),Y=v=>H-20-v/mx*(H-32);let g='';
for(let y=new Date(l.t[0]).getFullYear()+1;+new Date(y+'-01-01')<z;y++){const x=X(+new Date(y+'-01-01'));g+=`<line x1="${x}" x2="${x}" y1="8" y2="${H-20}" stroke="#2d3035"/><text x="${x+4}" y="${H-5}" fill="#9aa0a6" font-size="12">${y}</text>`}
if(place){const s=[.05,.1,.25,.5].find(q=>mx/q<4.5);for(let q=s;q<=mx;q+=s)g+=`<line x1="48" x2="${W-10}" y1="${Y(q)}" y2="${Y(q)}" stroke="#2d3035"/><text x="42" y="${Y(q)+4}" fill="#9aa0a6" font-size="12" text-anchor="end">${Math.round(q*100)}%</text>`;
const P=l.v.map((v,i)=>[T[i],v]).filter(q=>q[1]!=null);g+=`<line x1="48" x2="${W-10}" y1="${Y(l.usual)}" y2="${Y(l.usual)}" stroke="#9aa0a6" stroke-opacity=".45"/>`;
if(P.length)g+=`<path d="M${X(P[0][0])} ${Y(0)}${P.map(q=>`L${X(q[0])} ${Y(q[1])}`).join('')}L${X(P[P.length-1][0])} ${Y(0)}Z" fill="#e4572e55" stroke="#e4572e" stroke-width="1.5"/>`;
g+=`<path d="M${l.dated.map((v,i)=>`${X(T[i])} ${Y(v)}`).join('L')}" fill="none" stroke="#eceded" stroke-width="1" stroke-dasharray="3 3"/>`;P.forEach(q=>g+=`<rect x="${X(q[0])-3}" y="8" width="6" height="${H-28}" fill="transparent"><title>${new Date(q[0]).toISOString().slice(0,10)}: ${pct(q[1])} in a changed state</title></rect>`)}
else{g+=`<rect x="${X(+new Date(D.start))}" y="8" width="${X(z)-X(+new Date(D.start))}" height="${H-28}" fill="#4aa3ff14"/><line x1="48" x2="${W-10}" y1="${Y(D.alarm)}" y2="${Y(D.alarm)}" stroke="#e4572e" stroke-dasharray="5 4"/>`;l.v.forEach((v,i)=>{if(v!=null)g+=`<circle cx="${X(T[i])}" cy="${Y(v)}" r="3" fill="${v>D.alarm?'#e4572e':'#9aa0a6'}"><title>${l.t[i]}: ${v}</title></circle>`})}
const say=place?`${pct(l.value)} of its ${l.ground} is in a changed state${l.rose_from?', most of the rise between '+l.rose_from+' and '+l.rose_to:''}. Strong, dated changes still there: ${pct(l.strong)}`:l.first_seen?'changed, first seen '+l.first_seen:'no lasting change';
$('#pois').insertAdjacentHTML('beforeend',`<div class="poi"><b>${l.name.replace(/</g,'&lt;')}</b> <span class="mute">${say}</span><div class="line" tabindex="0"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Time line of ${l.name.replace(/[<"]/g,'')}">${g}</svg></div></div>`);const box=$('#pois').lastElementChild.lastElementChild;box.scrollLeft=box.scrollWidth}}   // newest first on a phone
</script></html>""".replace("__RADAR__", RADAR)
