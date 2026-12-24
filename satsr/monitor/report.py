"""report.html: the area before and now with the changes on top, the largest changes, and a time line per point.

The two pictures are medians of the last clear images before the checking period and of the latest ones, enlarged
four times by this repo's model. They are for looking; every number comes from the 10 m images.
"""

import base64
import html
import json

import cv2
import numpy as np

COLOURS = {"vegetation lost": "#e8a13a", "vegetation gained": "#58b368", "burned": "#e4572e", "surface brighter": "#4aa3ff", "surface darker": "#a879e0", "other change": "#b9b9b9"}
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
        a = cv2.resize((m["kind"] == k).astype(np.uint8) * 255, (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)
        rgba = np.dstack([np.full_like(a, int(col[i:i + 2], 16)) for i in (5, 3, 1)] + [a])
        layers[name] = "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", rgba)[1]).decode()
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
        crop = lambda im: cv2.resize(im[a * WIDTH:(a + 2 * half) * WIDTH, b * WIDTH:(b + 2 * half) * WIDTH], (260, 260), interpolation=cv2.INTER_AREA)
        pic = lambda im: "data:image/jpeg;base64," + base64.b64encode(jpg(crop(im), 80)).decode()
        cards.append(dict(p, n=n + 1, before=pic(was), after=pic(now)))
    data = dict(summary=summary, colours=COLOURS, layers=layers, cards=cards, lines=lines, alarm=alarm, start=str(area.check_from(s.dates)), w=W, h=H)
    page = PAGE.replace("__TITLE__", html.escape(area.name)).replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    (out / "report.html").write_text(page)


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
.line{overflow-x:auto;margin-top:4px}svg{display:block;width:100%;min-width:760px;height:auto}</style>
<header><h1>__TITLE__</h1><div class="mute" id="sub"></div></header><main>
<h2>Before and now</h2><div class="map" id="map"></div><div class="keys" id="keys"></div>
<section id="pois"></section><h2>Largest changes</h2><div class="cards" id="cards"></div>
<p class="mute" style="margin:26px 0 50px">Contains modified Copernicus Sentinel-2 data. Pictures are enlarged four times by a model for viewing; dates, sizes and strengths come from the 10 m images. The kind of change follows from simple colour rules and is a hint, not a finding.</p></main>
<script>const D=__DATA__,$=(q)=>document.querySelector(q),S=D.summary;
$('#sub').textContent=`${S.images} Sentinel-2 images, ${S.first} to ${S.last}. Changes since ${S.checked_from}: ${S.patches.toLocaleString()} patches.`;
const map=$('#map');map.style.aspectRatio=D.w+'/'+D.h;
const im=(src,c)=>{const i=new Image();i.src=src;i.className=c||'';i.alt='';map.append(i);return i};
im('before.jpg').alt='Before';const now=im('now.jpg');now.alt='Now';const lay={};for(const k in D.layers)lay[k]=im(D.layers[k],'lay');
const M=S.signature?(S.signature_label||S.signature.replace(/_/g,' ')):'';const cut=document.createElement('div');cut.className='cut';map.append(cut);map.insertAdjacentHTML('beforeend','<span class="tag" style="left:10px">Before</span><span class="tag" style="right:10px">Now</span>');
const set=x=>{const c=`inset(0 0 0 ${x*100}%)`;now.style.clipPath=c;for(const k in lay)lay[k].style.clipPath=c;cut.style.left=x*100+'%'};set(.5);
const mv=e=>{const r=map.getBoundingClientRect();set(Math.min(1,Math.max(0,(e.clientX-r.left)/r.width)))};map.onpointerdown=e=>{map.setPointerCapture(e.pointerId);mv(e)};map.onpointermove=e=>{if(e.buttons)mv(e)};
for(const k in D.colours){const b=document.createElement('button');b.setAttribute('aria-pressed','true');b.innerHTML=`<i style="background:${D.colours[k]}"></i>${k[0].toUpperCase()+k.slice(1)} <span class="mute">${(S.by_kind[k]/1e4).toLocaleString(undefined,{maximumFractionDigits:1})} ha</span>`;b.onclick=()=>{const on=b.getAttribute('aria-pressed')!=='true';b.setAttribute('aria-pressed',on);lay[k].style.display=on?'':'none'};$('#keys').append(b)}
if(M){const b=document.createElement('button');b.setAttribute('aria-pressed','true');b.innerHTML=`<i style="border:2px solid #fff"></i>Looks like: ${M}${S.signature_on=='all land'?'':', only on mapped buildings'} <span class="mute">${(S.matching_m2/1e4).toLocaleString(undefined,{maximumFractionDigits:1})} ha</span>`;b.onclick=()=>{const on=b.getAttribute('aria-pressed')!=='true';b.setAttribute('aria-pressed',on);lay.match.style.display=on?'':'none'};$('#keys').append(b)}
let ring;for(const c of D.cards){const b=document.createElement('button');b.className='card';b.innerHTML=`<div class="two"><img alt="Before" src="${c.before}"><img alt="Now" src="${c.after}"></div><p><b style="color:${D.colours[c.kind]}">${c.kind[0].toUpperCase()+c.kind.slice(1)}</b>, ${(c.area_m2).toLocaleString()} m²${c.built_share>.05?', '+Math.round(c.built_share*100)+'% roofed before':''}${M&&c.matches>.05&&(S.signature_on=='all land'||c.built_share>.05)?`, ${Math.round(c.matches*100)}%${S.signature_on=='all land'?'':' of its buildings'} like “${M}”`:''}<br><span class="mute">Between ${c.last_before||'?'} and ${c.first_seen}. ${c.lat.toFixed(5)}, ${c.lon.toFixed(5)}</span></p>`;
b.onclick=()=>{ring?.remove();ring=document.createElement('div');ring.className='ring';const [x,y,w,h]=c.box;ring.style.left=(x+w/2)/D.w*100+'%';ring.style.top=(y+h/2)/D.h*100+'%';ring.style.width=Math.max(26,Math.max(w,h)/D.w*map.clientWidth*1.3)+'px';ring.style.aspectRatio='1';map.append(ring);set(0);map.scrollIntoView({behavior:'smooth',block:'center'})};$('#cards').append(b)}
if(D.lines.length){$('#pois').innerHTML='<h2>Points of interest</h2><p class="mute">A point shows its distance from its own normal year, one dot per clear image, with the alarm level as a dashed line. A place shows how much of its ground has changed so far.</p>';
for(const l of D.lines){const place=l.what!=='point',T=l.t.map(d=>+new Date(d)),a=T[0],z=T[T.length-1],W=1100,H=120,X=t=>48+(t-a)/(z-a)*(W-58),mx=place?Math.max(.2,...l.v)*1.1:Math.max(D.alarm*1.6,...l.v.filter(v=>v!=null)),Y=v=>H-20-v/mx*(H-32);let g='';
for(let y=new Date(l.t[0]).getFullYear()+1;+new Date(y+'-01-01')<z;y++){const x=X(+new Date(y+'-01-01'));g+=`<line x1="${x}" x2="${x}" y1="8" y2="${H-20}" stroke="#2d3035"/><text x="${x+4}" y="${H-5}" fill="#9aa0a6" font-size="12">${y}</text>`}
if(place){const s=[.05,.1,.25,.5].find(q=>mx/q<4.5);for(let q=s;q<=mx;q+=s)g+=`<line x1="48" x2="${W-10}" y1="${Y(q)}" y2="${Y(q)}" stroke="#2d3035"/><text x="42" y="${Y(q)+4}" fill="#9aa0a6" font-size="12" text-anchor="end">${Math.round(q*100)}%</text>`;
g+=`<path d="M${X(T[0])} ${Y(0)}${l.v.map((v,i)=>`L${X(T[i])} ${Y(v)}`).join('')}L${X(z)} ${Y(0)}Z" fill="#e4572e55" stroke="#e4572e" stroke-width="1.5"/>`;l.v.forEach((v,i)=>g+=`<rect x="${X(T[i])-3}" y="8" width="6" height="${H-28}" fill="transparent"><title>${l.t[i]}: ${(v*100).toFixed(1)}%</title></rect>`)}
else{g+=`<rect x="${X(+new Date(D.start))}" y="8" width="${X(z)-X(+new Date(D.start))}" height="${H-28}" fill="#4aa3ff14"/><line x1="48" x2="${W-10}" y1="${Y(D.alarm)}" y2="${Y(D.alarm)}" stroke="#e4572e" stroke-dasharray="5 4"/>`;l.v.forEach((v,i)=>{if(v!=null)g+=`<circle cx="${X(T[i])}" cy="${Y(v)}" r="3" fill="${v>D.alarm?'#e4572e':'#9aa0a6'}"><title>${l.t[i]}: ${v}</title></circle>`})}
const say=place?`${(l.value*100).toFixed(1)}% ${l.note.split(';')[0].replace('share of ','of ')}${l.first_seen?', most at once by '+l.first_seen:''}`:l.first_seen?'changed, first seen '+l.first_seen:'no lasting change';
$('#pois').insertAdjacentHTML('beforeend',`<div class="poi"><b>${l.name.replace(/</g,'&lt;')}</b> <span class="mute">${say}</span><div class="line" tabindex="0"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Time line of ${l.name.replace(/[<"]/g,'')}">${g}</svg></div></div>`);const box=$('#pois').lastElementChild.lastElementChild;box.scrollLeft=box.scrollWidth}}   // newest first on a phone
</script></html>"""
