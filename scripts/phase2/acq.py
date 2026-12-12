import sys, json, requests
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin
M='https://maxar-opendata.s3.amazonaws.com/events/'
ev=sys.argv[1]; targets=json.load(open(sys.argv[2])); dmin=sys.argv[3]
c=requests.get(M+ev+'/collection.json',timeout=60).json()
acq=[urljoin(M+ev+'/collection.json',l['href']) for l in c['links'] if l['rel']=='child']
def g(u):
    try:
        j=requests.get(u,timeout=40).json()
        return (j['extent']['temporal']['interval'][0][0][:10], j['extent']['spatial']['bbox'], u, [urljoin(u,l['href']) for l in j['links'] if l['rel']=='item'])
    except Exception as e: return None
with ThreadPoolExecutor(8) as ex: A=[a for a in ex.map(g,acq) if a]
print('acq',len(A),flush=True)
def ov(a,b): return not(a[2]<=b[0] or b[2]<=a[0] or a[3]<=b[1] or b[3]<=a[1])
def item(u):
    try:
        j=requests.get(u,timeout=40).json(); p=j['properties']
        return dict(bbox=j['bbox'],dt=p['datetime'][:10],gsd=p.get('gsd'),off=p.get('view:off_nadir'),cloud=p.get('tile:clouds_percent'),plat=p.get('platform'),vis=urljoin(u,j['assets']['visual']['href']))
    except Exception: return None
for name,b in targets:
    cand=[a for a in A if a[0]>=dmin and any(ov(bb,b) for bb in a[1])]
    print('##',name,'candidate acquisitions',[(a[0],a[2].split('/')[-1][:16]) for a in cand],flush=True)
    its=[u for a in cand for u in a[3]]
    with ThreadPoolExecutor(8) as ex: I=[i for i in ex.map(item,its) if i and ov(i['bbox'],b)]
    for i in sorted(I,key=lambda i:i['dt'])[:10]: print('   ',i['dt'],i['plat'],'gsd',i['gsd'],'off',i['off'],'cloud',i['cloud'],i['vis'],flush=True)
