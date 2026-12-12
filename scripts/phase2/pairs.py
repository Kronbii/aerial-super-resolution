import sys, re, json, requests, collections
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin
M='https://maxar-opendata.s3.amazonaws.com/events/'
N='https://noaa-eri-pds.s3.amazonaws.com/'
S=requests.Session()
def noaa_tiles(ev):
    out=[];tok=None
    while True:
        p={'list-type':'2','prefix':ev+'/','max-keys':'1000'}
        if tok:p['continuation-token']=tok
        r=S.get(N,params=p,timeout=60).text
        for k in re.findall(r'<Key>([^<]+\.tif)</Key>',r):
            m=re.search(r'/(\d{8})[a-z]_RGB/\d{8}[a-z]C(\d{3})(\d\d)(\d\d)w(\d\d)(\d\d)(\d\d)n\.tif',k)
            if m:
                d,a,b,c,e,f,g=m.groups()
                lon=-(int(a)+int(b)/60+int(c)/3600); lat=int(e)+int(f)/60+int(g)/3600
                out.append((d,(lon,lat-0.0125,lon+0.0125,lat),k))
        t=re.search(r'<NextContinuationToken>([^<]+)<',r)
        if not t:break
        tok=t.group(1)
    return out
def maxar_items(ev,dmin,dmax):
    c=S.get(M+ev+'/collection.json',timeout=60).json()
    acq=[urljoin(M+ev+'/collection.json',l['href']) for l in c['links'] if l['rel']=='child']
    items=[]
    def acqitems(u):
        try:
            j=requests.get(u,timeout=60).json()
        except Exception: return []
        d=j['extent']['temporal']['interval'][0][0][:10]
        if not (dmin<=d<=dmax): return []
        return [urljoin(u,l['href']) for l in j['links'] if l['rel']=='item']
    with ThreadPoolExecutor(16) as ex:
        for r in ex.map(acqitems,acq): items+=r
    def get(u):
        try:
            j=requests.get(u,timeout=60).json()
            p=j['properties']
            return dict(id=j['id'],bbox=j['bbox'],dt=p['datetime'][:10],gsd=p.get('gsd'),offnadir=p.get('view:off_nadir'),cloud=p.get('tile:clouds_percent'),plat=p.get('platform'),vis=urljoin(u,j['assets']['visual']['href']),area=p.get('tile:data_area'))
        except Exception as e: return None
    with ThreadPoolExecutor(24) as ex:
        return [x for x in ex.map(get,items) if x]
def ov(a,b): return not(a[2]<=b[0] or b[2]<=a[0] or a[3]<=b[1] or b[3]<=a[1])
mev,nev,dmin,dmax=sys.argv[1:5]
nt=noaa_tiles(nev); print('NOAA tiles',len(nt),sorted(collections.Counter(t[0] for t in nt).items()))
if nt:
    print('NOAA bbox',min(t[1][0] for t in nt),min(t[1][1] for t in nt),max(t[1][2] for t in nt),max(t[1][3] for t in nt))
mi=maxar_items(mev,dmin,dmax); print('Maxar items',len(mi),sorted(collections.Counter((m['dt'],m['plat']) for m in mi).items()))
pairs=collections.defaultdict(list)
for m in mi:
    for d,b,k in nt:
        if ov(m['bbox'],b): pairs[(m['dt'],d)].append((m,k))
for (md,nd),v in sorted(pairs.items()):
    ms={x[0]['id'] for x in v}; ks={x[1] for x in v}
    print(f'maxar {md} x noaa {nd}: {len(ms)} maxar tiles, {len(ks)} noaa tiles')
# print best example: lowest cloud, lowest off-nadir with smallest date gap
best=None
for (md,nd),v in pairs.items():
    for m,k in v:
        gap=abs(int(md.replace('-',''))-int(nd)) 
        key=(m['cloud'] or 0)>5, gap, m['offnadir'] or 99
        if best is None or key<best[0]: best=(key,m,k)
if best: print('EXAMPLE',json.dumps(best[1]),N+best[2])
