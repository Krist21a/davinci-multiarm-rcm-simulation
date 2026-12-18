"""Separate-frame replication of fixed magnification followed by a scoring-only ray audit."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

scripts = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(scripts.parent),str(scripts/'learn')]
from scripts.analysis import phase4_reference_scales as screen
from phase4_preload_noise import base,window,OLD,NEW,ROOT,HOME,DATA,SLOTS,KEYS,read,sha,check,emit,lock,sensor,WINDOW
import phase4_reference_edge as edge

ID = 'phase4_fixed_zoom_audit_v1'
OUT = DATA/ID
PIN = 'e09bc7234e89309ec7cfa2f462f42bf1bd90adcfb90ef2fb538b524007f66ce9'
PARENTS = {
    'phase4_visual_resume_v13':'ad26a32e47e850425f9772177962c5d92f31da793df6a01d13de47e16e733e1d',
    'phase4_visual_resume_v14':'a9a09d0f25a7e2c52f54b3ec6f4d6db7814b503d9d9057f1dbd49c7ecc17666b',
    'phase4_visual_resume_v15':'defb0dcc8206d101f199c763ee20921c820102600a72990aa01b5333e3dc2c4e',
    'phase4_relax_probe_v1':'a28ffbcbfe7ef8fdf97218f865c791463e0e45aed770a97382540d2807890134',
    'phase4_relax_probe_v2':'ec9fade10d534e9b48b40b565349ff5413ba413d0f87d716867d48e5729f49e5',
    'phase4_relax_probe_v4':'b059f652d1b75e6561bda412c6df64c89ebbc2a7fb977c0a1a305386dfc87fb1',
}
LENGTHS = ((3,5,5,5),(3,5,5,5),(5,5,5,4),(3,3,3,3),(3,3,3,3),(1,3,1,1))
CASES = [name+'/'+slot+'/'+tag for name,counts in zip(PARENTS,LENGTHS,strict=True)
         for slot,n in zip(SLOTS,counts,strict=True) for tag in window.VISITS[:n]]
INITIAL = [k for k in CASES if k.endswith('/pair')]+[key+'/pair' for key in KEYS]
METHODS = {'native':2,'zoom':4}
GEOM = edge.geometry
STUDY = HOME/screen.ID


def section(name):
    return HOME/name/('resume' if 'resume' in name else 'recovery')


def plan():
    s = read(STUDY/'summary.json')
    check(sha(STUDY/'summary.json')==PIN and s['scores']==sha(STUDY/'scores.json')
          and s['lock']==sha(STUDY/'lock.json') and read(STUDY/'start.json')==screen.plan()
          and not s['eligible'] and len(CASES)==len(set(CASES))==85 and len(INITIAL)==32
          and set(CASES).isdisjoint(read(STUDY/'scores.json'))
          and [screen.model.SCALES[i] for i in METHODS.values()]==[1.,1.125],
          'different discovery set')
    files = [Path(__file__),Path(screen.__file__),Path(edge.__file__),Path(GEOM.__file__),
             Path(GEOM.surface.__file__),Path(base.optical.exp.sensor.__file__),
             ROOT/'scripts/learn/s2u3b_train_cache.py',ROOT/'scripts/learn/markerless_stage1_supervision.py',
             *(STUDY/(k+'.json') for k in ('start','summary','scores','lock'))]
    for name,pin in PARENTS.items():
        p = section(name)
        report = read(p/'summary.json')
        check(sha(p/'summary.json')==pin and report['scores']==sha(p/'scores.json')
              and report['lock']==sha(p/'lock.json') and report['physical']==sha(p.parent/'lock.json'),
              'different paired source')
        files.extend([p/'summary.json',p/'scores.json',p/'lock.json',p.parent/'lock.json'])
    sources = dict(screen.plan()['sources'])
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    return dict(id=ID,parent=PIN,keys=CASES,initial=INITIAL,methods=METHODS,parents=PARENTS,sources=sources,
        design='Fix 1.125x vs native before inference on 85 additional wide frames, 24 initial and 61 '
               'after cutting. Use all available primary visits in V13-15 and recovery V1, V2 and V4. '
               'Historical development replay only. Exclude abandoned V3 with no sealed history. Require '
               'no repeated image, zero lost native positives, zero false intact and a recovered initial '
               'positive for categorical replication. Never select by confidence or change geometry. '
               'Offline only after sealing, compare both decodes with same-time projected columns 9/14 '
               'at rows 0,2,4,6,8,10 on all 24 initial and the original eight development pictures. '
               'Report first three pairs separately, include even invisible network outputs. Compare '
               'measured 3x3 wide and narrow returns against the sheet-only surface within 3 noise SD '
               '(1.5 mm) descriptively. A missing surface hit cannot label an occluder. No feedback '
               'from truth, new family, permission, online changes or qualification.')


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    rows,pending = {},[]
    with sensor.channel(sensor.ADAPTER.v.optical.PY,screen.WORKER) as ask:
        for name in CASES:
            key,tag = name.rsplit('/',1)
            pixels,h = window.image(*base.history(key),tag)
            pending.append((name,pixels,h))
            if len(pending)==2 or name==CASES[-1]:
                a,b = ask(WINDOW.FOCAL,[pending[0][1],pending[-1][1]])
                if len(pending)==1:
                    check(a==b,'nonrepeatable final frame')
                for (k,_,digest),reply in zip(pending,[a,b][:len(pending)],strict=True):
                    rows[k] = dict(reply,digest=digest)
                pending.clear()
                if len(rows)%20==0:
                    print('frames',len(rows),flush=True)
    check(list(rows)==CASES and plan()==spec,'different replication')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def project(world,R,t):
    cam = (world-t)@R
    check(cam.shape==(14,24,3) and np.isfinite(cam).all() and (cam[:,:,2]>0.).all(),'invalid mesh')
    xyz = cam[0:12:2][:,[9,14]].reshape(12,3)
    return 255.5-WINDOW.FOCAL*xyz[:,:2]/xyz[:,2,None]


def footprint(kind,uv,arrays,cam,faces):
    rgb,z,valid = arrays[kind]
    w,h,deg = edge.live.camera.VIEWS[kind]
    check(z.shape==valid.shape==(h,w) and rgb.shape==(h,w,3),'unexpected sensor')
    centre = (np.array([w,h])-1)*.5
    scale = 1. if kind=='wide' else .5*w/np.tan(np.deg2rad(deg)*.5)/WINDOW.FOCAL
    x,y = np.rint(centre+(uv-255.5)*scale).astype(int)
    check(0<x<w-1 and 0<y<h-1,'footprint outside sensor')
    pixels = np.array([[i,j] for j in range(y-1,y+2) for i in range(x-1,x+2)])
    hits = GEOM.cast(cam,faces,255.5+(pixels-centre)/scale)
    residuals = [1000.*float(z[j,i])-mm for (i,j),(_,mm) in zip(pixels,hits,strict=True)
                 if mm is not None and valid[j,i]]
    return dict(sheet=sum(mm is not None for _,mm in hits),measured=len(residuals),
                supported=sum(abs(v)<=1.5 for v in residuals),nearer=sum(v< -1.5 for v in residuals))


def localize(key,raw):
    folder,files,d = base.history(key)
    for f in ('result.json','support.npz'):
        check(sha(folder/f)==files[folder.name+'/'+f],'changed geometry')
    r = read(folder/'result.json')
    pair = d['pair']
    step = 143
    sample = r['monitor'][step]
    sheet = r['plain']['sheet']
    faces,counts = GEOM.topology([])
    check(r['run_sha256']==sha(folder/'run.json') and r['support_sha256']==sha(folder/'support.npz')
          and sample['time_s']==pair['stamp'] and d['observations']['arrival']['steps']==step+1
          and r['plain']['skins']==counts==[1196,144] and pair['wide_hash']==raw['digest']
          and pair['wide']['focal']==WINDOW.FOCAL==edge.WINDOW.FOCAL,'wrong shutter')
    exp = base.optical.exp
    with patch.object(exp.sensor,'OUT',folder.parent),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS):
        arrays = {kind:exp.sensor.load(folder,'arrival',1,kind,pair['frames'],files)
                  for kind in ('wide','narrow')}
    R,t = sensor.validate_camera(pair)
    with np.load(folder/'support.npz',allow_pickle=False) as data:
        world = data['nodes'][step]
        verts = GEOM.vertices(world,[sheet['u'],sheet['v']],r['effective_grip']['layer_m'],
                              sample['contacts'],data['tcp'][step])
    uv = project(world,R,t)
    cam = (verts-t)@R
    methods = {}
    for method,i in METHODS.items():
        p = raw['predictions'][i]
        diff = np.asarray(raw['points'][i])-uv
        methods[method] = dict(errors_px=np.linalg.norm(diff,axis=1).tolist(),
            seen=[x for item in p['stations'] for x in item['visible']])
    rays = {kind:[footprint(kind,pt,arrays,cam,faces) for pt in uv] for kind in arrays}
    return dict(stamp=pair['stamp'],methods=methods,rays=rays)


def grade(raw):
    check(list(raw)==CASES and sha(screen.OUT/'lock.json')==sha(STUDY/'lock.json')
          and read(screen.OUT/'lock.json')==lock(screen.OUT),'wrong discovery lock')
    discovery = read(screen.OUT/'predictions.json')
    seen = {v['digest'] for v in discovery.values()}
    frames = {}
    for name,v in raw.items():
        key,tag = name.rsplit('/',1)
        n,slot = key.split('/')
        p,files,d = base.history(key)
        r = read(section(n)/'scores.json')[slot]
        i = window.VISITS.index(tag)
        check([t for t in window.VISITS if t in d]==list(r['visits'])
              ==[k.split('/')[-1] for k in CASES if k.startswith(key+'/')],'missing visit')
        check(v['digest'] not in seen and window.image(p,files,d,tag)[1]==v['digest'],'duplicate or changed frame')
        seen.add(v['digest'])
        if i:
            event = r['damage']['events'][i-1]
            check(event['passed'] and event['exact'] and event['target']==2*i+1,'different damage')
        a = screen.describe(v)['intact']
        if not i:
            check(a[2]==(d[tag]['wide']['raw_action']=='UNCUT')
                  ==(r['visits'][tag]['wide']=='UNCUT'),'changed native reference')
        frames[name] = dict(digest=v['digest'],stage=i,native=a[2],zoom=a[4])
    geometry = {name:localize(name.rsplit('/',1)[0],raw[name] if name in raw else discovery[name])
                for name in INITIAL}
    return dict(frames=frames,geometry=geometry)


def stats(items,count):
    result = {}
    for kind in ('wide','narrow'):
        rays = [p for item in items for p in item['rays'][kind][:count]]
        check(len(rays)==len(items)*count and all(0<=p['nearer']<=p['nearer']+p['supported']
              <=p['measured']<=p['sheet']<=9 and p['supported']>=0 for p in rays),'invalid ray counts')
        result[kind] = dict(supported=sum(p['supported']>0 for p in rays),
                            nearer_only=sum(p['nearer']>0 and not p['supported'] for p in rays))
    for method in METHODS:
        pts = [r['methods'][method] for r in items]
        errors = np.array([v['errors_px'] for v in pts])
        seen = np.array([v['seen'] for v in pts])
        check(errors.shape==seen.shape==(len(items),12) and np.isfinite(errors).all()
              and errors.min()>=0. and seen.dtype.kind=='b','invalid location')
        vals = errors[:,:count]
        result[method] = dict(seen=int(seen[:,:count].sum()),mean_px=float(vals.mean()),
                             rms_px=float(np.sqrt(np.mean(vals**2))),p95_px=float(np.percentile(vals,95)))
    return dict(points=len(items)*count,**result)


def summarize(rows):
    frames,geometry = rows['frames'],rows['geometry']
    check(list(frames)==CASES and list(geometry)==INITIAL and len({v['digest'] for v in frames.values()})==85
          and all(v['stage']==window.VISITS.index(k.split('/')[-1])
                  and all(type(v[m]) is bool for m in METHODS) for k,v in frames.items()),'incomplete replication')
    intact = [v for v in frames.values() if not v['stage']]
    cut = [v for v in frames.values() if v['stage']]
    check(len(intact)==24 and len(cut)==61 and sum(v['native'] for v in intact)==22,'different baseline')
    gain = sum(v['zoom'] and not v['native'] for v in intact)
    loss = sum(v['native'] and not v['zoom'] for v in intact)
    def counts(group):
        return dict(n=len(group),**{m:sum(v[m] for v in group) for m in METHODS})
    locations = {}
    for group,keys in [('additional',INITIAL[:24]),('v16',INITIAL[24:28]),('v5',INITIAL[28:])]:
        items = [geometry[k] for k in keys]
        locations[group] = dict(entry=stats(items,6),all=stats(items,12))
    return dict(initial=counts(intact),cut=counts(cut),gained=gain,lost=loss,
                replicated=gain>0 and loss==0 and not any(v['zoom'] for v in cut),
                locations=locations,authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed test')
    rows = grade(read(OUT/'predictions.json'))
    s = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print(s['initial'],s['cut'],s['replicated'],'seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected seal')
        score(sys.argv[2])
