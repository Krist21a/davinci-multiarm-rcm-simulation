"""Why do initial bilateral reference stations disappear on the new preload? No controller change."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_entry_witness as optical
from phase4_entry_witness import ROOT,HOME,DATA,SLOTS,sensor,WINDOW,read,sha,emit,check,lock

ID = 'phase4_preload_reference_v1'
OUT = DATA/ID
WORKER = ROOT/'scripts/learn/phase4_preload_reference_worker.py'
GROUPS = {'phase4_visual_resume_v16':('resume','51d3d98b42f9056a2dd7f3c2ee90c7fbe03385f040a5d6c3cb4238e0d1677818'),
          'phase4_relax_probe_v5':('recovery','ed7d2a5c4ded3294c2ba688ec5c99f009d3746279b0531005b458d7a11f780ef')}
KEYS = [n+'/'+k for n in GROUPS for k in SLOTS]


def plan():
    files = [Path(__file__),WORKER,Path(optical.__file__),Path(WINDOW.__file__),Path(sensor.__file__)]
    files.extend(WORKER.with_name(k+'.py') for k in ('phase4_reference_paths','phase4_reference_adapter_worker',
        'phase4_reference_canonical_worker','phase4_surface_reference_worker','phase4_entry_raster_worker',
        'phase4_entry_interpolation_worker','s2u3b1_slit_reader_v5_1','s2u3b1_planes','s2q3_refdiag_tap_v1'))
    for name,(section,pin) in GROUPS.items():
        root = HOME/name
        folder = root/section
        report = read(folder/'summary.json')
        check(sha(folder/'summary.json')==pin and report['physical']==sha(root/'lock.json')
              and report['scores']==sha(folder/'scores.json') and report['lock']==sha(folder/'lock.json')
              and sha(root/'registration.json')==read(root/'lock.json')['registration.json'],
              'changed optical source')
        files.extend([root/'registration.json',root/'lock.json',folder/'lock.json',folder/'scores.json',
                      folder/'summary.json'])
    return dict(id=ID,keys=KEYS,sources={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        design='Post hoc diagnostic. Eight actual intact wide images with matched bands, distinct noise '
               'seeds and different mechanical setups. Use the original single-image network, optical '
               'tile convention, projected interior reads and all six stations. Save visibility, round '
               'trip residual, paired mask, eligible plane fits and final station validity before '
               'consulting outcomes. Match every wide result to live and independent records. Examine '
               'the separate HD support comparison if it exists. No synthetic pose, selection, new '
               'threshold, causal attribution, action, recovery or qualification.')


def history(key):
    name,slot = key.split('/')
    folder = DATA/name
    check(sha(folder/'lock.json')==sha(HOME/name/'lock.json'),'wrong collection')
    files = read(folder/'lock.json')
    check(sha(folder/slot/'run.json')==files[slot+'/run.json'],'changed camera trace')
    return folder/slot,files,read(folder/slot/'run.json')


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    rows = {}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for i in range(0,len(KEYS),2):
            keys = KEYS[i:i+2]
            images = [optical.image(*history(k),'pair') for k in keys]
            replies = ask(WINDOW.FOCAL,[v[0] for v in images])
            for key,(_,digest),reply in zip(keys,images,replies,strict=True):
                rows[key] = dict(reply,digest=digest)
    check(spec==plan(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def explain(stations):
    check(len(stations)==6,'missing stations')
    missing = {}
    for j,item in enumerate(stations):
        visible,cycle,plane = item['visible'],item['cycle'],item['plane']
        check(len(visible)==len(cycle)==2,'incomplete pair')
        bad = []
        if not all(visible):
            bad.append('visibility')
        if not all(v is not None and 0.<=v<=1.5 for v in cycle):
            bad.append('cycle')
        if not item['mask']:
            bad.append('mask')
        if bad:
            check(plane is None,'fit after earlier refusal')
        else:
            check(plane is not None and len(plane)==2,'missing plane test')
            if not all(plane):
                bad.append('plane')
        check(item['valid']==(not bad),'changed station outcome')
        if bad:
            missing[str(j)] = bad
    return missing


def support(record):
    xyz = np.array(record['facts']['xyz'],float)
    check(xyz.shape==(4,4,3) and np.isfinite(xyz).all(),'invalid HD evidence')
    w = np.linalg.norm(xyz[:,0]-xyz[:,2],axis=1)*1000
    return [i+4 for i in range(4) if xyz[i,0,2]>0. and xyz[i,2,2]>0. and 8.<=w[i]<=18.]


def grade(key,raw):
    name,slot = key.split('/')
    _,_,d = history(key)
    record = read(HOME/name/GROUPS[name][0]/'scores.json')[slot]
    pair = d['pair']
    wide = pair['wide']
    measured = record['visits']['pair']
    check(raw['digest']==pair['wide_hash'] and raw['reason']==wide['reason']
          and raw['uncut']==(wide['raw_action']=='UNCUT') and measured['wide']==wide['action']
          and measured['narrow']==pair['narrow']['result']['decision']
          and pair['accepted']==measured['accepted'],'unreproduced reference')
    hd = None
    if 'confirm' in d['hold']:
        prior = d['hold']['arrival']['reply']
        now = d['hold']['confirm']['reply']['current']
        a,b = support(prior),support(now)
        m = now['measurement']
        check(m['action']==record['hold']['confirm']['action'],'changed span decision')
        hd = dict(anchor=a,current=b,overlap=sorted(set(a)&set(b)),action=m['action'])
    return dict(raw,wide=measured['wide'],narrow=measured['narrow'],hd=hd,
                missing=explain(raw['stations']),sampling=wide['sampling'])


def summarize(rows):
    check(list(rows)==KEYS and len(set(v['digest'] for v in rows.values()))==8,'missing or duplicate exposure')
    out = {}
    for name in GROUPS:
        group = [rows[name+'/'+k] for k in SLOTS]
        reasons = Counter()
        for row in group:
            check(row['missing']==explain(row['stations']) and row['sampling']['calls']==1,'wrong optical trace')
            valid = [i for i,v in enumerate(row['stations']) if v['valid']]
            early = len(valid)<3 or valid[0]>1
            check(not early or (not row['uncut'] and row['sampling']['rays']==0
                  and row['reason']=='missing_bilateral_entry_or_scale'),'unexpected early reference')
            if not row['uncut']:
                reasons.update(set(v for g in row['missing'].values() for v in g))
        out[name] = dict(wide_intact=sum(r['uncut'] for r in group),
                         narrow_intact=sum(r['narrow']=='UNCUT' for r in group),
                         rejected_with_station_failures=dict(reasons),
                         hd_confirm=sum(r['hd'] is not None for r in group))
    return dict(groups=out,count=len(rows),authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed trace')
    rows = {k:grade(k,r) for k,r in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,'seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
