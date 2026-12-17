"""Attribute the first lost column after sealing real optical correspondences independently."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_hold_depth as depth
from phase4_hold_depth import HOME,DATA,ROOT,check,read,sha,emit,source,NAMES,NEAR,sensor,STEPS
from phase4_hold_transfer import io,SHAPE,transmit,axes,CHOICE,select,worker

ID = 'phase4_hold_association_v1'
OUT = DATA/ID
BASE = HOME/depth.ID
PIN = '622992ec8b611342cd526aa1a239e0bcb330363cfa984c4db969ec0be73d2c65'
WORKER = ROOT/'scripts/learn/phase4_hold_association_worker.py'
FILTERS = ('reference','current','cycle','agreement','depth')


def registration():
    plan = depth.registration()
    check(sha(BASE/'summary.json')==PIN and plan==read(BASE/'start.json')
          and read(BASE/'summary.json')==dict(depth.summarize(read(BASE/'scores.json')),
                                                start=sha(BASE/'start.json'),scores=sha(BASE/'scores.json'))
          and read(BASE/'summary.json')['near']['14']['foreground']==0,'changed post-lock analysis')
    files = [Path(__file__),Path(depth.__file__),WORKER,WORKER.with_name('phase4_hold_drift_pixels.py'),
             WORKER.with_name('phase4_hold_flow.py')]
    for key in ('start','scores','summary'):
        p = BASE/(key+'.json')
        check(sha(p)==sha(depth.OUT/p.name),'different evidence')
        files.append(p)
    return dict(id=ID,parent=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                optical=source.PIN,offset=CHOICE,
                design='Reproduce the sealed fixed-crop HOLD tracker on every non-reference physical '
                       'pair. Trace each predicate for column 14. Preserve the four original row '
                       'coordinates, the same calibration and measured pixels. Seal predicted reference, '
                       'heat-peak and transported pixel positions before projecting mechanical positions. '
                       'Report all correspondences including rejected points, full coverage, unknown '
                       'positions, absolute errors and displacements relative to the reference. '
                       'Compare to the momentary confirmation and both parked checks. No adjustment, '
                       'motion, timing, qualification, credit for late recovery or new family.')


def pairs(name):
    raw = source.frames(name)
    grid = axes(CHOICE)
    ref = select(raw['arrival'],grid)
    return {tag:(ref,select(item,grid)) for tag,item in raw.items() if tag in STEPS and tag!='arrival'}


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    records = {}
    with patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=transmit),io.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for name in NAMES:
            row = records[name] = {}
            for tag,pair in pairs(name).items():
                item = ask(CHOICE,pair)
                check(item['alignment']==CHOICE,'wrong alignment')
                row[tag] = dict(item,ids=[sensor.optics.fingerprint(x) for x in pair])
    check(plan==registration(),'different source')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def locations(nodes,pose):
    r,t = pose
    xyz = (nodes[4:8,14]-t)@r
    k = np.asarray(worker.intrinsics(CHOICE))
    check(np.isfinite(xyz).all() and (xyz[:,2]>0.).all(),'bad projection')
    uv = k[2:]-k[:2]*xyz[:,:2]/xyz[:,2,None]
    check(((uv>=0.) & (uv<=np.array(SHAPE[::-1])-1)).all(),'outside camera')
    return uv


def residual(values,i,origin,now):
    raw = [values[key][i][2] for key in ('origin','current','track')]
    if any(p is None for p in raw):
        return None
    a,b,c = np.asarray(raw,float)
    check(np.shape(a)==np.shape(b)==np.shape(c)==(2,) and np.isfinite([a,b,c]).all(),'bad tracking')
    norm = lambda x:float(np.linalg.norm(x))
    before = now-origin
    ep,ef = norm(b-now),norm(c-now)
    return dict(peak=ep,flow=ef,movement=norm(before),initial=norm(a-origin),
                peak_delta=norm(b-a-before),flow_delta=norm(c-a-before),gap=norm(b-c),
                closer='flow' if ef<ep else 'peak' if ep<ef else 'tie')


def one(name,items,base):
    group,slot = name.split('/')
    pose = sensor.validate_camera(read(HOME/group/'registration.json')['station'])
    nodes = source.support(name)
    ref = locations(nodes[143],pose)
    check(list(items)==[k for k in STEPS if k in base and k!='arrival'],'missing real pair')
    stages = {}
    for tag,record in items.items():
        old = base[tag]
        flow,m = record['flow'],record['reading']
        levels = flow['surviving']
        check(record['ids']==old['ids'] and record['alignment']==CHOICE and levels['depth']==old['depth']
              and m['action']==old['action'] and m['pair']==old['pair'] and m['rows']==old['rows']
              and m['e_out_mm']==old['error'] and m['MAD_out_mm']==old['mad']
              and list(levels)==list(FILTERS),'different optical result')
        values = flow['pixels']
        points = locations(nodes[STEPS[tag]-1],pose)
        stages[tag] = dict(counts=[levels[k][2] for k in FILTERS],
                            rows=[residual(values,i,ref[i],points[i]) for i in range(4)])
    return stages


def stats(items):
    stages = dict.fromkeys(FILTERS,0)
    for item in items:
        previous = 4
        check(len(item['rows'])==4,'missing station')
        for k,count in zip(FILTERS,item['counts'],strict=True):
            check(0<=count<=previous,'impossible recovery')
            stages[k] += count
            previous = count
    valid = [v for x in items for v in x['rows'] if v is not None]
    fields = {}
    for k in ('initial','movement','peak','flow','peak_delta','flow_delta','gap'):
        values = [v[k] for v in valid]
        check(all(np.isfinite(v) and v>=0. for v in values),'bad residual')
        fields[k] = dict(median=float(np.median(values)),maximum=max(values)) if values else None
    return dict(frames=len(items),counts=stages,finite=len(valid),missing=4*len(items)-len(valid),
                closer=dict(Counter(v['closer'] for v in valid)),errors_px=fields)


def summarize(rows):
    original = read(HOME/source.ID/'scores.json')
    check(list(rows)==NAMES,'missing history')
    for name,record in rows.items():
        check(list(record)==[t for t in STEPS if t!='arrival' and t in original[name]]
              and all(v['counts'][-1]==original[name][t]['depth'][2] for t,v in record.items()),'changed result')
    groups = {k:stats([v[k] for v in rows.values() if k in v]) for k in list(STEPS)[1:]}
    return dict(calls=sum(len(r) for r in rows.values()),stages=groups,
                near=stats([v for r in rows.values() for t,v in r.items() if t in NEAR]),
                diagnostic=True,authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed predictions')
    predictions = read(OUT/'predictions.json')
    check(list(predictions)==NAMES,'incomplete trials')
    optical = read(HOME/source.ID/'scores.json')
    rows = {name:one(name,predictions[name],optical[name]) for name in NAMES}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['near'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
