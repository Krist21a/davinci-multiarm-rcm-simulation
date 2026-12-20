"""Seal camera-only entrance observations and predicted endpoint proximity before grading."""
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_slit_entrance as eye
import phase4_reacquire_audit as images
from phase4_reacquire_audit import (trial,ROOT,HOME,DATA,SLOTS,read,sha,check,lock,emit,source,replay)
import phase4_reacquire_cut as cut
import phase4_reacquire_sweep as native

ID = 'phase4_slit_entrance_v1'
OUT = DATA/ID
PIN = 'bcb24f8b90a5a3ec7b45826605d85f8320624664356bbc98de486c3ca4113db0'
CAPTURE = '695c56fc2d67219bf2fbbd8b98b1925d2af1643d6c34bccb0cff7177f8d8718e'
PHYSICAL = '01a2ef59a9e9c80223e1f14a983cb1a8c5cec1f461b5139f240086f9d368dda9'
TICKS = dict(control=[354,355],early=[483,484],middle=[499,500],late=[515,516])
METHODS = (*eye.METHODS,'unanimous')
RADIUS = .30


def plan(pin):
    a,b = trial.REPORT,cut.OUT
    check(pin==PIN==sha(b/'lock.json')==sha(HOME/cut.ID/'lock.json') and lock(b)==read(b/'lock.json')
          and CAPTURE==sha(a/'lock.json')==sha(HOME/trial.ID/'audit/lock.json') and lock(a)==read(a/'lock.json')
          and read(b/'start.json')['optical']==CAPTURE and trial.seal()==read(trial.OUT/'lock.json')
          and sha(trial.OUT/'lock.json')==read(a/'start.json')['physical']==sha(HOME/trial.ID/'lock.json'),
          'changed optical inputs')
    cases = read(a/'start.json')['cases']
    for g in set(cases.values()):
        check(sha(HOME/g/'lock.json')==sha(DATA/g/'lock.json'),'unverified reference')
    paths = [Path(__file__),*(Path(m.__file__) for m in (eye,images,replay.old,cut,native)),
             ROOT/'scripts/vision/phase4_plain_read.py',ROOT/'scripts/vision/phase4_narrow_observer.py']
    return dict(id=ID,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                cases=cases,angles=[.5,0.],radius_mm=RADIUS,methods=list(METHODS),pairs=TICKS,
                optical=CAPTURE,poses=pin,physical=PHYSICAL,authority=False,qualification=False,independent_trials=0,
                design='Retrospective visibility experiment after identifying entrance damage. Only '
                'nominal images used for reader development. Measure the two wall ends in native WORK '
                'RGB-D with the same-exposure parked optical chart. Compare wall pixel, silhouette '
                'midpoint and local plane extrapolation. Compare the pair mean to the original 20 '
                'swept triangles and retain per-image disagreement. For each locked cutter pose '
                'estimate proximity of either entrance endpoint. Evaluate endpoint localization and '
                'concurrent sweep separately from later extra-edge prediction. Four poses of a single '
                'failure are correlated. No new authorization or change to any earlier refusal.')


def condition(key):
    return 'control' if key=='control' else 'recovered'


def labels(values):
    x = np.asarray(values)
    check(x.shape==(2,2,3) and np.isfinite(x).all() and (x>=0.).all(),'missing distance')
    minimum = x.min(axis=1)
    votes = {m:'hit' if x[:,:,i].mean(axis=0).min()<=RADIUS else 'clear' for i,m in enumerate(eye.METHODS)}
    votes['unanimous'] = 'hit' if minimum.max()<=RADIUS else 'clear' if minimum.min()>RADIUS else 'unknown'
    return votes


def proximity(pair,station,poses,model):
    complete = all(not x['missing'] for x in pair)
    if complete:
        cloud = eye.world(pair,station).reshape(-1,3)
    results = {}
    for m,q in poses.items():
        if q is None:
            results[m] = None
        elif not complete:
            results[m] = dict(votes=dict.fromkeys(METHODS,'unknown'),distances_mm=None)
        else:
            tr = eye.sectors(model.pose(np.asarray(q)),model.blade_local())
            values = eye.distances(cloud,tr).reshape(2,2,3)
            results[m] = dict(votes=labels(values),distances_mm=values.tolist())
    return results


def measure(n,g,key,record,poses,station,model):
    control = key=='control'
    folder = DATA/(g if control else trial.ID)/n
    files = read(folder.parent/'lock.json')
    check(sha(folder/'run.json')==files[n+'/run.json'],'changed camera record')
    d = read(folder/'run.json')
    index = list(TICKS).index(key)
    pair = record['control'] if control else record['observed'][index-1]
    images_seen,timings = [],[]
    for j,(shot,tick) in enumerate(zip(pair['shots'],TICKS[key],strict=True)):
        tag = 'recovery_'+str(2*index+j)
        row = d[tag]
        check(row['steps']==tick==shot['record']['steps'] and row['digest']==shot['record']['digest']
              and row['stamp']==shot['record']['stamp'] and row['shutter']==shot['record']['shutter']
              and shot['record']['jaws']==[0.,0.],'wrong exposure')
        pixels = images.frame(folder,files,d,tag)
        start = perf_counter_ns()
        out = eye.observe(pixels,shot['observation']['result'])
        timings.append((perf_counter_ns()-start)*1.e-6)
        images_seen.append(out)
    check([x['digest'] for x in images_seen]==pair['geometry']['images'] and
          (index>1 or poses['digests']==pair['geometry']['images']) and not poses['authority'],'stale pair')
    return dict(images=images_seen,ticks=TICKS[key],ms=timings,
                results=proximity(images_seen,station,poses['poses'],model))


def predict(pin):
    cfg = plan(pin)
    check(not OUT.exists(),'reused prediction')
    model = source.run.first.reach.constants()[0]
    records = read(trial.REPORT/'predictions.json')
    poses = read(cut.OUT/'predictions.json')
    station = read(trial.OUT/'registration.json')['station']
    rows = {}
    with patch.dict(replay.old.host.packet.VIEWS,work=replay.old.window.VIEW):
        for n,g in cfg['cases'].items():
            rows[n] = {k:measure(n,g,k,records[n],poses[n][condition(k)],station,model) for k in TICKS}
            print(n,[(k,[x['missing'] for x in r['images']]) for k,r in rows[n].items()],flush=True)
    check(cfg==plan(pin),'different source')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1]=='--predict','supply pose receipt')
    predict(sys.argv[2])
