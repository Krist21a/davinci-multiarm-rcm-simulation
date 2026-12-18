"""Keep the original 19-pair challenge and check empirical interval coverage by trajectory."""
from contextlib import chdir
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_relative_depth as recent
from phase4_relative_depth import (ROOT,HOME,DATA,read,sha,emit,check,lock,prior,sensor,optical,
                                    sweep,first,SHIFT,SLOTS)

ID = 'phase4_range_transfer_v1'
OUT = DATA/ID
OLD = HOME/'phase4_current_surface_v5'
NEW = HOME/recent.ID
PINS = ('3f2139c3fbe97b08a15b8768e244f2e7a2d6da4e21cb972a92a19654b1da9c22',
        '9e9e62fabe1cb6f00ac0027718d556e198ff99017581b77c1a2b3f6d60ad9eba')
MODES = ('current','wide')


def plan():
    files = [Path(__file__),Path(recent.__file__),Path(optical.__file__)]
    for p,pin in zip((OLD,NEW),PINS,strict=True):
        r = read(p/'summary.json')
        check(sha(p/'summary.json')==pin and sha(p/'lock.json')==r['lock'] and
              sha(p/'scores.json')==r['scores'],'different comparison')
        files.extend([p/'summary.json',p/'scores.json',p/'lock.json'])
    check(read(NEW/'start.json')==recent.plan() and read(NEW/'summary.json')['candidates']==['wide'],
          'unknown candidate')
    return dict(id=ID,parents=list(PINS),studies=prior.STUDIES,slots=SLOTS,modes=list(MODES),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},origin=prior.registration(),
        design='Remeasure all original 24 attempts from the V5 surface experiment. Reproduce the '
               '19 eligible pairs, original wall and surface tests, geometry, gaps and all 51 invalid '
               'shifts. Require no lost valid approvals, no invalid approvals and no increase in mean '
               'absolute gap error on the 13 distinct pairs outside the recent 26-pair study. '
               'For each method use only non-overlapping V7-10 chain trajectories to set a descriptive '
               '90 percent split interval from the higher order statistic ceil(.90*(n+1)) of each '
               'pair maximum absolute gap error divided by surface standard error. Evaluate on all '
               '26 camera resume pairs, once per trajectory, reporting coverage and median radius '
               'against two unscaled standard errors. No independent probability guarantee on '
               'repeated fixtures, retrospective selection, no control use or added qualifications.')


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    model,constants = first.reach.constants()[0],first.archive.constants()
    with (patch.object(sensor.rim.sensor,'estimate',sensor.rim.estimate),
          patch.object(prior.optical,'observe',partial(optical.alternatives,bias=sensor.MATERIAL_MM)),
          patch.object(prior,'test_cases',recent.compare)):
        rows = {n+'/'+slot:prior.predict_one(n,slot,model,constants) for n in prior.STUDIES for slot in SLOTS}
    check(info==plan(),'changed transfer')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def ratios(items,mode):
    values = []
    for item in items:
        pair = []
        for s in item['shots']:
            m = s['ranges'][mode]
            check(m['sigma_mm']>0.,'invalid uncertainty')
            pair.append(abs(m['gap_mm']-s['actual_mm'])/m['sigma_mm'])
        check(len(pair)==2 and np.isfinite(pair).all(),'invalid pair')
        values.append(max(pair))
    return np.array(values)


def coverage(train,test,mode):
    cal = ratios(train,mode)
    rank = int(np.ceil(.9*(len(cal)+1)))
    check(1<=rank<=len(cal),'missing calibration')
    factor = float(np.sort(cal)[rank-1])
    test_ratios = ratios(test,mode)
    half = [s['ranges'][mode]['sigma_mm'] for c in test for s in c['shots']]
    return dict(rank=rank,factor=factor,nominal=int((test_ratios<=2.).sum()),
                calibrated=int((test_ratios<=factor).sum()),median_radius_mm=float(factor*np.median(half)))


def summarize(rows):
    proof = read(OLD/'scores.json')
    held = read(NEW/'scores.json')
    check(list(rows)==list(proof)==[n+'/'+k for n in prior.STUDIES for k in SLOTS],'missing attempts')
    for k,r in rows.items():
        old = proof[k]
        check(bool(r)==bool(old),'different eligibility')
        if k in held:
            check(r==held[k],'different overlapping transfer')
        if not r:
            continue
        for s,b in zip(r['shots'],old['shots'],strict=True):
            check(s['digest']==b['digest'] and s['actual_mm']==b['actual_mm']
                  and abs(s['ranges']['current']['gap_mm']-b['calibrated_gap_mm'])<1.e-8,
                  'changed image or measured gap')
        for t,b in zip(r['tests'],old['tests'],strict=True):
            check(t['shift']==b['shift'] and t['current']['ok']==b['surface'] and t['valid']==b['valid'],
                  'different original decision')
    cases = [r for r in rows.values() if r]
    train = [r for k,r in rows.items() if k not in held and r]
    test = [r for r in held.values() if r]
    digests = [s['digest'] for c in train+test for s in c['shots']]
    bad = [t for c in cases for t in c['tests'] if not t['valid']]
    check((len(cases),len(train),len(test),len(bad))==(19,13,26,51)
          and len(digests)==len(set(digests))==78,'wrong denominators or repeated exposure')
    stats = {}
    for mode in MODES:
        errors = [abs(s['ranges'][mode]['gap_mm']-s['actual_mm']) for c in train for s in c['shots']]
        stats[mode] = dict(accepted=sum(c['tests'][0][mode]['ok'] for c in cases),
            false_accepts=sum(t[mode]['ok'] for t in bad),mae_mm=float(np.mean(errors)),
            max_mm=max(errors),interval=coverage(train,test,mode))
    wide = stats['wide']
    passed = wide['accepted']==19 and not wide['false_accepts'] and wide['mae_mm']<=stats['current']['mae_mm']
    return dict(pairs=len(cases),overlap=len(cases)-len(train),calibration=len(train),evaluated=len(test),
                invalid=len(bad),stats=stats,passed=passed,authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'different predictions')
    model,runtime = first.reach.constants()[0],sweep.old.stage.native.LuaRuntime()
    with chdir(OUT):
        rows = {k:recent.grade(k,v,model,runtime) for k,v in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
