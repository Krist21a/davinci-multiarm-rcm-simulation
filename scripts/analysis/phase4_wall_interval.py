"""Screen a self-consistent same-frame wall geometry and its conditional angular interval."""
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_early_wall_replay as prior
import phase4_wall_interval_fit as eye
from phase4_early_wall_replay import (ROOT,HOME,DATA,TRIALS,SLOTS,read,sha,check,emit,first,lock,old)

ID = 'phase4_wall_interval_v1'
OUT = DATA/ID
PIN = '1a3d21cfd8328cbce8c92991c160ecd3d53255623a5e398a40757d8a4bf4605c'


def plan():
    root = HOME/prior.ID
    check(sha(root/'summary.json')==PIN and read(root/'start.json')==prior.plan()
          and sha(root/'scores.json')==read(root/'summary.json')['scores'],'different direction study')
    paths = [Path(__file__),Path(eye.__file__),root/'summary.json',root/'scores.json',root/'start.json']
    return dict(id=ID,prior=PIN,trials=TRIALS,slots=SLOTS,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Same 36 development slots as the early two-image comparison, excluding new V11 '
               'data. No fitting to the reference, other views or to geometric scores. Recompute '
               'the lip depth and chord jointly with the measured wall centroid. Require a unique '
               'physical solution on the same ray. Propagate two standard errors of the mean '
               'wall-plane coordinate to the chord, conditional on fixed observed front pixel, '
               'width and far edge. Test the resulting angular radius against full angular error. '
               'Carry both original 2 degree single-frame vetoes, both near and total consensus, '
               'joint and blade checks and all prior numerical rotations unchanged. Require no '
               'new refusals or false accepts, no missing shots, lower mean and worst errors '
               'and at least 90 percent empirical interval coverage. Count all slots. '
               'A conditional interval does not claim calibrated confidence. No control change.')


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    constants = first.archive.constants()
    settings = first.reach.constants()
    rows = {}
    for trial in TRIALS:
        for slot in SLOTS:
            logged = []
            def measure(packet,c):
                logged.append(None)
                m = eye.observe(packet,c)
                logged[-1] = dict(sigma_mm=m['sigma_mm'],radius_deg=m['radius_deg'])
                return dict(m,heading=m['adjusted'])
            with patch.object(prior,'sensor',SimpleNamespace(measure=measure,window=eye.window)):
                case = prior.predict_one(trial,slot,constants,*settings)
            for shot,reading in zip(case.get('shots',[]),logged,strict=True):
                shot['interval'] = reading
            rows[trial+'/'+slot] = case
    check(info==plan(),'changed sources')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,item):
    if not item:
        return {}
    result = old.grade(key,item)
    for m,shot in zip(result['shots'],item['shots'],strict=True):
        m['interval'] = shot['interval']
    return result


def summarize(rows):
    before = read(HOME/prior.ID/'scores.json')
    baseline = prior.summarize(before)
    check(list(rows)==list(before),'missing slot')
    gained = lost = invalid = 0
    shots = []
    for key,record in rows.items():
        ref = before[key]
        check(bool(record)==bool(ref),'different exposures')
        if not record:
            continue
        check(record['prepared']['raw']==ref['prepared']['raw'] and len(record['shots'])==2,
              'changed precondition')
        for t,s in zip(record['tests'],ref['tests'],strict=True):
            check(all(t[k]==s[k] for k in ('true_deg','valid','shift','raw')),'different challenge')
            invalid += int(not t['valid'] and t['wall'])
        for m,b in zip(record['shots'],ref['shots'],strict=True):
            check(all(m[k]==b[k] for k in ('digest','key','raw_deg')) and
                  ('wall_deg' in m)==bool(m['interval']),'unbound estimate')
            shots.append(m)
        new = record['prepared']['wall']['ok']
        accepted = ref['prepared']['wall']['ok']
        lost += int(accepted and not new)
        gained += int(new and not accepted)
    measured = [m for m in shots if m['interval']]
    covered = sum(m['wall_deg']<=m['interval']['radius_deg'] for m in measured)
    errors = [m['wall_deg'] for m in measured]
    mae = float(np.mean(errors)) if errors else None
    worst = max(errors,default=None)
    earlier = baseline['stats']['wall']
    passed = bool(len(measured)==len(shots) and covered>=.9*len(shots)
                  and not lost and not invalid and mae<earlier['mae_deg'] and worst<earlier['worst_deg'])
    return dict(slots=len(rows),frames=len(shots),measured=len(measured),covered=covered,
        mae_deg=mae,worst_deg=worst,gained=gained,lost=lost,invalid_accepts=invalid,
        baseline=earlier,passed=passed,authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed study')
    cases = {k:grade(k,v) for k,v in read(OUT/'predictions.json').items()}
    report = summarize(cases)
    emit(OUT/'scores.json',cases)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
