"""Freeze same-pair, bilateral entrance placements before evaluation of the wall measurements."""
from pathlib import Path
import sys

import phase4_slit_entrance_audit as entrance
from phase4_slit_entrance_audit import (ROOT,HOME,DATA,read,sha,emit,lock,check,trial,images,source,
                                        cut,native,SLOTS,eye)
import phase4_entrance_balance as planner

ID = 'phase4_entrance_balance_v1'
OUT = DATA/ID
PIN = '5dedd925241274575aeb1c42724d0c595996d1b3bf9abea973cb50039110639a'
KEYS = ('control','early','late')
METHODS = planner.METHODS


def plan(pin):
    p = entrance.OUT
    check(pin==PIN==sha(p/'lock.json') and lock(p)==read(p/'lock.json') and
          read(p/'start.json')==entrance.plan(entrance.PIN) and not (OUT/'scores.json').exists(),
          'changed optical predictions or repeated scoring')
    paths = [Path(__file__),*(Path(m.__file__) for m in
             (planner,entrance,eye,planner.path,planner.adjustment,planner.fit,images.eye,cut))]
    return dict(id=ID,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                optical=pin,geometry=entrance.CAPTURE,methods=list(METHODS),
                pairs={k:entrance.TICKS[k] for k in KEYS},radius_mm=planner.RADIUS,
                cases=read(p/'start.json')['cases'],authority=False,qualification=False,independent_trials=0,
                design='Freeze before physical grading. Replan independently at the two original parked '
                'nominal views, the first post-return pair and the final pair. Retain the original '
                'absolute plan of each pair. Compare translating the full segment along the intact '
                'transverse axis by the smallest amount yielding one native pixel of predicted reserve '
                'or maximizing the smallest entrance and placement margin. Both use the full 0.40 mm '
                'domain at the 0.01 mm IK check scale and recheck solved poses. Count all missing cases. '
                'Test exact direct cuts, complete topology, all support and contact gates using identical '
                'recorded paths. Require previous and current local support separately. No authorization.')


def optical(records,observations,station):
    model,limits = source.run.first.reach.constants()[:2]
    rows = {}
    for n in SLOTS:
        data = records[n]
        stage = rows[n] = {}
        for k in KEYS:
            pair = data['control'] if k=='control' else data['observed'][0 if k=='early' else -1]
            views = observations[n][k]
            check(views['ticks']==pair['geometry']['ticks']==entrance.TICKS[k],'unexpected timing')
            stage[k] = planner.propose(pair,views['images'],station,model,limits)
    return rows


def proposals():
    return optical(read(trial.REPORT/'predictions.json'),read(entrance.OUT/'predictions.json'),
                   read(trial.OUT/'registration.json')['station'])


def predict(pin):
    cfg = plan(pin)
    check(not OUT.exists(),'previous comparison')
    rows = proposals()
    check(cfg==plan(pin),'changed observations')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    for n,stages in rows.items():
        print(n,{k:{m:p['shift_mm'] for m,p in x['plans'].items()} for k,x in stages.items()})
    print('seal',sha(OUT/'lock.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1]=='--predict','supply optical receipt')
    predict(sys.argv[2])
