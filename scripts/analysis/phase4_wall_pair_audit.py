"""Pair V8 and V9 third preparations on the same V9 images, with no simulated extra action."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import phase4_observed_wall_replay as study
import run_phase4_visual_resume_v9 as exp
from phase4_observed_wall_replay import (ROOT,HOME,DATA,read,sha,check,emit,first,KEYS,ROTATIONS,
                                          SLOTS,load_slot,replay,chain,visible)

ID = 'phase4_wall_pair_v1'
OUT = DATA/ID


def registration():
    current = HOME/exp.ID
    plan = read(current/'registration.json')
    physical = read(current/'lock.json')
    report = read(current/'resume/summary.json')
    check(sha(exp.SPEC)==exp.PIN and read(exp.SPEC)==plan['binding']['resume_protocol']
          and physical['registration.json']==sha(current/'registration.json')
          and sha(current/'lock.json')==sha(exp.OUT/'lock.json')==report['physical']
          and report['lock']==sha(current/'resume/lock.json')
          and report['scores']==sha(current/'resume/scores.json') and report['slots']==len(SLOTS)
          and all(sha(ROOT/p)==h for p,h in plan['acquisition_sources'].items()),'changed V9 evidence')
    paths = [Path(__file__),Path(study.__file__),Path(exp.heading.__file__),Path(exp.heading.method.__file__),
             current/'resume/summary.json',current/'resume/scores.json',current/'lock.json',exp.SPEC]
    return dict(id=ID,trial=exp.ID,slots=SLOTS,keys=KEYS,shifts_deg=list(ROTATIONS),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Paired descriptive analysis of every complete V9 third closed placement. Use only '
               'current camera measurements reproduced in the sealed V9 optical audit. Compare the '
               'unchanged V8 and V9 preparations on identical data. Require exact V9 reproduction '
               'and unchanged joint goals whenever both accept. Repeat the historical direction '
               'stress test, without attributing counterfactual cuts or independent trials to it. '
               'Seal all optical decisions before comparing directions with the native neutral '
               'chord. No new movement, parameter fit, qualification or control authority.')


def compare(slot,model,limits):
    _,_,d,station = load_slot(exp.ID,slot)
    if not all(d.get(k,{}).get('consumed') for k in KEYS):
        check(d['closures']<3,'unobserved third stroke')
        return {}
    cycle = d['cycles']['2']
    ref = chain.adjustment.reference.reference(d['observations']['settled'],station)
    plan,R = cycle['approach'],chain.geo.orthogonal(station['cam_R'])
    obs,shots = [],[]
    for k in KEYS:
        frame = cycle['images'][k]
        o = chain.path.observe(frame,d[k],station,model,'near')
        check(o['digest']==d[k]['digest'] and cycle['hold'][k]['timing']['functional'],
              'unconfirmed near exposure')
        obs.append(o)
        shot = dict(key=k,digest=o['digest'],raw=o['v'].tolist())
        try:
            bound = exp.heading.measurement(frame,o,R)
        except ValueError as exc:
            shot.update(error=str(exc))
        else:
            m = frame['result']['direction_wall']
            shot.update(bound,rays=m['rays'],assumed_px=m['assumed_px'],sampled_px=m['sampled_px'])
        shots.append(shot)
    with patch.object(study,'material',exp.heading.method.estimate):
        tests = [study.decision(plan,obs,ref,shots,shift) for shift in ROTATIONS]
    prepared,proofs = {},{}
    for key,prepare in [('raw',visible.prepare),('wall',exp.heading.prepare)]:
        try:
            proof = prepare(d,2,station,model,limits)
        except ValueError as exc:
            prepared[key] = dict(ok=False,reason=str(exc))
        else:
            proofs[key] = proof
            prepared[key] = dict(ok=True)
    check(proofs.get('wall')==cycle.get('proof'),'different executed preparation')
    if len(proofs)==2:
        check(all(proofs['raw'][k]==proofs['wall'][k] for k in ('q','end_q','ids')),
              'direction changed a shared joint target')
    return dict(shots=shots,tests=tests,prepared=prepared)


def predict():
    info = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    model,limits,_ = first.reach.constants()
    rows = {exp.ID+'/'+slot:compare(slot,model,limits) for slot in SLOTS}
    check(registration()==info,'changed input')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==[exp.ID+'/'+slot for slot in SLOTS],'missing slot')
    cases = [r for r in rows.values() if r]
    shots = [s for r in cases for s in r['shots']]
    tests = [t for r in cases for t in r['tests']]
    invalid = [t for t in tests if not t['valid']]
    check(len({s['digest'] for s in shots})==len(shots),'duplicate measurement')
    check(all([s['key'] for s in r['shots']]==KEYS and
              [t['shift'] for t in r['tests']]==list(ROTATIONS) for r in cases),'incomplete placement')
    measured = [s for s in shots if 'wall_deg' in s]
    stats = {}
    for name in ('raw','wall'):
        check(all(t['valid']==(t['true_deg']<=2.) and t[name]==(name+'_drift_deg' in t)
                  and (not t[name] or 0.<=t[name+'_drift_deg']<=2.) for t in tests),'bad vote')
        check(all(not r['prepared'][name]['ok'] or r['tests'][0][name] for r in cases),
              'unverified direction')
        errors = [s[name+'_deg'] for s in measured]
        check(all(np.isfinite(e) and 0.<=e<=180. for e in errors),'bad angle')
        stats[name] = dict(ready=sum(r['prepared'][name]['ok'] for r in cases),
              mae_deg=float(np.mean(errors)) if errors else None,worst_deg=max(errors,default=None),
              false_accepts=sum(t[name] for t in invalid),
              false_refusals=sum(t['valid'] and not t[name] for t in tests))
    check(all(all('wall_deg' in s for s in r['shots']) or
              not any(t['wall'] for t in r['tests']) for r in cases),'unobserved wall')
    def change(a,b):
        return sum(r['prepared'][a]['ok'] and not r['prepared'][b]['ok'] for r in cases)
    return dict(slots=len(rows),pairs=len(cases),frames=len(shots),measured=len(measured),
                invalid=len(invalid),valid=len(tests)-len(invalid),stats=stats,
                gained=change('wall','raw'),lost=change('raw','wall'),
                new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'changed camera predictions')
    rows = {k:study.grade(k,c) for k,c in read(OUT/'predictions.json').items()}
    stats = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected optical seal')
        score(sys.argv[2])
