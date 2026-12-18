"""Seal paired early direction decisions before loading the mesh for scoring."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_early_wall as logic
import phase4_observed_wall_replay as old
from phase4_observed_wall_replay import (ROOT,HOME,DATA,read,sha,emit,first,SLOTS,check,load_slot,
                                         replay,visible,chain,ROTATIONS,sensor)
from phase4_chain_replay import lock

ID = 'phase4_early_wall_v1'
OUT = DATA/ID
TRIALS = ['phase4_visual_resume_v'+str(i) for i in range(2,11)]
KEYS = old.KEYS[:2]


def plan():
    paths = [Path(m.__file__) for m in (logic,old,sensor,sensor.planar,sensor.rim,chain,visible,
              chain.current,chain.path,visible.control,replay,sys.modules[load_slot.__module__])]
    for name in TRIALS:
        root = HOME/name
        report = read(root/'resume/summary.json')
        check(report['slots']==4 and not report['qualification'] and
              report['physical']==sha(root/'lock.json') and report['scores']==sha(root/'resume/scores.json'),
              'changed development cohort')
        paths.extend([root/'resume/summary.json',root/'resume/scores.json',root/'lock.json'])
    return dict(id=ID,trials=TRIALS,slots=SLOTS,keys=KEYS,shifts_deg=list(ROTATIONS),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__),*paths]},
        design='After V10, compare every complete third near/confirm pair in resume V2-V10. '
               'Retain raw pairwise spread and original parked observations. Change only the '
               'longitudinal axis in the direction check. Each corrected near axis and their '
               'consensus must independently support the initial direction within 2 deg. '
               'Check parked plus near consensus, residual and spread with the original limits. '
               'Reapply every original placement check and verify unchanged commands on overlap. '
               'Use the same rotations and geometric labels as the pre-opening direction study, '
               'applied here to two parked and two near views before any adjustment. Require '
               'no missing estimates or lost placements, recovery of the observed V10 refusal, '
               'smaller mean and worst angular error, and zero invalid approvals including shifts. '
               'Repeated development fixtures only. No motion, opening or qualification credit.')


def predict_one(study,slot,constants,model,limits,protocol):
    folder,files,d,station = load_slot(study,slot)
    if not all(d.get(k,{}).get('consumed') for k in KEYS):
        check('near' not in d.get('cycles',{}).get('2',{}),'missing third images')
        return {}
    settings = read(folder.parent/'registration.json')['binding']['settings']
    cycle = d['cycles']['2']
    ref = chain.adjustment.reference.reference(d['observations']['settled'],station)
    plan = cycle['approach']
    R = np.array(station['cam_R'])
    obs,shots = [],[]
    for k in KEYS:
        o = chain.path.observe(cycle['images'][k],d[k],station,model,'near')
        obs.append(o)
        with patch.dict(replay.old.host.packet.VIEWS,work=sensor.window.VIEW):
            arrays = replay.old.frame(folder,k,files[slot+'/'+k+'.npz'])
        for a in arrays:
            a.flags.writeable = False
        check(replay.old.optics.fingerprint(arrays)==o['digest'] and o['prefix']==5 and
              cycle['hold'][k]['timing']['functional'],'incorrect third exposure')
        shot = dict(key=k,digest=o['digest'],raw=o['v'].tolist())
        try:
            m = sensor.measure(arrays,constants)
        except (ValueError,IndexError,ArithmeticError,np.linalg.LinAlgError) as exc:
            shot.update(error=type(exc).__name__)
        else:
            check(np.allclose(R@m['original'],o['v'],atol=1.e-8,rtol=0.) and
                  np.allclose(R@m['u'],o['u'],atol=1.e-8,rtol=0.),'different original observation')
            check(m['edges']>=14 and 0.<=m['uncertainty_px']<.6,'bad boundary')
            shot.update(axis=(R@m['heading']).tolist(),rays=m['rays'],sampled_px=m['sampled_px'],
                        assumed_px=m['assumed_px'])
        shots.append(shot)
    with patch.object(old,'material',logic.estimate):
        tests = [old.decision(plan,obs,ref,shots,a) for a in ROTATIONS]
    args = d,2,station,model,limits,protocol,settings
    prepared = {}
    for mode in ('raw','wall'):
        try:
            if mode=='raw':
                proof = visible.near(*args)
            else:
                def corrected(views,reference):
                    return logic.estimate(plan,views,reference,shots)
                with patch.object(visible.local,'estimate',corrected):
                    proof = visible.local.near(*args)
        except ValueError as exc:
            prepared[mode] = dict(ok=False,reason=str(exc))
        else:
            if mode=='raw':
                check(proof==cycle.get('near'),'different original placement')
            elif 'near' in cycle:
                check(dict(proof,direction=cycle['near']['direction'])==cycle['near'],'different command')
            prepared[mode] = dict(ok=True)
    check(prepared['raw']['ok']==('near' in cycle),'different original decision')
    return dict(shots=shots,tests=tests,prepared=prepared)


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    constants = first.archive.constants()
    settings = first.reach.constants()
    rows = {s+'/'+k:predict_one(s,k,constants,*settings) for s in TRIALS for k in SLOTS}
    check(info==plan(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==[s+'/'+k for s in TRIALS for k in SLOTS],'missing trial')
    cases = [v for v in rows.values() if v]
    for c in cases:
        check([m['key'] for m in c['shots']]==KEYS and [r['shift'] for r in c['tests']]==list(ROTATIONS),
              'changed challenge')
        for t in c['tests']:
            check(t['valid']==(t['true_deg']<=2.) and all(t[k]==(k+'_drift_deg' in t) and
                  (not t[k] or 0.<=t[k+'_drift_deg']<=2.) for k in ('raw','wall')),'invalid direction')
        check(all(not c['prepared'][k]['ok'] or c['tests'][0][k] for k in ('raw','wall')) and
              (all('wall_deg' in s for s in c['shots']) or not any(t['wall'] for t in c['tests'])),
              'unsupported camera decision')
    shots = [m for c in cases for m in c['shots']]
    check(len({m['digest'] for m in shots})==len(shots),'duplicate exposure')
    good = [m for m in shots if 'wall_deg' in m]
    stats = {}
    tests = [t for c in cases for t in c['tests']]
    invalid = [t for t in tests if not t['valid']]
    for k in ('raw','wall'):
        errors = [m[k+'_deg'] for m in good]
        stats[k] = dict(mae_deg=float(np.mean(errors)),worst_deg=max(errors),
            ready=sum(c['prepared'][k]['ok'] for c in cases),
            direction=sum(c['tests'][0][k] for c in cases),
            false_accepts=sum(t[k] for t in invalid),
            false_refusals=sum(t['valid'] and not t[k] for t in tests))
    target = rows[TRIALS[-1]+'/'+SLOTS[-1]]['prepared']
    check(target['raw']==dict(ok=False,reason='inconsistent observed material direction'),
          'different placement refusal')
    gained = sum(not c['prepared']['raw']['ok'] and c['prepared']['wall']['ok'] for c in cases)
    lost = sum(c['prepared']['raw']['ok'] and not c['prepared']['wall']['ok'] for c in cases)
    added = sum(t['wall'] and not t['raw'] for t in invalid)
    passed = (len(good)==len(shots) and target['wall']['ok'] and not lost and
              not stats['wall']['false_accepts'] and all(stats['wall'][k]<stats['raw'][k]
                                                       for k in ('mae_deg','worst_deg')))
    return dict(slots=len(rows),pairs=len(cases),frames=len(shots),measured=len(good),
                stats=stats,invalid=len(invalid),added=added,recovered=gained,lost=lost,passed=passed,
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'changed predictions')
    cases = {k:old.grade(k,c) for k,c in read(OUT/'predictions.json').items()}
    stats = summarize(cases)
    emit(OUT/'scores.json',cases)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
