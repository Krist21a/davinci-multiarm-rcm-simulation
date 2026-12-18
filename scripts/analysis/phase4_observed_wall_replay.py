"""Retired third-stage direction study. Seal camera-only judgments before geometric scoring."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_observed_wall as sensor
import phase4_relative_cues_replay as old
from phase4_relative_cues_replay import (ROOT,HOME,DATA,read,sha,emit,first,SLOTS,check,load_slot,replay,
                                         visible,chain)
from phase4_chain_control import direction_error

ID = 'phase4_observed_wall_v1'
OUT = DATA/ID
TRIALS = old.TEST+['phase4_visual_resume_v8']
EXTRA = '432c9cbcbda934f9968cc9483663a77a30f5a1e53ce2278051f39b7691dc145d'
KEYS = list(chain.tags(2)[:4])
ROTATIONS = (0.,-3.,-2.,-1.,1.,2.,3.)


def registration():
    parent = HOME/old.ID
    next_trial = HOME/TRIALS[-1]
    s = read(next_trial/'resume/summary.json')
    check(sha(parent/'summary.json')=='42a6aa2ab1e9a0ad0d829c05aafddd1620393d5a5866606b4097d2efa3e2c2ee' and
          read(parent/'start.json')==old.registration() and
          sha(next_trial/'resume/summary.json')==EXTRA and s['physical']==sha(next_trial/'lock.json')
          and s['scores']==sha(next_trial/'resume/scores.json'),'different evaluation data')
    paths = [Path(m.__file__) for m in (sensor,sensor.planar,sensor.rim,old,visible,chain,chain.path,
             visible.centre,visible.control,replay,sys.modules[sensor.unit.__module__])]
    return dict(id=ID,studies=TRIALS,slots=SLOTS,keys=KEYS,extra=EXTRA,shifts_deg=list(ROTATIONS),
         sources={p.relative_to(ROOT).as_posix():sha(p) for p in
                  [Path(__file__),*paths,parent/'summary.json',next_trial/'resume/summary.json']},
         design='Development comparison after three observed stops. Include every complete four-shot '
                'third closed placement in 32 attempts. Compare the original wall chart with a face '
                'chord lifted by the measured wall plane at the actual pixel coordinates. No pilot '
                'or evaluation fit. Change only the longitudinal direction of the four near images '
                'during the third pre-opening consensus. Both parked axes, initial reference and '
                'original two-degree drift, residual and spread tests remain. Check original raw '
                'pairwise spread independently. Reapply every remaining original pre-opening check. '
                'Challenge the direction decision separately by rotating all six optical axes around '
                'their width axes and the true neutral chord by the same signed amount. Geometry is '
                'the mean neutral row 5 to row 13 direction projected perpendicular to the width at '
                'the four actual instants. Require no missing measurement or lost preparation, lower '
                'mean and worst direction error, recovery of all three V7/V8 refusals, and no new '
                'geometrically invalid direction acceptance. No command or inferred subsequent success.')


def rotate(u,v,degrees):
    a = np.deg2rad(degrees)
    return v*np.cos(a)+np.cross(u,v)*np.sin(a)


def material(plan,obs,ref,shots):
    check(len(obs)==4 and [s['digest'] for s in shots]==[o['digest'] for o in obs],
          'wrong observed direction')
    all_views = plan['views']+list(obs)
    check(all(direction_error(np.array(x[k]),np.array(y[k]))<=2. for k in ('u','v')
              for x in all_views for y in all_views),'raw direction spread')
    revised = [dict(o,v=np.array(s['axis'])) for o,s in zip(obs,shots,strict=True)]
    return visible.estimate(plan,revised,ref)


def decision(plan,obs,ref,shots,angle):
    def perturb(x):
        return dict(x,v=rotate(np.array(x['u']),np.array(x['v']),angle))
    shifted = dict(plan,views=[perturb(x) for x in plan['views']])
    views = [perturb(o) for o in obs]
    result = dict(shift=angle)
    for mode in ('raw','wall'):
        try:
            if mode=='raw':
                _,info = visible.estimate(shifted,views,ref)
            else:
                revised = [dict(s,axis=rotate(o['u'],np.array(s['axis']),angle))
                           for o,s in zip(obs,shots,strict=True) if 'axis' in s]
                _,info = material(shifted,views,ref,revised)
        except ValueError:
            result[mode] = False
        else:
            result[mode] = True
            result[mode+'_drift_deg'] = info['drift_deg']
    return result


def predict_one(study,slot,constants,model,limits):
    folder,files,d,station = load_slot(study,slot)
    if not all(d.get(k,{}).get('consumed') for k in KEYS):
        check(d['closures']<3,'missing third images')
        return {}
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
            shot.update(axis=(R@m['heading']).tolist(),rays=m['rays'],sampled_px=m['sampled_px'],
                        assumed_px=m['assumed_px'])
        shots.append(shot)
    tests = [decision(plan,obs,ref,shots,a) for a in ROTATIONS]
    prepared = {}
    for mode in ('raw','wall'):
        try:
            if mode=='raw':
                proof = visible.prepare(d,2,station,model,limits)
                check(proof==cycle.get('proof'),'changed original opening')
            else:
                def corrected(views,reference):
                    return material(plan,views,reference,shots)
                with patch.object(visible.local,'estimate',corrected):
                    visible.centre.prepare(d,2,station,model,limits,'registered')
        except ValueError as exc:
            prepared[mode] = dict(ok=False,reason=str(exc))
        else:
            prepared[mode] = dict(ok=True)
    check(prepared['raw']['ok']==('proof' in cycle),'changed original decision')
    return dict(shots=shots,tests=tests,prepared=prepared)


def predict():
    info = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    constants = first.archive.constants()
    model,limits,_ = first.reach.constants()
    rows = {s+'/'+k:predict_one(s,k,constants,model,limits) for s in TRIALS for k in SLOTS}
    check(info==registration(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,record):
    if not record:
        return {}
    folder,files,d,_ = load_slot(*key.split('/'))
    check(sha(folder/'support.npz')==files[folder.name+'/support.npz'],'changed geometry')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        xyz,u,v = z['nodes'],z['u'],z['v']
    angles,shots = [],[]
    for m in record['shots']:
        row = d[m['key']]
        check(row['digest']==m['digest'],'wrong exposure')
        x = xyz[row['steps']-1]
        vec = (x[13,11:13]-x[5,11:13]).mean(0)
        actual = sensor.unit(vec-u*(vec@u))
        angles.append(actual)
        shot = {k:m[k] for k in ('key','digest','rays','assumed_px','sampled_px','error') if k in m}
        shot['raw_deg'] = direction_error(np.array(m['raw']),actual)
        if 'axis' in m:
            shot['wall_deg'] = direction_error(np.array(m['axis']),actual)
        shots.append(shot)
    mean = sensor.unit(np.mean(angles,axis=0))
    tests = []
    for r in record['tests']:
        error = direction_error(rotate(u,mean,r['shift']),v)
        tests.append(dict(r,true_deg=error,valid=bool(error<=2.)))
    return dict(shots=shots,tests=tests,prepared=record['prepared'])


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
    challenges = [rows[TRIALS[-j]+'/'+SLOTS[i]] for j,i in ((2,2),(1,2),(1,3))]
    check(all(c and not c['prepared']['raw']['ok'] and
          c['prepared']['raw']['reason']=='inconsistent observed material direction'
          for c in challenges),'different failure population')
    gained = sum(c['prepared']['wall']['ok'] for c in challenges)
    lost = sum(c['prepared']['raw']['ok'] and not c['prepared']['wall']['ok'] for c in cases)
    added = sum(t['wall'] and not t['raw'] for t in invalid)
    passed = (len(good)==len(shots) and gained==3 and not lost and not added and all(
              stats['wall'][k]<stats['raw'][k] for k in ('mae_deg','worst_deg')))
    return dict(slots=len(rows),pairs=len(cases),frames=len(shots),measured=len(good),
                stats=stats,invalid=len(invalid),added=added,recovered=gained,lost=lost,passed=passed,
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'changed predictions')
    cases = {k:grade(k,c) for k,c in read(OUT/'predictions.json').items()}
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
