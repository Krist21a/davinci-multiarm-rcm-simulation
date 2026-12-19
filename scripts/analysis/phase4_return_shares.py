"""Prescribed-pose comparison on the last actually executed request of three relaxed recoveries."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

import phase4_traction_shares as shares
from phase4_traction_shares import (HOME,DATA,ROOT,ARMS,read,sha,emit,check,lab,spans,ROWS,stage)
import phase4_pull_cadence as cadence

ID = 'phase4_return_shares_v1'
OUT = DATA/ID
PIN = '8d33f0e74a68b595d8d5ae85e4a62d7d13a1ebb530848c9c80968ed6ecd3f1ed'
PARENT = stage.LIVE
BINDING = 'd085fa7b5ab54ab5a2fa1cf777b649bc2c1f307a708a49c668cb4e4b17b85264'
START = 464
# Fractions in half-steps of the original equal command. Right fraction is complementary.
MODES = dict(equal=[2]*9,right_first=[1]*4+[2]+[3]*4,left_first=[3]*4+[2]+[1]*4,
             right_pulse=[1,2,3]*3,left_pulse=[3,2,1]*3)


def plan():
    p = HOME/shares.ID
    q = HOME/PARENT
    summary = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN==sha(shares.OUT/'summary.json') and
          sha(p/'scores.json')==summary['scores']==sha(shares.OUT/'scores.json') and
          summary['mechanical_candidates']==['quarter'] and read(p/'start.json')==shares.plan()
          and sha(q/'lock.json')==BINDING==sha(DATA/PARENT/'lock.json') and
          sha(q/'recovery/summary.json')==stage.PARENTS[PARENT][1] and
          read(q/'recovery/summary.json')['scores']==sha(q/'recovery/scores.json'),'changed evidence')
    samples = read(q/'recovery/scores.json')
    cases = {}
    excluded = []
    for k,row in samples.items():
        rec = row['recovery']
        shots = [m['tick'] for m in rec['shots']]
        if rec['end']==464:
            check(rec['updates']==2 and len(rec['events'])==26 and row['support']['steps']==464,
                  'missing authorized movement')
            excluded.append(k)
            continue
        check(rec['updates']==3 and len(rec['events'])==32 and
              shots in ([414,439,464,483],[414,439,464,483,484]) and row['support']['steps'] in (483,515)
              and [e['start'] for e in rec['events'][26:]]==[464,464,470,470,476,476]
              and all(abs(e['step_m']-.0001)<1.e-12 and e['accepted'] and e['readback']
                      for e in rec['events'][26:]),'different executed request')
        cases[PARENT+'/'+k] = sorted(set([*shots[3:],row['support']['steps']]))
    check(len(cases)==3 and len(excluded)==1,'wrong sample set')
    paths = (Path(__file__),Path(shares.__file__),Path(cadence.__file__))
    return dict(id=ID,parent=PIN,physical=BINDING,excluded=excluded,cases=cases,modes=MODES,
        inputs={**shares.plan()['inputs'],**{f.relative_to(ROOT).as_posix():sha(f) for f in paths}},
        design='Physical replay only. Exclude the refusal that never executed the third return. Preserve '
        'every actual step through 464 and after 482. For the last 0.30 mm per arm retain both final '
        'poses, elapsed time, attitudes and nominal net opening at each two-tick step. Interpolate '
        'translations on each measured path. Compare equal with a right or left 75 percent lead, '
        'balanced either over all nine commands or within each set of three. Stop on any native '
        'alarm. Check support and local/full material classes at every original post-request '
        'exposure and last stage. Compare side and central out-of-plane RMS from the second park, '
        'four remaining seam midpoints against the matched equal trajectory, slip and contact minima. '
        'Report maxima during the request separately. Nominate only profiles with no alarm, no loss '
        'in minimum deep and retained counts on either side, unchanged material classes, lower left '
        'RMS and no higher centre or right RMS at all compared exposures. Do not deploy on numerical '
        'differences alone. No visual access, new arm action, qualification or completion credit.',
        authority=False,qualification=False,independent_trials=0)


def trajectory(tcp,u,mode):
    check(mode in MODES and len(tcp) in (483,515) and np.array_equal(tcp[464:482:2],tcp[465:482:2])
          and np.all(tcp[481:]==tcp[481]) and np.shape(u)==(3,) and abs(u@u-1.)<1.e-6,
          'changed command timeline')
    poses = tcp.copy()
    source = tcp[np.r_[463,464:482:2],:,:,3]
    factors = np.array(MODES[mode])
    check(set(factors)<={1,2,3} and sum(factors)==18 and len(factors)==9,'changed budget')
    for a,share in enumerate((factors,4-factors)):
        index = np.cumsum(share)/2.
        x = index.astype(int)
        blend = (index-x)[:,None]
        grid = source[x,a]+blend*(source[np.minimum(x+1,9),a]-source[x,a])
        poses[464:482,a,:,3] = np.repeat(grid,2,axis=0)
    displacement = 1000.*((poses[464:482:2,:,:,3]-source[0])@u)*[-1.,1.]
    expected = np.cumsum(np.column_stack((factors,4-factors)),axis=0)/60.
    check(np.max(abs(displacement-expected))<=.01 and np.max(abs(displacement.sum(1)-np.arange(1,10)/15.))<=.01
          and np.array_equal(poses[:464],tcp[:464]) and np.array_equal(poses[480:],tcp[480:])
          and np.array_equal(poses[:,:,:,:3],tcp[:,:,:,:3]) and (mode!='equal' or np.array_equal(poses,tcp)),
          'unmatched travel, attitude or endpoint')
    return poses[353:],displacement.tolist()


def simulate(w,ticks,mode):
    poses,travel = trajectory(w.tcp,w.u,mode)
    frames,samples = {},[]
    error = 0.
    check(ticks[-1]==len(w.x)==len(w.tcp) and all(x['closures']==2 for x in w.record['monitor'][352:]),
          'different physical horizon')
    for item,xyz in w.simulate(poses):
        t = 353+item['step']
        if t<=START or mode=='equal':
            m = w.record['monitor'][t-1]
            error = max(error,float(1000.*np.linalg.norm(xyz-w.x[t-1],axis=2).max()))
            check(not item['alarms'] and all(sorted(item[a]['active'])==sorted(c['node'] for c in m['contacts'][a])
                  and item[a]['retained']==sorted(m['health'][a]['retained'])
                  and abs(item[a]['drift_mm']-m['health'][a]['drift_mm'])<1.e-6 for a in ARMS),
                  'unmatched original contact')
        if t<=START:
            continue
        delta = xyz-w.x[t-1]
        seam = 500.*((delta[list(ROWS),11]+delta[list(ROWS),12])@w.u)
        samples.append(dict(tick=t,shift_mm=seam.tolist(),**item))
        if t in ticks and not item['alarms']:
            frames[str(t)] = dict(shift_mm=seam.tolist(),**cadence.geometry(w,xyz))
    check(error<1.e-6 and samples and (samples[-1]['alarms'] or samples[-1]['tick']==ticks[-1]),
          'partial replay')
    return dict(poses=travel,samples=samples,frames=frames,maximum_error_mm=error)


def lock():
    return {k:sha(OUT/(k+'.json')) for k in ('start','traces')}


def predict(pin):
    spec = plan()
    check(read(OUT/'start.json')==spec and sha(OUT/'start.json')==pin and not (OUT/'traces.json').exists(),
          'unregistered replay')
    traces = {}
    runtime = lab.LuaRuntime()
    for key,ticks in spec['cases'].items():
        w = lab.Replay(key,runtime)
        state = sha256(w.x[462:464].tobytes()+w.tcp[463].tobytes()).hexdigest()
        profiles = {m:simulate(w,ticks,m) for m in MODES}
        traces[key] = dict(state=state,profiles=profiles)
        print(key,flush=True)
    check(spec==plan(),'changed plan')
    emit(OUT/'traces.json',traces)
    emit(OUT/'lock.json',lock())
    print('seal',sha(OUT/'lock.json'),flush=True)


def score_profile(row):
    seq = row['samples']
    check(all(x['tick']==i+465 and (not x['alarms'] or i==len(seq)-1) for i,x in enumerate(seq)) and
          all(x['shift_mm']==seq[int(t)-465]['shift_mm'] for t,x in row['frames'].items()),'bad sequence')
    return dict(frames=row['frames'],travel=row['poses'],alarm=seq[-1]['alarms'],end=seq[-1]['tick'],
        maximum_error_mm=row['maximum_error_mm'],
        peak_mm=max(max(map(abs,x['shift_mm'])) for x in seq if x['tick']<=482),
        deep=[min(x[a]['deep'] for x in seq) for a in ARMS],
        retained=[min(len(x[a]['retained']) for x in seq) for a in ARMS],
        slip=[max(x[a]['drift_mm'] for x in seq) for a in ARMS])


def summarize(cases,cfg):
    check(list(cases)==list(cfg['cases']) and cfg['modes']==MODES,'wrong schedule')
    for key,case in cases.items():
        ticks = cfg['cases'][key]
        check(len(case['state'])==64 and list(case['profiles'])==list(MODES),'missing case')
        for mode,row in case['profiles'].items():
            ok = not row['alarm']
            end = row['end']
            steps = np.asarray(MODES[mode])
            expected = np.cumsum(np.column_stack((steps,4-steps)),axis=0)/60.
            check(np.asarray(row['travel']).shape==(9,2) and np.max(abs(row['travel']-expected))<=.01
                  and 0.<=row['maximum_error_mm']<1.e-6 and 464<end<=ticks[-1] and
                  list(row['frames'])==[str(t) for t in ticks if t<end or t==end and ok]
                  and (not ok or (end==ticks[-1] and min(row['deep'])>=2 and min(row['retained'])>=3
                                   and 0.<=max(row['slip'])<.15)) and 0.<=row['peak_mm']
                  and (mode!='equal' or (ok and row['peak_mm']<1.e-6)),'changed path')
            for f in row['frames'].values():
                stage.old.validate(f['spans'])
                check(len(f['shift_mm'])==4 and len(f['rms_mm'])==3 and np.isfinite(f['shift_mm']).all()
                      and np.isfinite(f['rms_mm']).all() and min(f['rms_mm'])>=0.,'invalid geometry')
    groups = {}
    for mode in MODES:
        pairs = [(case['profiles'][mode],case['profiles']['equal']) for case in cases.values()]
        frames = [(x,r['frames'][t]) for a,r in pairs for t,x in a['frames'].items()]
        preserve = sum(all(x>=y for k in ('deep','retained') for x,y in zip(a[k],r[k],strict=True))
                       for a,r in pairs)
        same = sum(all(a['spans'][k]['action']==r['spans'][k]['action'] for k in cadence.STATIONS)
                   for a,r in frames)
        improved = sum(a['rms_mm'][0]<r['rms_mm'][0] and all(a['rms_mm'][i]<=r['rms_mm'][i] for i in (1,2))
                       for a,r in frames)
        complete = sum(not a['alarm'] for a,r in pairs)
        offsets = [abs(x) for a,r in frames for x in a['shift_mm']]
        groups[mode] = dict(complete=complete,preserved=preserve,frames=len(frames),unchanged=same,
            joint_improvement=improved,maximum_during_mm=max(a['peak_mm'] for a,r in pairs),
            maximum_at_exposure_mm=max(offsets,default=None),
            worst_slip_mm=max(max(a['slip']) for a,r in pairs),
            candidate=bool(mode!='equal' and complete==preserve==len(pairs)
                           and same==improved==len(frames)==sum(map(len,cfg['cases'].values()))))
    return dict(cases=len(cases),origins=len({x['state'] for x in cases.values()}),
                profiles=groups,trials=len(cases)*len(MODES),excluded=cfg['excluded'],
                independent_trials=0,authority=False,qualification=False,autonomous_completions=0)


def score(pin):
    cfg = plan()
    check(read(OUT/'start.json')==cfg and sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock()
          and not (OUT/'scores.json').exists(),'unsealed input')
    cases = {k:dict(state=x['state'],profiles={m:score_profile(row) for m,row in x['profiles'].items()})
             for k,x in read(OUT/'traces.json').items()}
    summary = summarize(cases,cfg)
    check(plan()==cfg and read(OUT/'lock.json')==lock(),'changed inputs')
    emit(OUT/'scores.json',cases)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--start',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    if args.start:
        cfg = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',cfg)
        print('seal',sha(OUT/'start.json'),flush=True)
    elif args.predict:
        predict(args.predict)
    else:
        score(args.score)
