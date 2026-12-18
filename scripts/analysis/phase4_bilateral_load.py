"""Offline matched left grasp and side-specific load effects at fixed topology and travel."""
from pathlib import Path
import sys

import numpy as np

import phase4_closed_history as closed
from phase4_closed_history import ROOT,HOME,DATA,prior,lab,ARMS,read,sha,emit,check,lock

ID = 'phase4_bilateral_load_v1'
OUT = DATA/ID
CASES = closed.CASES[1:]
MODES = dict(equal=(.20,.20),left=(.25,.20),right=(.20,.25),both=(.25,.25))
PINS = ('273457047f4bd7ebabe8c2f8d8c2c3a4f575c6c94456b1d811d70a6ec2eb4a5c','09cb91dba30264bf5b04e1057956721a2ff69c5d16429a012eab258f99a51af3')


def plan():
    files = [Path(__file__),Path(closed.__file__)]
    for module,pin in zip((closed,prior),PINS,strict=True):
        path = HOME/module.ID
        result = read(path/'summary.json')
        check(sha(path/'summary.json')==pin and result['scores']==sha(path/'scores.json')
              and result['lock']==sha(path/'lock.json') and read(path/'start.json')==module.plan(),
              'changed history')
        files.extend(path/(n+'.json') for n in ('start','scores','lock','summary'))
    return dict(id=ID,sources={**closed.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        cases=CASES,modes_mm={k:list(v) for k,v in MODES.items()},
        design='Eight initial states, matched by mount. Preserve the two recorded left grips and right '
               'grip, jaw angles, solver, layer, friction and first seven poses. On step 8 apply zero '
               'or one additional outward 0.05 mm increment independently on each side. Hold 120 ticks, '
               'require 80 percent median transport of continuously retained points and original depth '
               'counts at load. Replay the same prescribed 3 then 5 row topology and 353-step timing. '
               'From that load release 1.50 mm on each arm in 60 equal increments and hold six ticks. '
               'Stop at the first support alarm including all-original-point 0.15 mm slip. Compare five '
               'recorded-control summaries before interpreting variants. Require four fully supported '
               'completions across mounts for any one grasp/load combination. Tabulate first alarms '
               'and movement completed before alarm. No extra tissue motion is a valid recovery. '
               'Prescribed matrices, no IK, RCM, vision, live control, cutting, material change or Q claim.')


def schedule(world,mode):
    check(mode in MODES,'unknown load')
    arm = np.array([-1.,1.])[:,None]*world.u
    poses = np.repeat(world.tcp[7][None],419,axis=0)
    poses[:7] = world.tcp[:7]
    poses[7:,:,:,3] += .001*(np.array(MODES[mode])-.20)[:,None]*arm
    poses[353:,:,:,3] -= .001*prior.travel('even')[:,:,None]*arm
    check(np.all(np.isfinite(poses)) and np.max(np.linalg.norm(np.diff(poses[6:,:,:,3],axis=0),
          axis=2))<=.00005+1.e-12,'changed per-step limit')
    return poses


def simulate(world,mode):
    trace = []
    for r,xyz in world.simulate(schedule(world,mode)):
        k = r['step']
        if k==128:
            shift = 1000.*(xyz-world.closed).reshape(-1,3)@world.u
            for j,a in enumerate(ARMS):
                ids = r[a]['retained']
                moved = float(np.median(shift[ids])*(-1.,1.)[j]) if ids else 0.
                r[a]['moved_mm'] = moved
                if moved<.80*MODES[mode][j]:
                    r['alarms'].append(a+':transport')
        if k<=128 and world.n==128 and r['psm1']['deep']<3:
            r['alarms'].append('psm1:preload_depth')
        trace.append(r)
        if r['alarms']:
            break
    return trace


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    runtime = lab.LuaRuntime()
    rows = {}
    for name in CASES:
        world = closed.ClosedReplay(name,runtime)
        group = rows[name] = {}
        for mode in MODES:
            group[mode] = simulate(world,mode)
        print(name,[len(v) for v in group.values()],flush=True)
    check(info==plan(),'changed mechanics')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(log):
    check(0<len(log)<=419 and all(r['step']==i+1 and (not r['alarms'] or i==len(log)-1)
          for i,r in enumerate(log)) and (len(log)==419 or log[-1]['alarms']),'changed stopping point')
    n = len(log)
    clean = n-int(bool(log[-1]['alarms']))
    last = log[-1]
    return dict(steps=n,completed=clean==419,alarms=last['alarms'],
        supported_mm=.025*min(60,max(0,clean-353)),waypoints=min(5,max(0,clean-353)//12),
        transport_mm=[log[127][a]['moved_mm'] for a in ARMS] if n>=128 else None,
        initial_slip_mm=[log[352][a]['drift_mm'] for a in ARMS] if n>=353 else None,
        drift_mm=[last[a]['drift_mm'] for a in ARMS],deep=[last[a]['deep'] for a in ARMS],
        retained=[len(last[a]['retained']) for a in ARMS])


def summarize(rows):
    check(list(rows)==CASES and all(list(v)==list(MODES) for v in rows.values()),'incomplete design')
    reference = read(HOME/prior.ID/'scores.json')['records']
    for name in prior.KEYS:
        key = CASES[5] if name==prior.TRIAL else name
        a,b = rows[key]['equal'],reference[name]['even']
        check(a['steps']==353+b['steps'] and all(a[k]==b[k] for k in ('alarms','waypoints','deep','retained'))
              and np.allclose(a['drift_mm'],b['drift_mm'],rtol=0.,atol=1.e-6),'failed equal-load control')
    groups = {}
    for i,side in enumerate(('original','deeper')):
        for mode in MODES:
            cells = [rows[k][mode] for k in CASES[4*i:4*i+4]]
            for r in cells:
                clean = r['steps']-int(bool(r['alarms']))
                check(r['completed']==(clean==419) and r['supported_mm']==.025*min(60,max(0,clean-353))
                      and r['waypoints']==min(5,max(0,clean-353)//12),'continued after alarm')
            groups[side+'_'+mode] = dict(completed=sum(r['completed'] for r in cells),
                loaded=sum(r['steps']>128 for r in cells),relaxing=sum(r['steps']>353 for r in cells),
                supported_mm=[r['supported_mm'] for r in cells],waypoints=sum(r['waypoints'] for r in cells),
                alarms=[r['alarms'] for r in cells])
    return dict(groups=groups,controls=5,comparisons=32,candidates=[k for k,r in groups.items()
                if r['completed']==4],authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'different motion')
    records = read(OUT/'predictions.json')
    rows = {k:{m:grade(log) for m,log in case.items()} for k,case in records.items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected motion seal')
        score(sys.argv[2])
