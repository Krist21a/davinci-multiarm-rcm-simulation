"""Separate the timing of a second stationary exposure from measured versus ideal TCP paths."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_uneven_attribution as prior
from phase4_uneven_attribution import (ROOT,HOME,DATA,read,sha,emit,check,lock,lab,ref,trial,run,transfer,
                                      TIMES,DELAY,GATES,EXPECTED,passed,METHOD,parent,action)

ID = 'phase4_uneven_timing_v1'
OUT = DATA/ID
PIN = '2863f7675142345e4e3942914c8451bceb1f01f21040e46b68af5e201e74e2f4'
MODES = ('ideal_414','ideal_415','measured_414','measured_415')


def plan():
    p = HOME/prior.ID
    s = read(p/'summary.json')
    cfg = prior.plan()
    q = HOME/parent.baseline.ID
    check(cfg==read(p/'start.json') and sha(p/'summary.json')==PIN==sha(prior.OUT/'summary.json') and
          s['scores']==sha(p/'scores.json')==sha(prior.OUT/'scores.json') and s['lock']==sha(p/'lock.json')
          and lock(prior.OUT)==read(p/'lock.json') and s['results']['both']['passed']==3 and
          sha(q/'summary.json')==read(trial.SPEC)['mechanics'] and
          sha(q/'scores.json')==read(q/'summary.json')['scores'],'different controls')
    return dict(id=ID,parent=PIN,control=sha(q/'summary.json'),modes=list(MODES),cases=cfg['cases'],
                inputs={**cfg['inputs'],Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))},
                levels=cfg['levels_um'],authority=False,qualification=False,independent_trials=0,
                design='Post hoc 2x2 on every nominal slot after the observed extra edges with both '
                'fixture amplitudes restored. Reproduce the ideal early and measured late controls. '
                'Move only the first 12 recovery transactions one tick, with matched poses through '
                '414 and from 439 onwards within each family. Compare prescribed paths with measured '
                'fixture TCPs and translations from their terminal pose. Repeat the same nominal '
                'blade, solver, safety and residual travel. Isolate path-family and timing effects '
                'within this simulator only. No extra capture, control change or actuator permission.')


def schedule(cfg):
    reference = read(HOME/parent.baseline.ID/'start.json')['schedule']
    return {n:parent.baseline.moves(reference,v,METHOD) for n,v in cfg['levels'].items()}


def predict(cfg):
    moves = schedule(cfg)
    check(cfg==plan(),'different design')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',moves)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def cross(early,late):
    check(early.shape==late.shape==(234,2,3,4) and np.isfinite([early,late]).all()
          and np.array_equal(early[84],early[85]) and np.array_equal(late[60],late[61]),
          'unmatched hold steps')
    moved,back = early.copy(),late.copy()
    # Indices start at tick 354. Trade the hold at 439 for the stationary exposure at 415.
    moved[61:86] = early[60:85]
    back[61:85] = late[62:86]
    for x,y in ((early,moved),(back,late)):
        check(np.array_equal(x[:61],y[:61]) and np.array_equal(x[85:],y[85:])
              and np.array_equal(x[61:85],y[62:86])
              and np.array_equal(x[61:85:2],x[62:85:2]),'different held poses')
    return dict(zip(MODES,(early,moved,back,late),strict=True))


def controls(n,levels):
    a = read(HOME/parent.baseline.ID/'scores.json')[n]
    key, = [k for k,v in parent.baseline.LEVELS.items() if v==levels]
    b = read(HOME/prior.ID/'scores.json')[n]['both']
    return dict(ideal_414=a['profiles'][key][METHOD],measured_415=b)


def replay(cfg,steps):
    model = run.first.reach.constants()[0]
    runtime = lab.LuaRuntime()
    rows = {}
    for n,g in cfg['cases'].items():
        levels = cfg['levels'][n]
        w = lab.Replay(trial.ID+'/'+n,runtime)
        control = lab.Replay(g+'/'+n,runtime)
        parent.prefix(w,control)
        pred = prior.substitute([1.,1.],levels,'both')
        early = parent.baseline.poses(w.start,w.u,steps[n],METHOD)
        late = parent.trajectory(w,parent.sequence(pred,METHOD,'nominal'))
        paths = cross(early,late)
        code = ref.blade(control,g,n,model,DELAY)
        row = rows[n] = dict(profiles={},max_position_difference_mm=float(
            1000.*np.linalg.norm(early[:,:,:,3]-paths['measured_414'][:,:,:,3],axis=2).max()))
        for mode,path in paths.items():
            with (patch.object(transfer,'trajectory',return_value=path),
                  patch.object(ref,'blade',return_value=code)):
                raw = ref.simulate(w,g,n,model,steps[n],METHOD)
            with patch.multiple(transfer,TIMES=TIMES,DELAY=DELAY):
                row['profiles'][mode] = transfer.grade(METHOD,raw)
        validate(n,levels,row)
        print(n,'matched',flush=True)
    return rows


def validate(n,levels,row):
    entries = row['profiles']
    check(list(entries)==list(MODES) and np.isfinite(row['max_position_difference_mm']),'missing profile')
    for key,x in controls(n,levels).items():
        check(entries[key]=={k:v for k,v in x.items() if k not in ('disturbed','mm','travel_mm','extra','missing')},
              'failed to reproduce matched control')
    for x in entries.values():
        t = x['end']
        check(414<t<=587 and list(x['frames'])==[str(i) for i in GATES if i<=t]
              and x['exact']==(x['direct']==4 and x['dead']==EXPECTED)
              and x['before']==transfer.earlier.normal(x['frames'],GATES[:-2])
              and x['after']==transfer.earlier.normal(x['frames'],GATES[-2:])
              and (x['alarms'] or t==587 and x['min_kept']>=3 and x['min_deep']>=2 and x['max_slip_mm']<.15),
              'incomplete timing comparison')
        for frame in x['frames'].values():
            check(list(frame)==['left','right','full'] and
                  all(action(z['mm'],z['mad'])==z['action'] for z in frame.values()),'changed span')


def summarize(rows,cfg):
    check(list(rows)==list(cfg['cases']),'missing cases')
    for n,row in rows.items():
        validate(n,cfg['levels'][n],row)
    methods = {}
    for m in MODES:
        seq = [row['profiles'][m] for row in rows.values()]
        methods[m] = dict(passed=sum(map(passed,seq)),alarms=sum(bool(x['alarms']) for x in seq),
            exact=sum(x['exact'] for x in seq),before=sum(x['before'] for x in seq),
            after=sum(x['after'] for x in seq),max_slip_mm=max(x['max_slip_mm'] for x in seq))
    return dict(results=methods,comparisons=len(rows)*len(MODES),controls=2*len(rows),
                max_position_difference_mm=max(row['max_position_difference_mm'] for row in rows.values()),
                authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    steps = read(OUT/'predictions.json')
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and cfg==read(OUT/'start.json')
          and steps==schedule(cfg) and not (OUT/'scores.json').exists(),'unsealed or repeated comparison')
    rows = replay(cfg,steps)
    report = summarize(rows,cfg)
    check(cfg==plan() and read(OUT/'lock.json')==lock(OUT),'changed sources')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(cfg,sys.argv[2])
