"""Isolate the effect of each displacement estimate. No optical or control application."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_uneven_response_audit as parent
from phase4_uneven_response_audit import (ROOT,HOME,DATA,read,sha,emit,check,lock,lab,ref,trial,run,
                                          transfer,TIMES,DELAY,EXPECTED,passed,GATES,action)

ID = 'phase4_uneven_attribution_v1'
OUT = DATA/ID
PIN = '751116d9a4cc7c228eecae7a3834e4b0dd131900f6949fba78cfc3c8ed1c7995'
MODES = ('visual','left','right','both')
METHOD = 'independent'


def plan():
    p = HOME/parent.ID
    s = read(p/'summary.json')
    cfg = parent.plan()
    source = read(parent.OUT/'predictions.json')
    physical,screen,digest = parent.verified(source)
    check(sha(p/'summary.json')==PIN==sha(parent.OUT/'summary.json') and
          sha(p/'scores.json')==s['scores']==sha(parent.OUT/'scores.json') and
          sha(p/'lock.json')==s['lock']==sha(parent.OUT/'lock.json') and
          lock(parent.OUT)==read(p/'lock.json') and read(p/'start.json')==cfg and
          screen['passed'] and digest==s['screen'] and source==parent.proposals(cfg) and
          s['results'][METHOD]['nominal']==2,'unmatched optical responses')
    paths = [Path(__file__),Path(parent.__file__)]
    return dict(id=ID,parent=PIN,inputs={**cfg['inputs'],**{x.relative_to(ROOT).as_posix():sha(x) for x in paths}},
                cases=cfg['cases'],levels_um=read(trial.SPEC)['levels_um'],modes=list(MODES),
                authority=False,qualification=False,independent_trials=0,
                design='Post hoc mechanism study after observing three extra edges in a recorded-pose '
                'counterfactual. Cross visual estimate versus the registered nominal fixture amplitude '
                'for each side, preserving both 415-step measured histories and the full prescription '
                'including the original 0.10 mm right reserve, schedule, solver, grips and blade. '
                'Use all four slots and nominal readback only. Reproduce each archived visual profile '
                'before interpreting the three replacements. No controller sees the levels, no new '
                'images, no modification of a stopped trial. Treat exact edges and contact and span '
                'checks separately. Corrections here change both allocation and total displacement.')


def substitute(mm,levels,mode):
    check(mode in MODES and levels in ([1000,1500],[1500,1000]) and len(mm)==2 and
          all(.55<x<=1.5 for x in mm),'different intervention')
    a,b = [v/1000. if mode in (side,'both') else d
           for side,v,d in zip(('left','right'),levels,mm,strict=True)]
    return dict(mm=[a,b],moves={METHOD:[a,b-.1]},authority=False)


def profiles(cfg):
    raw = read(parent.OUT/'predictions.json')['rows']
    return {n:{m:substitute(raw[n]['plan']['mm'],cfg['levels_um'][n],m) for m in MODES}
            for n in cfg['cases']}


def predict(cfg):
    data = profiles(cfg)
    check(cfg==plan(),'changed comparisons')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',data)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def replay(cfg,data):
    model = run.first.reach.constants()[0]
    runtime = lab.LuaRuntime()
    archive = read(HOME/parent.ID/'scores.json')
    rows = {}
    for n,g in cfg['cases'].items():
        w = lab.Replay(trial.ID+'/'+n,runtime)
        control = lab.Replay(g+'/'+n,runtime)
        check(ref.initial(control,n)==archive[n]['origin'] and parent.prefix(w,control)==archive[n]['error_mm'],
              'changed material history')
        code = ref.blade(control,g,n,model,DELAY)
        row = rows[n] = {}
        for mode,p in data[n].items():
            steps = parent.sequence(p,METHOD,'nominal')
            path = parent.trajectory(w,steps)
            check(np.array_equal(path[:62],w.tcp[353:]),'changed prehistory')
            with (patch.object(transfer,'trajectory',return_value=path),
                  patch.object(ref,'blade',return_value=code)):
                raw = ref.simulate(w,g,n,model,steps,METHOD)
            with patch.multiple(transfer,TIMES=TIMES,DELAY=DELAY):
                result = dict(transfer.grade(METHOD,raw),travel_mm=np.array(steps)[:,1:].sum(0).tolist())
            if mode=='visual':
                check(result==archive[n]['profiles'][METHOD]['nominal'],'different visual control')
            row[mode] = dict(result,mm=p['mm'],extra=[x for x in result['dead'] if x not in EXPECTED],
                             missing=[x for x in EXPECTED if x not in result['dead']])
        print(n,'verified',flush=True)
    return rows


def summarize(rows,cfg,archive):
    check(list(rows)==list(cfg['cases']),'missing slots')
    for n,group in rows.items():
        check(list(group)==list(MODES),'missing method')
        for mode,x in group.items():
            p = substitute(archive[n]['plan']['mm'],cfg['levels_um'][n],mode)
            t = x['end']
            check(x['mm']==p['mm'] and 415<t<=587 and list(x['frames'])==[str(i) for i in GATES if i<=t]
                  and x['travel_mm']==np.array(parent.sequence(p,METHOD,'nominal'))[:,1:].sum(0).tolist()
                  and x['exact']==(x['direct']==4 and x['dead']==EXPECTED)
                  and x['extra']==[a for a in x['dead'] if a not in EXPECTED]
                  and x['missing']==[a for a in EXPECTED if a not in x['dead']]
                  and x['before']==transfer.earlier.normal(x['frames'],GATES[:-2])
                  and x['after']==transfer.earlier.normal(x['frames'],GATES[-2:])
                  and (x['alarms'] or t==587 and x['min_kept']>=3 and x['min_deep']>=2 and x['max_slip_mm']<.15),
                  'inconsistent mechanism')
            for frame in x['frames'].values():
                check(list(frame)==['left','right','full'] and
                      all(action(z['mm'],z['mad'])==z['action'] for z in frame.values()),'changed span')
            if mode=='visual':
                check({k:v for k,v in x.items() if k not in ('mm','extra','missing')}==
                      archive[n]['profiles'][METHOD]['nominal'],'different baseline')
    methods = {}
    for m in MODES:
        seq = [row[m] for row in rows.values()]
        methods[m] = dict(passed=sum(map(passed,seq)),alarms=sum(bool(x['alarms']) for x in seq),
            before=sum(x['before'] for x in seq),exact=sum(x['exact'] for x in seq),
            after=sum(x['after'] for x in seq),extra=sum(len(x['extra']) for x in seq),
            max_slip_mm=max(x['max_slip_mm'] for x in seq))
    return dict(results=methods,comparisons=len(rows)*len(MODES),
                distinct_paths=len({(archive[n]['state'],*x['travel_mm']) for n,d in rows.items() for x in d.values()}),
                authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    data = read(OUT/'predictions.json')
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json') and cfg==read(OUT/'start.json')
          and data==profiles(cfg) and not (OUT/'scores.json').exists(),'unsealed attribution')
    rows = replay(cfg,data)
    report = summarize(rows,cfg,read(HOME/parent.ID/'scores.json'))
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
