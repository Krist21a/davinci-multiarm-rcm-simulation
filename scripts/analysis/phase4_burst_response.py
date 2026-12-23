"""Isolate shutter timing from the live observer, without borrowing permission to move."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_tooth_response as old
from phase4_tooth_response import (ROOT,HOME,DATA,read,sha,emit,check,lock,parent,trial,lab,ref,run,
                                   transfer,TIMES,DELAY,GATES,EXPECTED,action,passed,METHOD)
import run_phase4_optical_bursts_v2 as fresh

ID = 'phase4_burst_response_v1'
OUT = DATA/ID
PIN = 'bd0c5f10c7fc38b4d5cb83624c9e39f9eb6f02d0bd279c77cda3ebc27e7dbed9'
EXTRA = (440,465,485)
ALL = tuple(sorted((*GATES,*EXTRA)))
MODES = ('recorded_schedule','stationary_shutter')


def plan(pin):
    p = HOME/old.ID
    s = read(p/'summary.json')
    check(pin==PIN==sha(p/'summary.json')==sha(old.OUT/'summary.json') and
          s['scores']==sha(p/'scores.json')==sha(old.OUT/'scores.json') and
          s['lock']==sha(p/'lock.json')==sha(old.OUT/'lock.json') and
          lock(old.OUT)==read(p/'lock.json') and sha(fresh.SPEC)==fresh.PIN,'changed controls')
    prev = read(p/'start.json')
    files = [Path(__file__),Path(old.__file__),fresh.SPEC,Path(fresh.task.__file__),
             Path(fresh.task.original.__file__),ROOT/'scripts/task/phase4_reacquire.py']
    inputs = dict(prev['inputs'])
    for f in files:
        check(inputs.setdefault(f.relative_to(ROOT).as_posix(),sha(f))==sha(f),'changed method')
    check(all(sha(ROOT/k)==h for k,h in inputs.items()),'changed source')
    return dict(id=ID,reference=pin,cases=prev['cases'],modes=list(MODES),errors_um=parent.ERR,
                inputs=inputs,original_gates=list(GATES),extra=list(EXTRA),timing=fresh.PIN,
                authority=False,qualification=False,independent_trials=0,
                design='Using only the prior optical plans and original 415-tick histories, reproduce '
                'all 20 previous profiles. Insert one stationary step at 440. Move the last 21 pairs '
                'one tick later. Hold the final endpoint, historical blade, disturbance, duration, '
                'readback deviations and original common grading times fixed. Separately record '
                'three physical widths at 440 and 465, and both 484 and 485. Compare correct edges, '
                'before and after support, contact and combined scores in matched pairs. Forced '
                'counterfactuals only. No live outcomes, no optical approvals or resume authority.')


def proposals():
    raw = read(HOME/old.ID/'scores.json')['plans']
    check(raw==read(old.OUT/'predictions.json'),'changed allocations')
    return {n:r['native'] for n,r in raw.items()}


def predict(pin):
    cfg = plan(pin)
    data = proposals()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',data)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def shift(path,plan):
    """Path[0] is the completed tick 354. Duplicate 439 and drop one terminal hold."""
    check(len(path)==234 and np.array_equal(path[-2],path[-1]),'different physical horizon')
    previous = fresh.task.prescription(plan)
    current = fresh.task.steps(plan)
    check(all(b==a+int(j>=12) and x==y for j,((a,x),(b,y)) in enumerate(zip(previous,current,strict=True))),
          'different protected times')
    k = 439-353
    return np.concatenate([path[:k],path[k-1:-1]])


def simulate(cfg,plans):
    archive = read(HOME/parent.ID/'scores.json')
    model = run.first.reach.constants()[0]
    runtime = lab.LuaRuntime()
    rows = {}
    for n,g in cfg['cases'].items():
        w = lab.Replay(trial.ID+'/'+n,runtime)
        before = lab.Replay(g+'/'+n,runtime)
        check(ref.initial(before,n)==archive[n]['origin'] and parent.prefix(w,before)==archive[n]['error_mm'],
              'different held material')
        blade = ref.blade(before,g,n,model,DELAY)
        row = rows[n] = {}
        for key in parent.ERR:
            schedule = parent.sequence(plans[n],METHOD,key)
            base = parent.trajectory(w,schedule)
            pair = row[key] = {}
            for mode,path in zip(MODES,(base,shift(base,plans[n])),strict=True):
                with (patch.object(transfer,'trajectory',return_value=path),
                      patch.multiple(ref,blade=lambda *args:blade,GATES=ALL)):
                    raw = ref.simulate(w,g,n,model,schedule,METHOD)
                extra = {}
                for item in raw['trace']:
                    if item['tick'] in EXTRA:
                        extra[str(item['tick'])] = item['spans']
                        item['spans'] = None
                with patch.multiple(transfer,TIMES=TIMES,DELAY=DELAY):
                    value = transfer.grade(METHOD,raw)
                pair[mode] = dict(value,travel_mm=np.array(schedule)[:,1:].sum(0).tolist(),extra_frames=extra)
        print(n,'replayed',flush=True)
    return rows


def summarize(rows,plans,archive):
    check(list(rows)==list(plans)==list(trial.SLOTS),'missing trajectory')
    groups = {mode:[] for mode in MODES}
    for n,row in rows.items():
        check(list(row)==list(parent.ERR) and plans[n]==archive['plans'][n]['native'],'different plans')
        for key,pair in row.items():
            ctrl = archive['rows'][n]['native'][key]
            check(list(pair)==list(MODES) and ctrl=={k:v for k,v in pair[MODES[0]].items() if k!='extra_frames'},
                  'unreproduced control')
            for mode,x in pair.items():
                frames = {**x['frames'],**x['extra_frames']}
                check(x['travel_mm']==ctrl['travel_mm'] and sorted(map(int,frames))==[t for t in ALL if t<=x['end']]
                      and x['exact']==(x['direct']==4 and x['dead']==EXPECTED)
                      and x['before']==transfer.earlier.normal(x['frames'],GATES[:-2])
                      and x['after']==transfer.earlier.normal(x['frames'],GATES[-2:])
                      and (x['alarms'] or x['end']==587 and x['min_kept']>=3 and
                           x['min_deep']>=2 and x['max_slip_mm']<.15),'invalid response')
                for frame in frames.values():
                    check(list(frame)==['left','right','full'] and all(
                        np.isfinite([v['mm'],v['mad']]).all() and action(v['mm'],v['mad'])==v['action']
                        for v in frame.values()),'different span')
                groups[mode].append((key,x,frames))
    results = {}
    for mode,seq in groups.items():
        results[mode] = dict(nominal=sum(passed(x) for k,x,_ in seq if k=='nominal'),
            corners=sum(passed(x) for k,x,_ in seq if k!='nominal'),
            exact=sum(x['exact'] for _,x,_ in seq),alarms=sum(bool(x['alarms']) for _,x,_ in seq),
            before=sum(x['before'] for _,x,_ in seq),after=sum(x['after'] for _,x,_ in seq),
            final_pair=sum(transfer.earlier.normal(f,(484,485)) for _,x,f in seq),
            max_slip_mm=max(x['max_slip_mm'] for _,x,_ in seq))
    pairs = [(passed(p[MODES[0]]),passed(p[MODES[1]])) for row in rows.values() for p in row.values()]
    return dict(results=results,won=pairs.count((False,True)),lost=pairs.count((True,False)),
                tied=sum(a==b for a,b in pairs),authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg,data = plan(PIN),proposals()
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and cfg==read(OUT/'start.json')
              and data==read(OUT/'predictions.json') and not (OUT/'scores.json').exists(),'unsealed comparison')
    verify()
    rows = simulate(cfg,data)
    result = summarize(rows,data,read(HOME/old.ID/'scores.json'))
    check(cfg==plan(PIN),'different controls')
    verify()
    emit(OUT/'scores.json',dict(plans=data,rows=rows))
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply archive or prediction seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
