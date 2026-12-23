"""Compare the time of the second exposure at equal total bilateral travel in native PBD."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_equal_tail as allocate
import phase4_burst_response as old
from phase4_burst_response import (ROOT,HOME,DATA,read,sha,emit,check,lock,parent,trial,lab,ref,run,
                                   transfer,TIMES,DELAY,GATES,EXPECTED,action,passed,METHOD,EXTRA,ALL)

ID = 'phase4_equal_tail_v1'
OUT = DATA/ID
PIN = '51f3882ec490f0369e672654ec7d7af0c1464b4c89e5bd0ae1797910008dab5e'
LIVE = '9e1a8d7329419bd0f647de7d0c675303276b7c2d7e89c0c0af94236dae789a03'
MODES = ('prior','equal_tail')


def plan(pin):
    p = HOME/old.ID
    s = read(p/'summary.json')
    ctrl = HOME/old.fresh.ID/'audit'
    check(pin==PIN==sha(p/'summary.json')==sha(old.OUT/'summary.json') and
          s['scores']==sha(p/'scores.json')==sha(old.OUT/'scores.json') and
          s['lock']==sha(old.OUT/'lock.json') and lock(old.OUT)==read(old.OUT/'lock.json') and
          LIVE==sha(ctrl/'summary.json') and read(ctrl/'summary.json')['scores']==sha(ctrl/'scores.json'),
          'unverified comparison')
    cfg = read(p/'start.json')
    paths = [Path(__file__),Path(allocate.__file__),Path(old.__file__)]
    inputs = dict(cfg['inputs'])
    inputs.update({f.relative_to(ROOT).as_posix():sha(f) for f in paths})
    check(all(sha(ROOT/k)==h for k,h in inputs.items()),'changed physical replay')
    return dict(id=ID,source=pin,live=LIVE,modes=list(MODES),cases=cfg['cases'],errors_um=parent.ERR,
                inputs=inputs,authority=False,qualification=False,independent_trials=0,
                design='Compare unchanged optical totals with a symmetric final reserve given by '
                'the remaining 1.5 minus two 0.6 mm grants. Keep all 33 timings and first 12 pairs. '
                'No altered solver, grip, disturbance, blade or endpoint. Record the smallest of '
                'the three physical contractions at 465 separately. Reproduce all controls. '
                'Proceed to new guarded simulation only with no nominal regression in any slot, '
                'no extra or missed cuts, no new alarm, no fewer combined passes across corners '
                'and a higher worst nominal residual contraction before the final request. '
                'No image after changing movement can be borrowed from the earlier trajectories.')


def proposals():
    ctrl = read(HOME/old.ID/'scores.json')['plans']
    live = read(HOME/old.fresh.ID/'audit/scores.json')
    out = {}
    for n,x in ctrl.items():
        check(live[n]['verified'] and x==live[n]['observation']['allocation']['estimate'],'different optical start')
        out[n] = dict(plan=x,steps=[[t,list(v)] for t,v in allocate.steps(x)])
    return out


def predict(pin):
    cfg,raw = plan(pin),proposals()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def paired_paths(w,p,key):
    first = parent.sequence(p,METHOD,key)
    target = old.shift(parent.trajectory(w,first),p)
    new = target.copy()
    ticks = allocate.steps(p)
    # Start with the exact same first 12 recorded actions. Apply the same
    # readback deviation over the final nine increments in the original units.
    current = target[440-354].copy()
    for i,(tick,delta) in enumerate(ticks[12:],12):
        step = np.asarray(delta)*1000.
        if i>=24:
            step += np.asarray(parent.ERR[key])/9000.
        check((step>0.).all() and (step<=.05+1.e-12).all(),'unsupported increment')
        current[:,:,3] += np.outer([-step[0],step[1]],w.u)*.001
        new[tick-353:] = current
    check(np.array_equal(new[:440-353],target[:440-353]) and
          np.allclose(new[483-354:],target[483-354:],rtol=0.,atol=1.e-14),'different boundary pose')
    return first,(target,new)


def simulate(cfg,raw):
    archive = read(HOME/parent.ID/'scores.json')
    model = run.first.reach.constants()[0]
    runtime = lab.LuaRuntime()
    rows = {}
    for n,g in cfg['cases'].items():
        w = lab.Replay(trial.ID+'/'+n,runtime)
        before = lab.Replay(g+'/'+n,runtime)
        check(ref.initial(before,n)==archive[n]['origin'] and parent.prefix(w,before)==archive[n]['error_mm'],
              'different origin')
        blade = ref.blade(before,g,n,model,DELAY)
        row = rows[n] = {}
        for key in parent.ERR:
            schedule,paths = paired_paths(w,raw[n]['plan'],key)
            pair = row[key] = {}
            for mode,path in zip(MODES,paths,strict=True):
                with (patch.object(transfer,'trajectory',return_value=path),
                      patch.multiple(ref,blade=lambda *args:blade,GATES=ALL)):
                    result = ref.simulate(w,g,n,model,schedule,METHOD)
                extra = {}
                for item in result['trace']:
                    if item['tick'] in EXTRA:
                        extra[str(item['tick'])] = item['spans']
                        item['spans'] = None
                with patch.multiple(transfer,TIMES=TIMES,DELAY=DELAY):
                    value = transfer.grade(METHOD,result)
                pair[mode] = dict(value,travel_mm=np.array(schedule)[:,1:].sum(0).tolist(),extra_frames=extra)
        print(n,'replayed',flush=True)
    return rows


def summarize(raw,rows,source):
    check(list(rows)==list(raw)==list(trial.SLOTS),'missing trajectories')
    results = {}
    for mode in MODES:
        items,nominal = [],[]
        for n,row in rows.items():
            p = raw[n]['plan']
            check(p==source['plans'][n] and raw[n]['steps']==[[t,list(v)] for t,v in allocate.steps(p)]
                  and list(row)==list(parent.ERR),'unmatched prescription')
            for key,pair in row.items():
                a = source['rows'][n][key]['stationary_shutter']
                z = pair[mode]
                check(list(pair)==list(MODES) and pair['prior']==a and z['travel_mm']==a['travel_mm']
                      and z['extra_frames']['440']==a['extra_frames']['440']
                      and z['exact']==(z['direct']==4 and z['dead']==EXPECTED)
                      and z['before']==transfer.earlier.normal(z['frames'],GATES[:-2])
                      and z['after']==transfer.earlier.normal(z['frames'],GATES[-2:]),'different grade')
                frames = {**z['frames'],**z['extra_frames']}
                check(sorted(map(int,frames))==[t for t in ALL if t<=z['end']] and all(
                    action(v['mm'],v['mad'])==v['action'] for f in frames.values() for v in f.values()),
                    'invalid material frame')
                items.append(z)
                if key=='nominal':
                    nominal.append(z)
        m = [min(v['mm'] for v in x['extra_frames']['465'].values())
             if '465' in x['extra_frames'] else None for x in nominal]
        results[mode] = dict(nominal=[passed(x) for x in nominal],min_465_mm=m,
                joint=sum(map(passed,items)),exact=sum(x['exact'] for x in items),
                alarms=sum(bool(x['alarms']) for x in items),max_slip_mm=max(x['max_slip_mm'] for x in items))
    a,b = results.values()
    screen = (not b['alarms'] and b['exact']==len(trial.SLOTS)*len(parent.ERR) and b['joint']>=a['joint']
              and all(not x or y for x,y in zip(a['nominal'],b['nominal'],strict=True))
              and min(b['min_465_mm'])>min(a['min_465_mm']))
    return dict(results=results,screen=screen,authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg,raw = plan(PIN),proposals()
    def verify():
        check(pin==sha(OUT/'lock.json') and cfg==read(OUT/'start.json') and
              lock(OUT)==read(OUT/'lock.json') and raw==read(OUT/'predictions.json') and
              not (OUT/'scores.json').exists(),'unsealed or repeated')
    verify()
    rows = simulate(cfg,raw)
    result = summarize(raw,rows,read(HOME/old.ID/'scores.json'))
    check(cfg==plan(PIN),'changed sources')
    verify()
    emit(OUT/'scores.json',dict(plans=raw,rows=rows))
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply reference or prescription seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
