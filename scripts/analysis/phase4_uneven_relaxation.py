"""Fixed, unequal two-hand slack on a native replay with a separately recorded third cutter pose."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_reserve_crossed as ref
from phase4_reserve_crossed import (ROOT,HOME,DATA,read,sha,emit,check,lock,lab,transfer,run,
                                    GATES,TIMES,DELAY,EXPECTED)

ID = 'phase4_uneven_relaxation_v1'
OUT = DATA/ID
PARENT = 'phase4_warning_response_v1'
PINS = {PARENT:'d54429928e8cdba6cbea4f2a8dbe9a43fc30430ef900de94bba1199005ff3045',
        ref.ID:'33b65603023d361ee27e9e4c8cad1b6bfeba1c64f625610dff7a81c4dda73056'}
LEVELS = {'left_300':[1500,1200],'right_300':[1200,1500],
          'left_500':[1500,1000],'right_500':[1000,1500]}
MODES = ('equal','reserve','independent')


def plan():
    for group,pin in PINS.items():
        p = HOME/group
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==pin==sha(DATA/group/'summary.json')
              and s['scores']==sha(p/'scores.json')==sha(DATA/group/'scores.json')
              and s['lock']==sha(p/'lock.json')==sha(DATA/group/'lock.json')
              and lock(DATA/group)==read(p/'lock.json'),'changed parent')
    cfg = ref.plan()
    check(cfg==read(HOME/ref.ID/'start.json'),'different nominal blade references')
    return dict(id=ID,pins=PINS,inputs={**cfg['inputs'],Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))},
                cases=cfg['cases'],schedule=cfg['schedule'],gates=list(GATES),levels_um=LEVELS,modes=list(MODES),
                physical=lab.PHYSICS,qualification=False,authority=False,independent_trials=0,
                design='Fixed mechanics comparison only. After the second park impose 1.5 mm inward '
                'on one arm and 1.2 or 1.0 mm inward on the other. Mirror both patterns. Keep the '
                '63 original two-tick transactions, at most 0.05 mm per step, at most 1.50 mm each '
                'way per hand, with the same total correction and a 0.10 mm net deficit. Compare '
                'equal travel, half before reserving 0.10 mm on the right, and a fixture matched '
                'allocation before the identical right reserve. Prescribe every path in advance. '
                'No actuator sees the disturbance, physical state or fixture. Compare the four '
                'unchanged nominal strokes and four original symmetric controls to archived records. '
                'Apply the previously recorded blade on each evolved state as a diagnostic only, '
                'including failed width checks. Censor at first native contact alarm. Require normal '
                'three spans at eight pre- and two post-closure gates plus exact damage. Consider '
                'collecting additional optics only for a matched pattern that passes all positions '
                'on both orientations and improves on both baselines without a loss. No motion '
                'permission or inference that visual sensing can identify the imposed imbalance.')


def moves(schedule,levels,mode):
    check(list(levels) in LEVELS.values() and mode in MODES and len(schedule)==63,'unknown design')
    x = np.array(levels,float)
    mean = np.mean(x)
    restore = x if mode=='independent' else np.full(2,mean)
    reserve = np.array([50.,50.] if mode=='equal' else [0.,100.])
    seq = []
    for i,(tick,amount) in enumerate(schedule):
        change = (x if i<30 else restore)*amount/1500.
        if i>=54:
            change -= reserve*1.e-6/9
        check(np.max(abs(change))<=.00005+1.e-15 and (np.all(change<0.) if i<30 else np.all(change>0.)),
              'excessive step or sign reversal')
        seq.append([tick,*change.tolist()])
    mm = np.array(seq)[:,1:]*1.e6
    check(np.allclose(mm[:30].sum(0),-x,atol=1.e-8,rtol=0.) and
          np.allclose(mm[30:].sum(0),restore-reserve,atol=1.e-8,rtol=0.) and
          abs(mm.sum()+100.)<1.e-8 and np.max(mm[30:].sum(0))<=1500.+1.e-8,
          'different travel')
    return seq


def poses(start,u,schedule,mode):
    check(np.shape(start)==(2,3,4) and abs(u@u-1.)<1.e-7 and mode in MODES,'wrong pose')
    offsets = np.zeros((587-ref.ORIGIN,2))
    prev = ref.ORIGIN
    for t,a,b in schedule:
        check(prev<=t<=480,'invalid transaction clock')
        offsets[t-ref.ORIGIN:] += (a,b)
        prev = t+2
    path = np.broadcast_to(start,(len(offsets),2,3,4)).copy()
    path[:,:,:,3] += offsets[:,:,None]*np.outer([-1.,1.],u)
    return path


def predict(cfg):
    paths = {k:{m:moves(cfg['schedule'],x,m) for m in MODES} for k,x in LEVELS.items()}
    check(plan()==cfg,'changed controls')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',paths)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def replay(cfg,paths):
    model = run.first.reach.constants()[0]
    runtime = lab.LuaRuntime()
    baseline = read(HOME/ref.ID/'scores.json')
    rows = {}
    for n,g in cfg['cases'].items():
        w = lab.Replay(g+'/'+n,runtime)
        origin = ref.initial(w,n)
        check(origin==baseline[n]['origin'],'changed initial state')
        for mode in ('reference','right'):
            raw = ref.simulate(w,g,n,model,cfg['schedule'],mode)
            with patch.multiple(transfer,TIMES=TIMES,DELAY=DELAY):
                check(transfer.grade(mode,raw)==baseline[n]['profiles'][mode],'different reference trajectory')
        row = rows[n] = dict(origin=origin,profiles={})
        for key,levels in LEVELS.items():
            group = row['profiles'][key] = {}
            for mode in MODES:
                path = paths[key][mode]
                check(path==moves(cfg['schedule'],levels,mode),'changed sealed schedule')
                with patch.object(transfer,'trajectory',poses),patch.object(ref,'GATES',(414,*GATES)):
                    raw = ref.simulate(w,g,n,model,path,mode)
                at = None
                for x in raw['trace']:
                    if x['tick']==414:
                        at,x['spans'] = x['spans'],None
                with patch.multiple(transfer,TIMES=TIMES,DELAY=DELAY):
                    group[mode] = dict(transfer.grade(mode,raw),disturbed=at)
                check(at==group['equal']['disturbed'],'different perturbation')
            print(n,key,flush=True)
    return rows


def passed(v):
    return bool(not v['alarms'] and v['exact'] and v['before'] and v['after'])


def summarize(rows,cfg):
    check(list(rows)==list(cfg['cases']) and cfg['levels_um']==LEVELS,'missing cases')
    for r in rows.values():
        check(list(r['profiles'])==list(LEVELS),'missing perturbation')
        for group in r['profiles'].values():
            check(list(group)==list(MODES),'missing method')
            for v in group.values():
                check(v['disturbed']==group['equal']['disturbed'] and (v['disturbed'] is not None)==(v['end']>=414)
                      and v['exact']==(v['direct']==4 and v['dead']==EXPECTED)
                      and v['before']==transfer.earlier.normal(v['frames'],GATES[:-2])
                      and v['after']==transfer.earlier.normal(v['frames'],GATES[-2:])
                      and (v['alarms'] or v['end']==587 and v['min_kept']>=3 and
                           v['min_deep']>=2 and v['max_slip_mm']<.15),'unverified comparison')
    results = {}
    for m in MODES:
        cases = [r['profiles'][k][m] for r in rows.values() for k in LEVELS]
        results[m] = dict(passed=sum(map(passed,cases)),alarms=sum(bool(v['alarms']) for v in cases),
            before=sum(v['before'] for v in cases),after=sum(v['after'] for v in cases),
            exact=sum(v['exact'] for v in cases),max_slip_mm=max(v['max_slip_mm'] for v in cases),
            by_level={k:sum(passed(r['profiles'][k][m]) for r in rows.values()) for k in LEVELS})
    screen = []
    for gap in (300,500):
        keys = [k for k in LEVELS if k.endswith(str(gap))]
        totals = [sum(results[m]['by_level'][k] for k in keys) for m in MODES]
        if totals[2]==2*len(rows)>max(totals[:2]):
            screen.append(gap)
    return dict(results=results,comparisons=len(rows)*len(MODES)*len(LEVELS),controls=2*len(rows),
                origins=len({q['origin'] for q in rows.values()}),optical_screen_um=screen,
                authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed or repeated')
    rows = replay(cfg,read(OUT/'predictions.json'))
    result = summarize(rows,cfg)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(cfg,sys.argv[2])
