"""Freeze an optical split forecast, then cross all options against the same native physical replay."""
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_optical_split as reader
import phase4_reserve_crossed as control
import run_phase4_stationary_resume_v1 as parent
from phase4_reserve_crossed import (HOME,ROOT,DATA,sha,read,emit,check,lock,lab,run,transfer,TIMES,DELAY)

ID = 'phase4_optical_split_v1'
OUT = DATA/ID
PINS = dict(dual='385c0b4cf78fba9a7730a358c916a19e2b7d4d193a29c31977f46dc266e0dedf',
            recovery='8242c6f91b81fab691606a59864964fe37a0d293f180f27bd54e4493cbf73b81')
BASE = '33b65603023d361ee27e9e4c8cad1b6bfeba1c64f625610dff7a81c4dda73056'
SHOT = 'recovery_2'
CORNERS = [(0,0),*product((-10,10),repeat=2)]


def profiles():
    return {f'{k}_{a}_{b}':[round(1000*x)-300+a,round(1000*y)-300+b]
            for k,(x,y) in reader.SPLITS.items() for a,b in CORNERS}


def plan():
    for k,pin in PINS.items():
        p = parent.OUT/k
        q = HOME/parent.ID/k
        check(sha(p/'summary.json')==sha(q/'summary.json')==pin and
              read(q/'summary.json')['lock']==sha(p/'lock.json')==sha(q/'lock.json') and
              lock(p)==read(p/'lock.json'),'different optical source')
    check(sha(control.OUT/'summary.json')==sha(HOME/control.ID/'summary.json')==BASE and
          read(control.OUT/'summary.json')['lock']==sha(control.OUT/'lock.json') and
          read(control.OUT/'lock.json')==lock(control.OUT),'changed controls')
    sources = [Path(__file__),*(Path(m.__file__) for m in (reader,control,transfer,lab,parent))]
    return dict(id=ID,parent=parent.ID,optical=PINS,prior=BASE,slots=list(run.SLOTS),modes=profiles(),
                inputs={f.relative_to(ROOT).as_posix():sha(f) for f in sources},
                authority=False,qualification=False,independent_trials=0,
                design='Retrospective after viewing the original measurements. Shadow only. At the '
                'same pre-movement exposure retain all primary vetoes. Compare three allocations '
                'of an unchanged 0.50 mm total. Minimize worst residual assuming unit response '
                'of left width to left movement and of whole width to total movement. No inferred '
                'right width. Preserve conflicts and ties as no selection. Seal choices before '
                'native replay on four matched nominal cuts. Compare every allocation at nominal '
                'and all four signed readback corners. Include unauthorized slots in the fixed '
                'mechanics table only. Require correct contacts, all ten span gates, exact damage '
                'and no loss relative to right reserve on the common eligible slots before use. '
                'No new camera, motion authorization or extrapolation to a fourth cut.')


def predict(cfg):
    local = read(parent.OUT/'recovery/predictions.json')
    paired = read(parent.OUT/'dual/predictions.json')
    check(list(local)==list(paired)==cfg['slots'],'missing optical slot')
    rows = {}
    for n in cfg['slots']:
        here = local[n]['support'][SHOT]['reply']['current']
        pair = paired[n][SHOT]
        view = pair['view']
        check(view['images'][-2]==here['transverse']['ids'][1] and not view['authority'] and
              pair['wide']=='split_wide_3','unpaired request')
        global_mm = {k:view['measurements'][k]['mm'] for k in reader.SOURCES}
        result = reader.forecast(here,pair['accepted'],global_mm)
        rows[n] = dict(images=view['images'][-2:],paired=pair['accepted'],mode=here['mode'],
                       measurement=here['measurement'],global_mm=global_mm,forecast=result)
    check(cfg==plan(),'changed forecast')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def simulate(cfg,rows):
    p = control.OUT
    old = read(p/'scores.json')
    design = control.plan()
    check(read(p/'start.json')==design and sha(p/'scores.json')==read(p/'summary.json')['scores']
          and read(parent.OUT/'recovery/summary.json')['physical']==sha(parent.OUT/'lock.json'),
          'different physical record')
    runtime = lab.LuaRuntime()
    model = run.first.reach.constants()[0]
    for n,g in design['cases'].items():
        record = control.evidence(parent.ID,n,'run.json')
        d = read(record)
        a = rows[n]
        shot = d[SHOT]
        check(shot['steps']==464 and [shot['digest'],d['split_wide_3']['digest']]==a['images']
              and a['paired']==shot['consumed'] and (not a['paired'] or
              shot['decision']['transition']=='RECOVER_TENSION'
              and abs(shot['decision']['requested_m']-.0003)<1.e-12),'different live request')
        w = lab.Replay(g+'/'+n,runtime)
        origin = control.initial(w,n)
        with np.load(control.evidence(parent.ID,n,'support.npz'),allow_pickle=False) as f:
            check(np.array_equal(f['nodes'][:353],w.x[:353]) and np.array_equal(f['tcp'][:353],w.tcp[:353]),
                  'different two-cut origin')
        check(origin==old[n]['origin'],'wrong physical comparison')
        a.update(origin=origin,profiles={})
        with patch.object(transfer,'MODES',cfg['modes']):
            for k in cfg['modes']:
                trace = control.simulate(w,g,n,model,design['schedule'],k)
                with patch.multiple(transfer,TIMES=TIMES,DELAY=DELAY):
                    result = transfer.grade(k,trace)
                if k.startswith('right_'):
                    key = 'right' if k=='right_0_0' else 'corner_'+k[len('right_'):]
                    check(result==old[n]['profiles'][key],'unmatched right reserve')
                a['profiles'][k] = result
        print(n,len(a['profiles']),flush=True)


def passed(x):
    return bool(not x['alarms'] and x['exact'] and x['before'] and x['after'])


def summarize(rows):
    check(list(rows)==list(run.SLOTS),'missing slot')
    selected = {}
    for n,x in rows.items():
        y = reader.forecast(dict(mode=x['mode'],measurement=x['measurement']),x['paired'],x['global_mm'])
        check(y==x['forecast'] and list(x['profiles'])==list(profiles()),'different forecast or profile')
        if y and y['choice']:
            selected[n] = y['choice']
    def counts(choices):
        group = {n:[rows[n]['profiles'][f'{k}_{a}_{b}'] for a,b in CORNERS] for n,k in choices.items()}
        return dict(n=len(group),origins=len({rows[n]['origin'] for n in group}),
                    nominal=sum(passed(v[0]) for v in group.values()),
                    corners=sum(passed(r) for v in group.values() for r in v[1:]),
                    robust=sum(all(map(passed,v)) for v in group.values()),
                    alarms=sum(bool(r['alarms']) for v in group.values() for r in v),
                    wrong_cut=sum(not r['exact'] for v in group.values() for r in v))
    fixed = {k:counts(dict.fromkeys(rows,k)) for k in reader.SPLITS}
    same = {k:counts(dict.fromkeys(selected,k)) for k in reader.SPLITS}
    losses = [[n,a,b] for n,k in selected.items() for a,b in CORNERS
              if passed(rows[n]['profiles'][f'right_{a}_{b}']) and
              not passed(rows[n]['profiles'][f'{k}_{a}_{b}'])]
    return dict(fixed=fixed,common=same,adaptive=counts(selected),selected=selected,losses=losses,
                profiles=len(rows)*len(profiles()),authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and read(OUT/'lock.json')==lock(OUT)
          and not (OUT/'scores.json').exists(),'unsealed forecast')
    rows = read(OUT/'predictions.json')
    simulate(cfg,rows)
    summary = summarize(rows)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed experiment')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(cfg,sys.argv[2])
