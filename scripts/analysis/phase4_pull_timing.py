"""Separate request timing from final grip position on four recorded two-cut states."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_pull_forecast as forecast
import phase4_optical_split_audit as split
from phase4_optical_split_audit import (HOME,ROOT,DATA,sha,read,emit,check,lock,lab,run,transfer,
                                        control,TIMES,DELAY,CORNERS,passed)
import run_phase4_passive_resume_v1 as parent

ID = 'phase4_pull_timing_v1'
OUT = DATA/ID
PINS = dict(dual='323b6fcc2f2ccee0c6c8858e2a951eb9587d173fc918fba505973d039cfe1599',
            recovery='ee37c31b91e1ae06ba875566682b9d144e1f3e5756302207ae8e0845a497c338')
MODES = ['right',*['corner_'+str(a)+'_'+str(b) for a,b in CORNERS[1:]]]


def plan():
    for k,pin in PINS.items():
        p,q = parent.OUT/k,HOME/parent.ID/k
        check(sha(p/'summary.json')==sha(q/'summary.json')==pin and
              read(q/'summary.json')['lock']==sha(p/'lock.json')==sha(q/'lock.json')
              and lock(p)==read(p/'lock.json'),'unsealed paired source')
    p = HOME/control.ID
    check(sha(p/'summary.json')==split.BASE==sha(control.OUT/'summary.json') and
          read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(control.OUT/'scores.json')
          and sha(p/'start.json')==sha(control.OUT/'start.json'),'different crossed controls')
    paths = [Path(__file__),*(Path(m.__file__) for m in (parent,forecast,control,split,transfer,lab)),
             p/'summary.json',p/'start.json',p/'scores.json',ROOT/'scripts/learn/s2b_m6a_policy.py']
    return dict(id=ID,parent=parent.ID,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        pins=PINS,slots=list(run.SLOTS),delays=list(forecast.DELAYS),modes=MODES,
        authority=False,qualification=False,independent_trials=0,
        design='Retrospective simulation only after seeing the failures. Use only matched, permitted '
        'optical observations before the second request. Predict remaining local displacement after '
        'the second request from paired visible rows, using unit response and measured first response. '
        'Freeze both forecasts before scoring. Cross four second/third partitions at fixed last pose, '
        'waypoint count and clock, with nominal and four signed 10 micron readback errors. '
        'Include all four original states and previously recorded nominal blade poses from separate '
        'trials. Never execute a new command or grant a request from these hypotheses. Grade the '
        'left and full widths at the intervening observation, contact history, three widths at all '
        'ten later gates and exact third damage. Reproduce all twenty prior controls. Retain a timing '
        'candidate only if all nominal paths pass, no new joint losses, no alarms, no new damage errors '
        'and both forecasts and actual material support the complete pending request on all starts. '
        'Report failures and duplicate origins. No conclusions on new camera visibility or release.')


def timing(schedule,um):
    check(um in forecast.DELAYS and len(schedule)==63 and
          [t for t,d in schedule[42:]]==[*range(439,463,2),*range(464,482,2)]
          and all(abs(d-amount)<1.e-15 for (_,d),amount in
                  zip(schedule[42:],[.00005]*12+[.0003/9]*9,strict=True)),'wrong baseline request')
    if not um:
        return [v.copy() for v in schedule]
    path = schedule[:42]+[[t,(600-um)*1.e-6/12 if t<464 else (300+um)*1.e-6/9] for t,_ in schedule[42:]]
    check(all(0.<s<=.00005+1.e-15 for _,s in path[42:]) and
          abs(sum(v for _,v in path[42:])-.0009)<1.e-14,'unbudgeted travel')
    return path


def pair(local,wide,i):
    key = 'recovery_'+str(i)
    a,b = local['support'][key]['reply']['current'],wide[key]
    x = a['transverse']
    u = x['result']
    y = b['view']
    check(y['images'][-2]==x['ids'][1] and not y['authority'] and b['wide']=='split_wide_'+str(i+1)
          and a['mode']=='transverse' and a['measurement']==u['guarded']==u['corner'],'different optical source')
    return dict(images=y['images'][-2:],mode=a['mode'],paired=b['accepted'],
                baseline=a['baseline']['measurement']['action'],wide=y['uncertainty']['labels']['combined'],
                jaw=u['jaw']['valid'],corner=u['corner'],chord=u['chord'])


def predict(cfg):
    local,wide = [read(parent.OUT/k/'predictions.json') for k in ('recovery','dual')]
    check(list(local)==list(wide)==cfg['slots'],'missing history')
    rows = {}
    for n in cfg['slots']:
        shots = [pair(local[n],wide[n],i) for i in range(2)]
        rows[n] = dict(shots=shots,forecast=forecast.predict(shots))
    check(cfg==plan(),'changed optical data')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def mechanics(rows,cfg):
    design = control.plan()
    check(design==read(control.OUT/'start.json'),'different matched blade poses')
    original = read(HOME/control.ID/'scores.json')
    model = run.first.reach.constants()[0]
    runtime = lab.LuaRuntime()
    for n,g in design['cases'].items():
        r = rows[n]
        d = read(control.evidence(parent.ID,n,'run.json'))
        for i,t in enumerate((414,439)):
            shot = d['recovery_'+str(i)]
            check(shot['steps']==t and shot['consumed'] and shot['decision']['transition']=='RECOVER_TENSION'
                  and abs(shot['decision']['requested_m']-.0006)<1.e-12 and
                  r['shots'][i]['images']==[shot['digest'],d['split_wide_'+str(i+1)]['digest']],
                  'unconfirmed earlier request')
        w = lab.Replay(g+'/'+n,runtime)
        origin = control.initial(w,n)
        with np.load(control.evidence(parent.ID,n,'support.npz'),allow_pickle=False) as f:
            check(np.array_equal(f['nodes'][:353],w.x[:353]) and np.array_equal(f['tcp'][:353],w.tcp[:353])
                  and origin==original[n]['origin'],'different starting conditions')
        r.update(origin=origin,profiles={})
        for um in cfg['delays']:
            path = timing(design['schedule'],um)
            group = r['profiles'][str(um)] = {}
            for mode in MODES:
                with patch.object(control,'GATES',(464,*control.GATES)):
                    raw = control.simulate(w,g,n,model,path,mode)
                middle = None
                for v in raw['trace']:
                    if v['tick']==464:
                        middle,v['spans'] = v['spans'],None
                with patch.multiple(transfer,TIMES=TIMES,DELAY=DELAY):
                    profile = transfer.grade(mode,raw)
                if um==0:
                    check(profile==original[n]['profiles'][mode],'different control replay')
                check((middle is not None)==(profile['end']>=464),'unmeasured observation')
                group[mode] = dict(profile,middle=middle)
            print(n,um,flush=True)


def assess(profiles,um,forecasts):
    """Score a hypothetical remaining request independently of any release or camera permit."""
    column = str(um)
    amount = (300+um)/1000.
    examples = [r[column] for r in profiles]
    baseline = [r['0'] for r in profiles]
    combined = [r[m] for r in examples for m in MODES]
    losses = [[i,k] for i,(a,b) in enumerate(zip(baseline,examples,strict=True))
              for k in MODES if passed(a[k]) and not passed(b[k])]
    damage = [[i,k] for i,(a,b) in enumerate(zip(baseline,examples,strict=True))
              for k in MODES if a[k]['exact'] and not b[k]['exact']]
    left = []
    ready = 0
    for r in examples:
        current = r['right']['middle']
        check(all(x['middle']==current for x in r.values()),'late error changed earlier result')
        left.append(current['left']['mm'] if current else None)
        if current and current['left']['action']==current['full']['action']=='would_pull':
            ready += int(current['left']['mm']*1.5>=amount)
    estimates = {}
    for kind in ('unit','secant'):
        errors = []
        grants = 0
        for f,mm in zip(forecasts,left,strict=True):
            if f is not None and mm is not None:
                v = f['candidates'][column][kind]
                errors.append(abs(v['mm']-mm))
                grants += v['full_request']
        estimates[kind] = dict(measured=len(errors),mae_mm=sum(errors)/len(errors) if errors else None,
                               worst_mm=max(errors,default=None),sufficient=grants)
    nominal = sum(passed(r['right']) for r in examples)
    alarms = sum(bool(r['alarms']) for r in combined)
    return dict(nominal=nominal,corners=sum(passed(r[k]) for r in examples for k in MODES[1:]),
                alarms=alarms,exact=sum(x['exact'] for x in combined),lost=losses,added_damage_errors=damage,
                max_slip_mm=max(r['max_slip_mm'] for r in combined),intermediate_left_mm=left,
                sufficient=ready,models=estimates,eligible=bool(um and nominal==ready==4 and
                all(x['sufficient']==4 for x in estimates.values()) and not losses and not damage and not alarms))


def summarize(rows):
    check(list(rows)==list(run.SLOTS),'changed slots')
    for r in rows.values():
        check(r['forecast']==forecast.predict(r['shots']) and list(r['profiles'])==list(map(str,forecast.DELAYS))
              and all(list(p)==MODES for p in r['profiles'].values()),'different forecast or series')
        for group in r['profiles'].values():
            for v in group.values():
                check(v['exact']==(v['direct']==4 and v['dead']==transfer.EXPECTED)
                      and v['before']==transfer.earlier.normal(v['frames'],control.GATES[:-2])
                      and v['after']==transfer.earlier.normal(v['frames'],control.GATES[-2:])
                      and (v['alarms'] or v['max_slip_mm']<.15 and v['min_deep']>=2 and v['min_kept']>=3
                           and v['end']==587),'invalid damage, span or grip')
    studies = {str(um):assess([r['profiles'] for r in rows.values()],um,[r['forecast'] for r in rows.values()])
               for um in forecast.DELAYS}
    return dict(slots=len(rows),origins=len({r['origin'] for r in rows.values()}),
                profiles=len(rows)*len(MODES)*len(studies),controls=len(rows)*len(MODES),
                results=studies,eligible=[k for k,v in studies.items() if v['eligible']],
                authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and read(OUT/'lock.json')==lock(OUT)
          and not (OUT/'scores.json').exists(),'unsealed or repeated')
    rows = read(OUT/'predictions.json')
    mechanics(rows,cfg)
    summary = summarize(rows)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed controls')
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
