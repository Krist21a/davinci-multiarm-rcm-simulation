"""Blind allocation forecast and a separate native dynamics comparison on the captured paths."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_uneven_response as reader
import run_phase4_uneven_views_v1 as trial
import phase4_uneven_views_audit as audit
import phase4_uneven_relaxation as baseline
from phase4_uneven_relaxation import (ROOT,HOME,DATA,read,sha,emit,check,lock,lab,ref,run,transfer,
                                      TIMES,DELAY,GATES,EXPECTED,passed)
from phase4_post_hold import action

ID = 'phase4_uneven_response_v1'
OUT = DATA/ID
ERR = {'nominal':[0,0],**{f'{a}_{b}':[a,b] for a,b in product((-10,10),repeat=2)}}


def plan():
    p = HOME/baseline.ID
    b = baseline.plan()
    check(b==read(p/'start.json') and sha(p/'summary.json')==read(trial.SPEC)['mechanics']
          and sha(trial.SPEC)==trial.PIN and reader.MODES==baseline.MODES,'changed design')
    paths = [Path(__file__),*(Path(m.__file__) for m in (reader,trial,audit,trial.vision)),
             ROOT/'scripts/analysis/phase4_post_hold.py',trial.SPEC]
    return dict(id=ID,parent=trial.ID,protocol=trial.PIN,mechanics=sha(p/'summary.json'),
                cases=b['cases'],modes=list(reader.MODES),errors_um=ERR,gates=list(GATES),
                inputs={**b['inputs'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}},
                authority=False,qualification=False,independent_trials=0,
                design='Register before evaluating the new images. Freeze distances before physical '
                'grading. Accept only repeated, agreeing wide texture and outline directions, with '
                'a supported estimate at both exposures. Average the two absolute texture estimates '
                'per hand. Cap at 1.5 mm and withhold 0.10 mm in total. Compare equal sharing, '
                'equal estimates with the right reserve and individual estimates with the same right '
                'reserve. No assigned amplitudes in the forecasts. Reproduce all 62 new measured steps '
                'to 1e-6 mm. Preserve them exactly in all replays. Use the first hold for a second '
                'stationary image, so the first 12 paired corrections start one tick later. '
                'No other time shift. Apply four endpoint errors of +/-10 microns over the last '
                'nine transactions, including deviations from a saturated command. Stop at a native '
                'alarm. Reuse the matched recorded blade only in this separate diagnostic, including '
                'width failures. Require exact 14 edges and all ten width checks. Count refusals, '
                'and require the entire optical screen, all 20 independent comparisons and more '
                'nominal passes than each baseline for further assessment. No live recovery or cuts.')


def register():
    cfg = plan()
    check(not trial.REPORT.exists(),'optics already evaluated')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    print('seal',sha(OUT/'start.json'),flush=True)


def proposals(cfg):
    q = trial.REPORT
    check(read(q/'lock.json')==lock(q) and read(q/'start.json')['config']==read(trial.SPEC),
          'missing optical evidence')
    raw = read(q/'predictions.json')
    check(list(raw)==list(cfg['cases']),'missing observations')
    return dict(optical=sha(q/'lock.json'),rows={
        n:dict(prediction=x['prediction'],plan=reader.forecast(x['prediction'])) for n,x in raw.items()})


def predict(pin):
    cfg = plan()
    check(sha(OUT/'start.json')==pin and cfg==read(OUT/'start.json') and
          not (trial.REPORT/'scores.json').exists() and not (OUT/'predictions.json').exists(),
          'expected blind evaluation')
    records = proposals(cfg)
    check(records==proposals(cfg) and not (trial.REPORT/'scores.json').exists(),'changed optical record')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def sequence(pred,mode,error):
    check(mode in reader.MODES and error in ERR and pred['authority'] is False,'unknown method')
    full = np.array(pred['mm'],float)
    if mode!='independent':
        full[:] = full.mean()
    reserve = np.array([.05,.05] if mode=='equal' else [0.,.1])
    delta = np.array(ERR[error])/1000.
    # Same nominal travel. A corner is a tracking deviation and never a larger command.
    first = full/30.
    last = (.20*full-reserve+delta)/9.
    change = np.vstack([np.tile(first,(24,1)),np.tile(last,(9,1))])
    ticks = [*range(415,463,2),*range(464,482,2)]
    check(np.isfinite(change).all() and (change>0.).all() and np.max(change)<=.05+1.e-15 and
          np.allclose(change.sum(0),np.array(pred['moves'][mode])+delta,atol=1.e-12,rtol=0.),
          'unsupported displacement')
    return [(tick,*row) for tick,row in zip(ticks,change,strict=True)]


def trajectory(w,steps):
    check(len(w.tcp)==415 and len(steps)==33,'incomplete history')
    tail = np.broadcast_to(w.tcp[-1],(587-415,2,3,4)).copy()
    prev = 415
    for t,a,b in steps:
        check(prev<=t<=480,'wrong transaction time')
        tail[t-415:,:,:,3] += np.outer([-a,b],w.u)*.001
        prev = t+2
    return np.concatenate([w.tcp[353:],tail])


def prefix(w,control):
    check(np.array_equal(w.x[:353],control.x[:353]) and np.array_equal(w.tcp[:353],control.tcp[:353])
          and np.array_equal(w.u,control.u) and np.array_equal(w.v,control.v)
          and w.record['monitor'][:353]==control.record['monitor'][:353],'unmatched prefix')
    residuals = []
    for x,xyz in w.simulate(w.tcp[353:]):
        j = lab.INDEX+x['step']
        refstep = w.record['monitor'][j]
        residuals.append(float(1000.*np.max(np.linalg.norm(w.x[j]-xyz,axis=2))))
        check(not x['alarms'] and all(
            sorted(x[a]['active'])==sorted(c['node'] for c in refstep['contacts'][a])
            and x[a]['retained']==sorted(refstep['health'][a]['retained'])
            and abs(x[a]['drift_mm']-refstep['health'][a]['drift_mm'])<1.e-6
            for a in lab.ARMS),'different held material')
    check(len(residuals)==62 and max(residuals)<1.e-6,'unverified fixture history')
    return max(residuals)


def replay(cfg,records,physical):
    model = run.first.reach.constants()[0]
    runtime = lab.LuaRuntime()
    rows = {}
    for n,g in cfg['cases'].items():
        optical = records['rows'][n]
        pred = optical['plan']
        v = physical[n]
        check(optical['prediction']==v['observation']['prediction'],'different optical forecast')
        row = rows[n] = dict(optical,verified=v['verified'])
        if not v['verified'] or pred is None:
            continue
        w = lab.Replay(trial.ID+'/'+n,runtime)
        control = lab.Replay(g+'/'+n,runtime)
        row.update(origin=ref.initial(control,n),error_mm=prefix(w,control),
                   state=sha256(w.x[413:].tobytes()+w.tcp[414].tobytes()).hexdigest(),profiles={})
        code = ref.blade(control,g,n,model,DELAY)
        for m in reader.MODES:
            profiles = row['profiles'][m] = {}
            for key in ERR:
                steps = sequence(pred,m,key)
                path = trajectory(w,steps)
                check(np.array_equal(path[:62],w.tcp[353:]),'changed captured steps')
                with (patch.object(transfer,'trajectory',return_value=path),
                      patch.object(ref,'blade',return_value=code)):
                    raw = ref.simulate(w,g,n,model,steps,m)
                with patch.multiple(transfer,TIMES=TIMES,DELAY=DELAY):
                    profiles[key] = dict(transfer.grade(m,raw),travel_mm=np.array(steps)[:,1:].sum(0).tolist())
            print(n,m,flush=True)
    return rows


def summarize(rows,screen):
    check(list(rows)==list(trial.SLOTS) and len(rows)==4 and
          sum(r['verified'] for r in rows.values())==screen['verified'],'unmatched optical histories')
    tests = []
    for r in rows.values():
        p = r['plan']
        check(reader.forecast(r['prediction'])==p,'forecast changed')
        if p is None or not r['verified']:
            check('profiles' not in r,'forecast after refusal')
            continue
        tests.append(r)
        check(r['error_mm']<1.e-6 and list(r['profiles'])==list(reader.MODES),'unmatched control')
        for m,profiles in r['profiles'].items():
            check(list(profiles)==list(ERR),'missing endpoint error')
            for key,x in profiles.items():
                t = x['end']
                check(415<t<=587 and list(x['frames'])==[str(i) for i in GATES if i<=t] and
                      x['travel_mm']==np.array(sequence(p,m,key))[:,1:].sum(0).tolist() and
                      x['exact']==(x['direct']==4 and x['dead']==EXPECTED) and
                      x['before']==transfer.earlier.normal(x['frames'],GATES[:-2]) and
                      x['after']==transfer.earlier.normal(x['frames'],GATES[-2:]) and
                      (x['alarms'] or t==587 and x['min_kept']>=3 and x['min_deep']>=2 and x['max_slip_mm']<.15),
                      'inconsistent physical record')
                for frame in x['frames'].values():
                    check(list(frame)==['left','right','full'] and all(
                        np.isfinite([z['mm'],z['mad']]).all() and action(z['mm'],z['mad'])==z['action']
                        for z in frame.values()),'changed span')
    methods = {}
    for m in reader.MODES:
        nominal = [r['profiles'][m]['nominal'] for r in tests]
        corners = [r['profiles'][m][key] for r in tests for key in ERR if key!='nominal']
        group = nominal+corners
        methods[m] = dict(nominal=sum(map(passed,nominal)),corners=sum(map(passed,corners)),
            alarms=sum(bool(x['alarms']) for x in group),exact=sum(x['exact'] for x in group),
            before=sum(x['before'] for x in group),after=sum(x['after'] for x in group),
            max_slip_mm=max((x['max_slip_mm'] for x in group),default=None))
    z = methods['independent']
    eligible = screen['passed'] and z['corners']==16 and z['nominal']==4>max(
        methods[k]['nominal'] for k in ('equal','reserve'))
    return dict(attempts=len(rows),evaluated=len(tests),origins=len({r['origin'] for r in tests}),
                states=len({r['state'] for r in tests}),comparisons=len(tests)*len(ERR)*len(reader.MODES),
                results=methods,eligible=eligible,authority=False,qualification=False,independent_trials=0)


def verified(records):
    p = HOME/trial.ID
    q = p/'audit'
    report = read(q/'summary.json')
    for f in ('summary','scores','lock','start'):
        check(sha(q/(f+'.json'))==sha(trial.REPORT/(f+'.json')),'changed audit')
    check(sha(p/'lock.json')==sha(trial.OUT/'lock.json')==read(q/'start.json')['physical'] and
          trial.seal()==read(p/'lock.json') and report['lock']==records['optical']==sha(q/'lock.json')
          and report['scores']==sha(q/'scores.json'),'wrong trial')
    scores = read(q/'scores.json')
    result = audit.summarize(scores,read(q/'start.json'))
    check(result=={k:report[k] for k in result},'changed eligibility')
    return scores,report,sha(q/'summary.json')


def score(pin):
    cfg = plan()
    records = proposals(cfg)
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json') and cfg==read(OUT/'start.json')
          and records==read(OUT/'predictions.json') and not (OUT/'scores.json').exists(),'unsealed response')
    physical,screen,digest = verified(records)
    rows = replay(cfg,records,physical)
    result = summarize(rows,screen)
    check(verified(records)==(physical,screen,digest) and cfg==plan() and lock(OUT)==read(OUT/'lock.json'),
          'changed evidence')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json'),screen=digest))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--register']:
        register()
    elif len(sys.argv)==3 and sys.argv[1]=='--predict':
        predict(sys.argv[2])
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected optical seal')
        score(sys.argv[2])
