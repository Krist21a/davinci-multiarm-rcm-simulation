"""Re-read second placements. Freeze optical plans and vetoes before evaluating native sweeps."""
from contextlib import chdir
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_second_surface as optical
import phase4_second_dual as dual
import phase4_second_select_replay as previous
from phase4_curved_surface_replay import TRAINING,TRAIN_PIN
from phase4_second_select_replay import (ROOT,HOME,DATA,SLOTS,first,read,sha,emit,check,replay,joint,
                                        transfer,STUDIES,PINS)
from phase4_second_transfer_check import control
from phase4_current_surface_replay import load_slot,SHIFT

ID = 'phase4_second_surface_v1'
OUT = DATA/ID
KEYS = control.NEAR+control.STAGED
MODES = dual.MODES
READERS = ('raw','dual')
PIN = 'beedcc4594bb21c563953e817e31746274bfb976347c3478358602f1a1cbac45'


def measure(study,slot,model,constants):
    f,files,d,station = load_slot(study,slot)
    if not all(d.get(k,{}).get('consumed') for k in KEYS):
        check(d['closures']<2 and study!=TRAINING,'missing stage')
        return {}
    R,t = np.array(station['cam_R']),np.array(station['cam_t'])
    data = {}
    for i,k in enumerate(KEYS):
        row = d[k]
        o = control.reading(d,k,i,station,model)
        with patch.dict(replay.old.host.packet.VIEWS,work=optical.window.VIEW):
            raw = replay.old.frame(f,k,files[slot+'/'+k+'.npz'])
        for im in raw:
            im.flags.writeable = False
        digest = replay.old.optics.fingerprint(raw)
        check(digest==o['digest']==row['digest'] and d['second']['accepted']
              and row['shutter']['sensor']==d['continuation']['plan']['sensor'],'unbound shot')
        try:
            m = optical.observe(raw,constants)
        except (ValueError,IndexError,ArithmeticError,np.linalg.LinAlgError) as e:
            m = dict(error=type(e).__name__)
        else:
            check(control.distance(R@m['raw_m']+t,o['front'])<1.e-6 and
                  control.distance(R@m['tip_m']+t,o['tip'])<1.e-6,'different optical datum')
        data[k] = dict(m,digest=digest)
    return data


def training(model,constants):
    check(sha(HOME/TRAINING/'lock.json')==TRAIN_PIN and TRAINING not in STUDIES,'changed fit source')
    examples = {}
    for slot in SLOTS:
        measurements = measure(TRAINING,slot,model,constants)
        folder,files,d,station = load_slot(TRAINING,slot)
        check(sha(folder/'support.npz')==files[slot+'/support.npz'],'changed calibration')
        with np.load(folder/'support.npz',allow_pickle=False) as z:
            xyz,v = z['nodes'],z['v']
        for i,key in enumerate(KEYS):
            o = control.reading(d,key,i,station,model)
            m = measurements[key]
            mid = xyz[d[key]['steps']-1,3,11:13].mean(0)
            face = o['front']+.001*m['difference_mm']*o['v']
            examples[slot+'/'+key] = dict(digest=m['digest'],key=key,
                metal=float(1000.*((o['tip']-model.pose(o['q'])[:,3])@o['v'])),
                material=float(1000.*((face-mid)@v)))
    check(len({x['digest'] for x in examples.values()})==16,'missing calibration image')
    def fit(keys):
        offsets = {k:float(np.mean([x[k] for x in examples.values() if x['key'] in keys]))
                   for k in ('material','metal')}
        check(max(map(abs,offsets.values()))<=.15,'excessive correction')
        return offsets
    return dict(examples=examples,near=fit(control.NEAR),staged=fit(control.STAGED))


def registration():
    parent = HOME/previous.ID
    info = previous.registration()
    check(sha(parent/'summary.json')==PIN and read(parent/'summary.json')['scores']==sha(parent/'scores.json')
          and read(parent/'start.json')==info and sha(HOME/TRAINING/'lock.json')==TRAIN_PIN
          and TRAINING not in STUDIES,'changed control or training')
    paths = [Path(m.__file__) for m in (optical,optical.curved,optical.planar,optical.window,
              optical.window.work,optical.window.work.chart,control,dual,dual.current,previous,replay)]
    files = [Path(__file__),parent/'summary.json',*paths]
    return dict(id=ID,parent=PIN,training=TRAINING,training_lock=TRAIN_PIN,studies=STUDIES,
        slots=SLOTS,modes=list(MODES),readers=list(READERS),shift_mm=list(SHIFT),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Retrospective after the selector study. All 36 slots, 34 placements, 33 actual arrivals. '
               'Read four original exposures per placement. Fix separate signed face and tip means for '
               'each closed phase on eight chain V6 exposures only. Compare relative, absolute length, '
               'midpoint of those two axial references and calibrated metal offset clipped to their span. '
               'Plan from the two approach shots only. Re-solve the entire segment. Reuse actual staged '
               'errors by translating the metal only to the new start. Compare unchanged readings and '
               'the intersection of current wall and fitted face with calibrated metal and encoder vetoes. '
               'Shift both staged targets and both material estimates toward the closed tip by the full '
               'amount. No history averaging. Seal all optical votes before checking each corresponding '
               'shifted geometry. Require all 33 native sweeps and placement checks, no new refusals '
               'at 34 placements, zero invalid acceptances including shifts, no missing images and lower '
               'mean absolute staged gap error for the new reader. Prefer more placement passes, then '
               'fewer shifted valid refusals, then listed mode and reader. No motion or qualification.')


def votes(obs,measures,fit,ref,axes,model,start,end,delta,shift):
    latest = [dict(o,tip=o['tip']+delta,front=o['front']-.001*shift*o['v'],
                   target=o['target']-.001*shift*o['v']) for o in obs[2:]]
    views = obs[:2]+latest
    eligible = all(control.distance(o['target'],x['target'])<=.40 for o in views for x in views)
    raw = revised = eligible
    for o,m in zip(latest,measures,strict=True):
        seen = start.copy()
        seen[:,3] = o['tip']
        raw &= all(control.clearance(model,p,o['front'],o['v'])>=.40 and all(
               control.adjustment.orientation(dict(axes=a),o['front'],model,p,end)['ok']
               for a in (ref['axes'],axes)) for p in (start,seen))
        raw &= (end[:,3]-start[:,3])@o['v']>0. and control.distance(end[:,3],o['target'])<=.40
        try:
            dual.verify(o,m,fit,model,start,end,ref,axes)
        except ValueError:
            revised = False
    return dict(shift=shift,raw=bool(raw),dual=bool(revised))


def predict_one(study,slot,constants,camera,fit):
    shots = measure(study,slot,constants[0],camera)
    if not shots:
        return {}
    f,_,d,station = load_slot(study,slot)
    model = constants[0]
    settings = read(f.parent/'registration.json')['binding']['settings']
    frames = [d['landmarks'][k] for k in control.NEAR]
    rows = [d[k] for k in control.NEAR]
    base = d['observations']['settled']
    args = (base,d['continuation']['plan'],frames,rows,station,*constants,settings)
    obs = [control.reading(d,k,i,station,model) for i,k in enumerate(KEYS)]
    ref = control.adjustment.reference.reference(base,station)
    axes = control.consensus(obs)
    old = d['adjustment']['proposal']['choice']
    origin = model.pose(np.array(old['start_q']))[:,3]
    plans = {}
    for mode in MODES:
        def planner(*a):
            return dual.propose(*a,mode,fit['near']['metal'])
        try:
            with patch.object(dual.current,'proposal',planner):
                plan = dual.current.closed(*args)
        except ValueError as exc:
            check(mode not in MODES[:2],'lost control')
            plans[mode] = dict(error=str(exc))
            continue
        p = plan['choice']
        start,end = [model.pose(np.array(p[k])) for k in ('start_q','hypothetical_q')]
        check(p['sources'][1:]==[o['digest'] for o in obs[:2]],'changed approach input')
        tests = [votes(obs,[shots[k] for k in control.STAGED],fit['staged'],ref,axes,model,
                 start,end,start[:,3]-origin,shift) for shift in SHIFT]
        check(tests[0]['raw']==all(x['admissible'] for x in transfer.staged(d,station,model,p)),
              'incorrect staged comparison')
        plans[mode] = dict(candidate=p,gap=plan['min_clearance_mm'],tests=tests)
    executed = 'length' if study=='phase4_visual_resume_v5' else 'original'
    check(plans[executed]['candidate']==old and plans[executed]['tests'][0]['raw']==(d['closures']>=2),
          'different original stage')
    return dict(shots=shots,executed=executed,plans=plans)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    constants = first.reach.constants()
    camera = first.archive.constants()
    fit = training(constants[0],camera)
    emit(OUT/'fit.json',fit)
    rows = {}
    for study in STUDIES:
        for slot in SLOTS:
            rows[study+'/'+slot] = predict_one(study,slot,constants,camera,fit)
        print(study,flush=True)
    check(plan==registration(),'changed comparison')
    emit(OUT/'predictions.json',dict(fit=sha(OUT/'fit.json'),cases=rows))
    emit(OUT/'lock.json',replay.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,case,model,runtime,fit,control_case):
    check(bool(case)==bool(control_case),'changed placement set')
    if not case:
        return {}
    f,files,d,station = load_slot(*key.split('/'))
    check(sha(f/'support.npz')==files[f.name+'/support.npz'],'unsealed geometry')
    with np.load(f/'support.npz',allow_pickle=False) as z:
        xyz,u,v = z['nodes'],z['u'],z['v']
    centres,errors = [],[]
    for i,k in enumerate(KEYS):
        o = control.reading(d,k,i,station,model)
        m = case['shots'][k]
        mid = xyz[d[k]['steps']-1,3,11:13].mean(0)
        if i>=2:
            centres.append(mid)
        origin = model.pose(o['q'])[:,3]
        raw = float(1000.*((o['front']-o['tip']-mid+origin)@v))
        try:
            tip,front = dual.corrected(o,m,fit['near' if i<2 else 'staged'],origin)
        except ValueError:
            revised = None
        else:
            revised = float(1000.*((front-tip-mid+origin)@v))
        errors.append(dict(key=k,digest=m['digest'],raw=raw,dual=revised))
    arrived = d['closures']>=2
    plans = case['plans']
    runs = joint.assess(f,plans,runtime,model)['results'] if arrived else {}
    results = {}
    for mode,plan in plans.items():
        if 'error' in plan:
            results[mode] = plan
            continue
        p = plan['candidate']
        start,end = [model.pose(np.array(p[k])) for k in ('start_q','hypothetical_q')]
        tests = []
        for test in plan['tests']:
            valid = all(control.adjustment.orientation(dict(axes=[u,v]),mid-.001*test['shift']*v,
                        model,start,end)['ok'] for mid in centres)
            tests.append(dict(test,valid=bool(valid)))
        native = None
        if arrived:
            s = runs[mode]
            native = dict(test=s['tests'][0],intact=s['intact'],aligned=s['aligned'],passed=s['passed'],
                          travel_mm=s['travel_mm'],closed_mm=s['closed_mm'],gap_mm=s['gap_mm'])
        if mode in MODES[:2]:
            check(native==control_case['scores'].get(mode) and tests[0]['raw']==all(
                  x['admissible'] for x in control_case['staged'][mode]),'changed earlier score')
        results[mode] = dict(tests=tests,native=native)
    return dict(errors=errors,executed=case['executed'],arrived=arrived,results=results)


def summarize(rows):
    check(list(rows)==[s+'/'+k for s in STUDIES for k in SLOTS],'changed attempts')
    cases = [v for v in rows.values() if v]
    arrived = sum(v['arrived'] for v in cases)
    check(len(cases)==34 and arrived==33,'different subset')
    frames = []
    for v in cases:
        check([e['key'] for e in v['errors']]==list(KEYS) and list(v['results'])==list(MODES)
              and v['results'][v['executed']]['tests'][0]['raw']==v['arrived'],'changed observations')
        frames.extend(v['errors'])
        for mode,r in v['results'].items():
            if 'error' in r:
                check(mode in MODES[2:],'lost baseline')
                continue
            check([t['shift'] for t in r['tests']]==list(SHIFT) and all(
                  type(t[k]) is bool for t in r['tests'] for k in (*READERS,'valid'))
                  and bool(r['native'])==v['arrived'],'missing counterexample')
            if v['arrived']:
                n = r['native']
                t = n['test']
                check(n['passed']==bool(t['exact'] and t['room_mm']>0. and n['aligned'] and n['intact'])
                      and t['exact']==(t['prefix']==t['partial']==t['farthest']==5 and t['lost']==10
                      and not t['off_centre']) and .2<=n['travel_mm']<=2. and n['closed_mm']<=.40
                      and n['gap_mm']>=.40,'unverified blade sweep')
    check(len(set(x['digest'] for x in frames))==len(frames),'reused exposure')
    unreadable = sum(e['dual'] is None for e in frames)
    mae = {}
    for group,keys in [('near',control.NEAR),('staged',control.STAGED)]:
        group_frames = [e for e in frames if e['key'] in keys and e['dual'] is not None]
        mae[group] = {r:float(np.mean([abs(e[r]) for e in group_frames])) if group_frames else None
                      for r in READERS}
    stats,eligible = {},[]
    for mode in MODES:
        for reader in READERS:
            name = mode+'_'+reader
            s = stats[name] = dict(planned=0,ready=0,exact=0,both=0,new_refusals=0,invalid=0,
                                   outside=0,false_accepts=0,valid_refusals=0)
            for v in cases:
                r = v['results'][mode]
                if 'error' in r:
                    continue
                s['planned'] += 1
                base = v['results']['original']['tests'][0]['raw']
                first_test,*stress = r['tests']
                allowed = first_test[reader]
                exact = bool(r['native'] and r['native']['passed'])
                s['ready'] += int(allowed)
                s['exact'] += int(exact)
                s['both'] += int(allowed and exact)
                s['new_refusals'] += int(base and not allowed)
                s['invalid'] += int(allowed and not first_test['valid'])
                s['outside'] += sum(not t['valid'] for t in stress)
                s['false_accepts'] += sum(t[reader] and not t['valid'] for t in stress)
                s['valid_refusals'] += sum(not t[reader] and t['valid'] for t in stress)
            if (s['planned']==34 and s['both']==33 and s['outside'] and not any(
                    s[k] for k in ('new_refusals','invalid','false_accepts')) and (reader=='raw' or
                    (not unreadable and mae['staged']['dual']<mae['staged']['raw']))):
                eligible.append(name)
    chosen = max(eligible,key=lambda k:(stats[k]['ready'],-stats[k]['valid_refusals']),default=None)
    return dict(slots=len(rows),placements=len(cases),arrivals=arrived,frames=len(frames),unreadable=unreadable,
                gap_mae_mm=mae,stats=stats,chosen=chosen,passed=bool(chosen),authority=False,
                qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'changed predictions')
    pred = read(OUT/'predictions.json')
    fit = read(OUT/'fit.json')
    model = first.reach.constants()[0]
    check(pred['fit']==sha(OUT/'fit.json') and training(model,first.archive.constants())==fit,
          'different calibration')
    trained = {v['digest'] for v in fit['examples'].values()}
    check(not trained.intersection(v['digest'] for r in pred['cases'].values()
          for v in r.get('shots',{}).values()),'reused training data')
    ref = read(HOME/previous.ID/'scores.json')
    runtime = joint.old.stage.native.LuaRuntime()
    with chdir(OUT),patch.object(joint,'OFFSETS',[[0.,0.]]):
        rows = {k:grade(k,v,model,runtime,fit,ref[k]) for k,v in pred['cases'].items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
