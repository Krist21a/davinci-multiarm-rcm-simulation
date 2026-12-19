"""Matched total opening and duration, with no controller, camera or change to the contact model."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

import phase4_stationary_return_screen as parent
from phase4_stationary_return_screen import (HOME,DATA,ROOT,ARMS,read,sha,emit,check,lab,spans,
                                             HOLD,LEVELS,stage,moments,classify)

ID = 'phase4_traction_shares_v1'
OUT = DATA/ID
PIN = 'd6c609dccaa613e07e84eba117ddfb024e157e301e6eeaa417990aad5bc7bc0d'
PROFILES = dict(hold=None,right=0,quarter=25,equal=50,three_quarters=75,left=100)
CONTROLS = dict(hold='hold',right='right_out',left='left_out')
ROWS = (5,6,7,8)


def plan():
    p = HOME/parent.ID
    report = read(p/'summary.json')
    cfg = parent.plan()
    check(sha(p/'summary.json')==PIN==sha(parent.OUT/'summary.json')
          and sha(p/'scores.json')==report['scores']==sha(parent.OUT/'scores.json')
          and sha(p/'lock.json')==report['lock']==sha(parent.OUT/'lock.json')
          and read(p/'lock.json')==parent.lock() and read(p/'start.json')==cfg
          and report['completed']==85 and report['comparisons']==108,'changed previous screen')
    modules = [Path(__file__),Path(parent.__file__),Path(stage.__file__),Path(lab.__file__),
               Path(lab.policy.__file__),Path(lab.policy.geometry.__file__),lab.LUA]
    return dict(id=ID,parent=PIN,cases=cfg['cases'],inputs={**cfg['inputs'],
        **{p.relative_to(ROOT).as_posix():sha(p) for p in modules}},profiles=PROFILES,
        levels=list(LEVELS),remaining_rows=list(ROWS),hold=HOLD,
        design='Isolated mechanical load sharing. Retain all four V16 stages and the two post-recovery '
        'stages including repeated states. Reproduce the original hold, left-only and right-only '
        'profiles and require unchanged nodes up to entry and identical records for all matched controls. '
        'For each total outward excursion of 0.15 or 0.30 mm prescribe the same 0.025 mm combined step '
        'for two ticks, changing only the left share from 0 to 100 percent in quarters. Retrace, '
        'hold 12 steps, censor on first alarm. No angle, solver, friction, layer, time or guard changes. '
        'Compare contact loss and absolute lateral shift of the midpoints of the four remaining central '
        'connections (rows 5 to 8, columns 11 and 12) against the corresponding still control. Report '
        'material out-of-band exposure separately. Peak loading is a stress test, never a permitted '
        'operating point. Compare shifts with equal allocation only where both complete. Report material '
        'class at return and after settling. Screen for complete contact, return inside original limits '
        'and lower worst peak shift than one-sided right-only over all matched states. No movement or '
        'cut credit, visual identification, IK, depth adjustment, or deployment.',
        authority=False,qualification=False,independent_trials=0)


def poses(initial,u,k,label):
    check(k in LEVELS and label in PROFILES and np.shape(initial)==(2,3,4) and
          np.shape(u)==(3,) and abs(np.linalg.norm(u)-1.)<1.e-6,'bad share input')
    pct = PROFILES[label]
    frac = np.zeros(2) if pct is None else np.array([-pct,100-pct])/100.
    grid = np.repeat(np.r_[1:k+1,k-1:-1:-1],2)
    path = .000025*np.r_[grid,np.zeros(HOLD)]
    result = np.repeat(initial[None],len(path),axis=0)
    result[:,:,:,3] += path[:,None,None]*np.outer(frac,u)
    offset = (result[:,:,:,3]-initial[:,:,3])@u
    check(np.allclose(offset[:,1]-offset[:,0],0. if pct is None else path,atol=1.e-11,rtol=0.)
          and np.max(abs(np.diff(offset,axis=0,prepend=np.zeros((1,2)))))<=.00002500001
          and np.all(result[4*k-2:]==initial),'different motion or end pose')
    if label in CONTROLS:
        check(np.array_equal(result,parent.trajectory(initial,u,k,CONTROLS[label])),'changed baseline')
    return result


def simulate(w,end,k,label):
    path = poses(w.tcp[end-1],w.u,k,label)
    controls = np.concatenate((w.tcp[353:end],path))
    rows,centres = [],[]
    error = 0.
    for item,xyz in w.simulate(controls):
        tick = 353+item['step']
        if tick<=end:
            m = w.record['monitor'][tick-1]
            error = max(error,float(1000.*np.linalg.norm(xyz-w.x[tick-1],axis=2).max()))
            check(not item['alarms'] and all(sorted(item[a]['active'])==sorted(c['node'] for c in m['contacts'][a])
                  and item[a]['retained']==sorted(m['health'][a]['retained'])
                  and abs(item[a]['drift_mm']-m['health'][a]['drift_mm'])<1.e-6 for a in ARMS),
                  'changed prefix contacts')
            continue
        rows.append(dict(item,step=tick-end,loaded=spans(w.x[143],xyz),park=spans(w.x[352],xyz),
                         stage=spans(w.x[end-1],xyz)))
        centres.append((1000.*((xyz[list(ROWS),11]+xyz[list(ROWS),12])*.5@w.u)).tolist())
    check(error<1.e-6 and rows and (len(rows)==len(path) or rows[-1]['alarms']),'invalid history')
    return dict(maximum_error_mm=error,rows=rows,centres=centres)


def lock():
    return {k:sha(OUT/(k+'.json')) for k in ('start','traces')}


def predict(pin):
    cfg = plan()
    check(pin==sha(OUT/'start.json') and read(OUT/'start.json')==cfg
          and not (OUT/'traces.json').exists(),'unregistered comparison')
    runtime = lab.LuaRuntime()
    previous = read(parent.OUT/'traces.json')
    traces = {}
    for key,end in cfg['cases'].items():
        w = stage.reference(key,end,runtime)
        origin = sha256(w.x[end-2:end].tobytes()+w.tcp[end-1].tobytes()).hexdigest()
        check(origin==previous[key]['origin'],'changed starting point')
        data = traces[key] = dict(origin=origin,profiles={})
        for k in LEVELS:
            records = data['profiles'][str(k)] = {}
            for mode in PROFILES:
                v = records[mode] = simulate(w,end,k,mode)
                if mode in CONTROLS:
                    old = previous[key]['profiles'][str(k)][CONTROLS[mode]]
                    check(v==dict(old,centres=v['centres']),'different matched control')
            print(key,k,flush=True)
    check(cfg==plan(),'changed inputs')
    emit(OUT/'traces.json',traces)
    emit(OUT/'lock.json',lock())
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(records,k):
    check(list(records)==list(PROFILES),'incomplete intervention set')
    control = np.array(records['hold']['centres'])
    check(control.shape==(4*k+HOLD,4) and np.isfinite(control).all(),'missing control row')
    out = {}
    for mode,record in records.items():
        v = classify(record,k)
        a = np.asarray(record['centres'])
        check(a.shape==(v['steps'],4) and np.isfinite(a).all(),'changed material trajectories')
        change = a-control[:len(a)]
        shifts = {name:change[item['step']-1].tolist() for name,item in v['observed'].items()}
        out[mode] = dict(v,shift_mm=shifts)
    return out


def compare(cases):
    result = {}
    for mode in PROFILES:
        data = [x[mode] for x in cases]
        done = [x for x in data if not x['alarms']]
        peak = [x for x in data if 'peak' in x['observed']]
        paired = [(q[mode],q['equal']) for q in cases if not (q[mode]['alarms'] or q['equal']['alarms'])]
        def size(x,t='peak'):
            return max(map(abs,x['shift_mm'][t]))
        result[mode] = dict(n=len(data),complete=len(done),left_alarm=sum('psm1:weak' in x['alarms'] for x in data),
            peaks=len(peak),outside_peak=sum(not x['observed']['peak']['normal'] for x in peak),
            return_ok=sum(x['observed']['return_pose']['normal'] for x in done),
            settled_ok=sum(x['observed']['after_twelve']['normal'] for x in done),
            max_peak_mm=max(map(size,peak),default=None),
            max_settled_mm=max((size(x,'after_twelve') for x in done),default=None),
            paired=len(paired),better_than_equal=sum(size(x)<size(y) for x,y in paired),
            max_slip_mm=max(max(x['max_drift_mm']) for x in data))
    return result


def summarize(rows,cfg):
    check(list(rows)==list(cfg['cases']) and cfg['profiles']==PROFILES and cfg['levels']==list(LEVELS)
          and cfg['remaining_rows']==list(ROWS) and cfg['hold']==HOLD,'wrong groups')
    errors = []
    trials = []
    unique = {}
    for key,v in rows.items():
        check(len(v['origin'])==64 and list(v['profiles'])==list(map(str,LEVELS)),'missing initial states')
        for level,group in v['profiles'].items():
            k = int(level)
            check(list(group)==list(PROFILES),'wrong dosage')
            trials.append(group)
            unique.setdefault((v['origin'],k),group)
            for mode,item in group.items():
                errors.append(item['maximum_error_mm'])
                alarm = item['alarms']
                n = item['steps']
                seen = item['observed']
                check(0.<=errors[-1]<1.e-6 and 0<n<=4*k+HOLD and
                      (alarm or (n==4*k+HOLD and min(item['min_deep'])>=2 and min(item['min_kept'])>=3
                                 and max(item['max_drift_mm'])<.15)) and
                      list(item['shift_mm'])==list(seen)==[t for t,i in moments(k).items()
                         if i<n or (i==n and not alarm)],'invalid stop')
                for t,x in seen.items():
                    delta = item['shift_mm'][t]
                    stage.old.validate(x['loaded'])
                    required = dict(park=x['park']['action']=='in_band',
                                    **{m:z['action']=='in_band' for m,z in x['loaded'].items()})
                    check(x['step']==moments(k)[t] and x['required']==required and x['normal']==all(required.values())
                          and len(delta)==4 and np.isfinite(delta).all()
                          and (mode!='hold' or delta==[0.]*4),'inconsistent outcome')
    overall = compare(trials)
    base = overall['right']
    check(base['complete']==base['n'] and overall['hold']['complete']==len(trials),'missing reference')
    candidates = [m for m,g in overall.items() if m!='hold' and
                  g['complete']==g['return_ok']==g['settled_ok']==g['n'] and g['max_peak_mm']<base['max_peak_mm']]
    return dict(total=len(errors),repeated_controls=len(trials)*len(CONTROLS),
                distinct_states=len(set(x['origin'] for x in rows.values())),maximum_error_mm=max(errors),
                by_level={str(k):compare([q['profiles'][str(k)] for q in rows.values()]) for k in LEVELS},
                overall=overall,unique=compare(list(unique.values())),mechanical_candidates=candidates,
                authority=False,qualification=False,independent_trials=0,autonomous_completions=0)


def score(pin):
    spec = plan()
    check(read(OUT/'start.json')==spec and sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock()
          and not (OUT/'scores.json').exists(),'missing or changed evidence')
    traces = read(OUT/'traces.json')
    rows = {k:dict(origin=v['origin'],profiles={s:assess(g,int(s)) for s,g in v['profiles'].items()})
            for k,v in traces.items()}
    result = summarize(rows,spec)
    check(plan()==spec and read(OUT/'lock.json')==lock(),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--start',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    if args.start:
        cfg = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',cfg)
        print('seal',sha(OUT/'start.json'),flush=True)
    elif args.predict:
        predict(args.predict)
    else:
        score(args.score)
