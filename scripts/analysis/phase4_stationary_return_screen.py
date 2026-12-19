"""Native-only test of out-and-back movements hidden between two fixed instrument poses."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

import phase4_stage_contact_screen as stage
from phase4_stage_contact_screen import (HOME,DATA,ROOT,ARMS,STATIONS,read,sha,emit,check,lab,spans,
                                        DIRECTIONS,old)

ID = 'phase4_stationary_return_v1'
OUT = DATA/ID
PINS = {stage.ID:'3728ae6db27dfc3efda9fca73391710702a63cc5625c6286d1d71f9ac44708d6',
        'phase4_recovered_stage_v1/review':'9b017b60cce0bf2a06d843e183cb625872a3f3b60b69c36bdf0bf16943c706e1',
        'phase4_stationary_peaks_v1':'4ad6fdca6527eb72312f86cf8d333a89b84e0ec58b69978f1de3b7383a5007d2'}
HOLD = 12
LEVELS = (6,12)


def plan():
    for key,pin in PINS.items():
        folder = HOME/key
        check(sha(folder/'summary.json')==pin==sha(DATA/key/'summary.json')
              and sha(folder/'scores.json')==read(folder/'summary.json')['scores']
              ==sha(DATA/key/'scores.json'),'changed comparison set')
    previous = stage.plan()
    check(previous==read(HOME/stage.ID/'start.json') and previous==read(stage.OUT/'start.json')
          and len(previous['cases'])==6 and len(DIRECTIONS)==9,'different initial states')
    sources = [Path(__file__),Path(stage.__file__),Path(lab.__file__),lab.LUA]
    return dict(id=ID,parents=PINS,cases=previous['cases'],levels=list(LEVELS),hold=HOLD,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in sources},directions=DIRECTIONS,
        design='Mechanical counterfactual only. Match the full prior two-bite history from second '
        'park through third placement. Keep the cutting topology fixed. Prescribe 6 or 12 paired '
        'increments of 25 micrometres for two steps each, then retrace to the identical position '
        'and remain for 12 steps. Include one static control per duration. Terminate analysis at '
        'the first contact alarm. Record loaded chords and relative width at peak, return, and '
        'six and twelve steps later. Score these independently. Do not render, actuate, change '
        'solver, clear a stop or count a trial. These are prescribed poses, not executable paths.',
        authority=False,qualification=False,independent_trials=0)


def trajectory(tcp,u,k,mode):
    check(mode in DIRECTIONS and k in LEVELS and tcp.shape==(2,3,4) and np.isfinite(tcp).all()
          and np.shape(u)==(3,) and abs(np.linalg.norm(u)-1.)<1.e-6,'invalid baseline')
    grid = np.r_[np.repeat(np.r_[1:k+1,k-1:-1:-1],2),np.zeros(HOLD)]
    poses = np.repeat(tcp[None],len(grid),axis=0)
    poses[:,:,:,3] += grid[:,None,None]*.000025*np.outer(DIRECTIONS[mode],u)
    check(len(poses)==4*k+HOLD and np.array_equal(poses[4*k-2:],np.repeat(tcp[None],HOLD+2,axis=0)),
          'nonzero terminal pose')
    return poses


def simulate(w,end,k,mode):
    poses = np.concatenate((w.tcp[353:end],trajectory(w.tcp[end-1],w.u,k,mode)))
    rows = []
    error = 0.
    for item,xyz in w.simulate(poses):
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
    check(error<1.e-6 and rows and (len(rows)==4*k+HOLD or rows[-1]['alarms']),'incomplete replay')
    return dict(maximum_error_mm=error,rows=rows)


def lock():
    return {k:sha(OUT/(k+'.json')) for k in ('start','traces')}


def predict(pin):
    spec = plan()
    check(sha(OUT/'start.json')==pin and spec==read(OUT/'start.json')
          and not (OUT/'traces.json').exists(),'unregistered replay')
    runtime = lab.LuaRuntime()
    records = {}
    for key,tick in spec['cases'].items():
        w = stage.reference(key,tick,runtime)
        origin = sha256(w.x[tick-2:tick].tobytes()+w.tcp[tick-1].tobytes()).hexdigest()
        profiles = {}
        records[key] = dict(origin=origin,profiles=profiles)
        for k in LEVELS:
            profiles[str(k)] = {mode:simulate(w,tick,k,mode) for mode in DIRECTIONS}
            print('mechanics',key,k,flush=True)
        a,b = [profiles[str(k)]['hold']['rows'] for k in LEVELS]
        check(a==b[:len(a)] and not a[-1]['alarms'] and not b[-1]['alarms'],'different matched holds')
    check(plan()==spec,'changed simulation')
    emit(OUT/'traces.json',records)
    emit(OUT/'lock.json',lock())
    print('seal',sha(OUT/'lock.json'),flush=True)


def moments(k):
    return dict(peak=2*k,return_pose=4*k,after_six=4*k+6,after_twelve=4*k+12)


def verdict(row):
    for key in ('loaded','park','stage'):
        old.validate(row[key])
    status = dict(park=row['park']['full']['action']=='in_band',
                  **{k:v['action']=='in_band' for k,v in row['loaded'].items()})
    return dict(step=row['step'],loaded=row['loaded'],park=row['park']['full'],stage=row['stage']['full'],
                required=status,normal=all(status.values()))


def classify(record,k):
    seq = record['rows']
    check(len(seq)<=4*k+HOLD and [x['step'] for x in seq]==list(range(1,len(seq)+1)) and
          not any(x['alarms'] for x in seq[:-1]) and (seq[-1]['alarms'] or len(seq)==4*k+HOLD),
          'continued after alarm')
    seen = {m:verdict(seq[t-1]) for m,t in moments(k).items() if t<=len(seq) and not seq[t-1]['alarms']}
    return dict(steps=len(seq),maximum_error_mm=record['maximum_error_mm'],alarms=seq[-1]['alarms'],
                min_deep=[min(x[a]['deep'] for x in seq) for a in ARMS],
                min_kept=[min(len(x[a]['retained']) for x in seq) for a in ARMS],
                max_drift_mm=[max(x[a]['drift_mm'] for x in seq) for a in ARMS],observed=seen)


def summarize(rows,spec):
    check(list(rows)==list(spec['cases']) and all(list(c['profiles'])==list(map(str,LEVELS))
          and len(c['origin'])==64 for c in rows.values()),'missing replay')
    groups = {}
    for k in LEVELS:
        seq = [c['profiles'][str(k)] for c in rows.values()]
        check(all(list(x)==list(DIRECTIONS) for x in seq),'missing intervention')
        bucket = groups[str(k)] = {}
        for name in DIRECTIONS:
            data = [x[name] for x in seq]
            count = {t:dict(observed=0,normal=0,abnormal=0) for t in moments(k)}
            for x in data:
                check(0<=x['maximum_error_mm']<1.e-6 and 0<x['steps']<=4*k+HOLD
                      and (x['alarms'] or (min(x['min_deep'])>=2 and min(x['min_kept'])>=3
                      and max(x['max_drift_mm'])<.15 and x['steps']==4*k+HOLD))
                      and list(x['observed'])==[t for t,i in moments(k).items()
                          if i<x['steps'] or (i==x['steps'] and not x['alarms'])],'incorrect alarm handling')
                for m,v in x['observed'].items():
                    old.validate(v['loaded'])
                    required = dict(park=v['park']['action']=='in_band',
                                    **{a:b['action']=='in_band' for a,b in v['loaded'].items()})
                    check(v['step']==moments(k)[m] and required==v['required']
                          and v['normal']==all(required.values()),'different material assessment')
                    count[m]['observed'] += 1
                    count[m]['normal' if v['normal'] else 'abnormal'] += 1
            alarms = [x['alarms'] for x in data if x['alarms']]
            bucket[name] = dict(counts=count,alarms=alarms,completed=len(data)-len(alarms))
        check(bucket['hold']['completed']==len(seq),'failed hold')
    flat = [v for c in rows.values() for seq in c['profiles'].values() for v in seq.values()]
    metrics = {}
    for m in moments(LEVELS[0]):
        seen = [x['observed'][m] for x in flat if m in x['observed']]
        metrics[m] = dict(n=len(seen),normal=sum(x['normal'] for x in seen),
                          abnormal=sum(not x['normal'] for x in seen))
    return dict(profiles=groups,materials=metrics,cases=len(rows),origins=len({x['origin'] for x in rows.values()}),
        comparisons=len(flat),completed=sum(not x['alarms'] for x in flat),
        max_prefix_error_mm=max(x['maximum_error_mm'] for x in flat),authority=False,qualification=False,
        new_trials=0,autonomous_completions=0)


def score(pin):
    spec = plan()
    check(sha(OUT/'lock.json')==pin and lock()==read(OUT/'lock.json') and read(OUT/'start.json')==spec
          and not (OUT/'scores.json').exists(),'unsealed mechanical replay')
    traces = read(OUT/'traces.json')
    rows = {n:dict(origin=r['origin'],profiles={k:{m:classify(v,int(k)) for m,v in group.items()}
            for k,group in r['profiles'].items()}) for n,r in traces.items()}
    result = summarize(rows,spec)
    check(read(OUT/'lock.json')==lock() and plan()==spec,'changed replay')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--start',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    opt = parser.parse_args()
    if opt.start:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    elif opt.predict:
        predict(opt.predict)
    else:
        score(opt.score)
