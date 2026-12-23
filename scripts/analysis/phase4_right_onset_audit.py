"""Controlled first-request comparison, never connected to the optical controller."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_first_sliding as previous
import phase4_right_onset as motion
import phase4_pull_cadence as physical
from phase4_first_sliding import lab,trial,ROOT,HOME,DATA,read,sha,check,emit,lock,ARMS

ID = 'phase4_right_onset_v1'
OUT = DATA/ID
PIN = '383ae2d7aea114b3d56be3fc3d46fb3d8fafc3e61fba5d91510c9fec7fc81b4b'
PROFILES = ('original','uniform','ramp')
PATHS = ('residual','ideal')


def plan(pin):
    p = HOME/previous.ID
    check(sha(p/'summary.json')==pin==PIN==sha(previous.OUT/'summary.json')
          and read(p/'summary.json')['scores']==sha(p/'scores.json')
          and read(p/'start.json')==previous.plan(previous.PIN),'unexpected prior')
    return dict(id=ID,source=PIN,physics=lab.PHYSICS,authority=False,qualification=False,
        independent_trials=0,inputs={f.relative_to(ROOT).as_posix():sha(f) for f in
        [Path(__file__),*(Path(m.__file__) for m in (motion,physical,previous,lab))]},
        design='Four matched V4 starts. Compare original against equal endpoint uniform and ramp '
        'on right only. Defer two of twelve increments to the next independently authorized '
        'group. Compare the first group only, through stationary tick 440. Hold V4 pose residuals '
        'fixed, then repeat without them. Verify complete original replay with residuals. '
        'Require both paths on all four to finish without alarms and all three physical spans '
        'to remain in the pull class. Require strictly lower worst peak right safety drift '
        'within each path vs original. Rank eligible by worst peak across both paths, then '
        'uniform first. A selection warrants a separate optical test only. No eligibility means '
        'no promotion. No optical acceptance, recovery or generalization follows from replay.')


def schedule():
    p = HOME/trial.ID/'audit'
    check(sha(p/'scores.json')==read(p/'summary.json')['scores'] and
          sha(p/'summary.json')==previous.reference.PIN,'missing optical evidence')
    rows = {}
    for n,row in read(p/'scores.json').items():
        raw = row['observation']
        choice = raw['first']['first_mm']
        v = raw['gates'][0]['decision']
        estimate = raw['allocation']['estimate']
        check(row['verified'] and v['allowed'] and v['reason']=='pull'
              and v['verdict']['micro_m']==[.00015]*4 and choice==[x*12./30. for x in estimate['mm']],
              'unexpected original request')
        seq = {}
        for mode in PROFILES:
            full = motion.baseline(estimate) if mode=='original' else motion.steps(estimate,mode)
            first = full[:12]
            check([t for t,_ in first]==list(range(415,439,2)) and
                  all(sum(z[j] for _,z in first)*1000.<=choice[j]+1.e-12 for j in range(2)),
                  'changed initial grant')
            seq[mode] = [list(z) for _,z in first]
        rows[n] = seq
    check(len(rows)==4,'missing trajectory')
    return rows


def predict(pin):
    cfg = plan(pin)
    seq = schedule()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(seq=seq))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def prescribed(w,seq,mode,path):
    def delta(k):
        x = np.cumsum(np.asarray(seq[k]),axis=0)*[-1.,1.]
        return x[np.minimum(np.arange(25)//2,11),:,None]*w.u
    poses = w.tcp[353:440].copy()
    if path=='ideal':
        poses[-25:] = w.tcp[414]
        poses[-25:,:,:,3] += delta(mode)
    else:
        poses[-25:,:,:,3] += delta(mode)-delta('original')
    return poses


def compare(w,seq,mode,path):
    vals = []
    peak = 0.
    poses = prescribed(w,seq,mode,path)
    for item,x in w.simulate(poses):
        t = item['step']+353
        if t<=415 or (mode,path)==('original','residual'):
            peak = max(peak,previous.verified(w,t,item,x))
        if t>=415:
            vals.append(dict(t=t,alarms=item['alarms'],**{k:item[k] for k in ARMS}))
    return dict(verified_error_mm=peak,samples=vals,spans=physical.spans(w.x[143],x))


def describe(r):
    q = r['samples']
    check([v['t'] for v in q]==list(range(415,q[-1]['t']+1)) and q[-1]['t']<=440 and
          not any(v['alarms'] for v in q[:-1]) and (q[-1]['alarms'] or q[-1]['t']==440) and
          r['verified_error_mm']<1.e-6 and set(r['spans'])==set(physical.STATIONS),'missing samples')
    for a in ARMS:
        for v in q:
            c = v[a]
            check(0.<=c['drift_mm'] and set(c['retained'])<=set(c['active']) and
                  (v['alarms'] or (c['drift_mm']<.15 and len(c['retained'])>=3 and c['deep']>=2)),
                  'unreported alarm')
    pulls = all(v['action']=='would_pull' and v['mm']>.12 and v['mad']<=.15 for v in r['spans'].values())
    right = [v['psm3'] for v in q]
    return dict(valid=not q[-1]['alarms'] and pulls,peak_mm=max(c['drift_mm'] for c in right),
        left_mm=max(v['psm1']['drift_mm'] for v in q),retained=min(len(c['retained']) for c in right),
        losses=len(set(right[0]['active'])-set.intersection(*(set(c['active']) for c in right))),
        end=q[-1]['t'],alarms=q[-1]['alarms'],pulls=pulls)


def summarize(rows):
    check(list(rows)==list(schedule()) and all(list(v)==list(PROFILES) and
          all(list(rr)==list(PATHS) for rr in v.values()) for v in rows.values()),'lost comparison')
    details = {m:{p:{n:describe(r[m][p]) for n,r in rows.items()} for p in PATHS} for m in PROFILES}
    peaks = {m:{p:max(x['peak_mm'] for x in a.values()) for p,a in b.items()} for m,b in details.items()}
    valid = {m:all(x['valid'] for a in b.values() for x in a.values()) for m,b in details.items()}
    eligible = [m for m in PROFILES[1:] if valid[m] and
                all(peaks[m][p]<peaks['original'][p] for p in PATHS)]
    chosen = min(eligible,key=lambda m:max(peaks[m].values()),default=None)
    return dict(peaks=peaks,valid=valid,eligible=eligible,selected=chosen,details=details,
        authority=False,qualification=False,independent_trials=0)


def score(pin):
    seq = schedule()
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and
              read(OUT/'start.json')==plan(PIN) and read(OUT/'predictions.json')==dict(seq=seq)
              and not (OUT/'scores.json').exists(),'unregistered comparison')
    verify()
    runtime = lab.LuaRuntime()
    rows = {}
    for n,v in seq.items():
        w = lab.Replay(trial.ID+'/'+n,runtime)
        rows[n] = {m:{p:compare(w,v,m,p) for p in PATHS} for m in PROFILES}
        print(n,flush=True)
    s = summarize(rows)
    verify()
    emit(OUT/'scores.json',dict(rows=rows))
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected input seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
