"""Match signed real actuator traces to the prescribed-translation prediction after optical sealing."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import run_phase4_right_lead_v1 as exp
import phase4_right_lead_audit as audit
import phase4_return_shares as forecast
from phase4_return_shares import cadence,lab,ARMS,ROWS,check,read,sha,emit,HOME,ROOT,DATA

OUT = exp.OUT/'effect'
OLD = exp.control
START = 464


def plan():
    cfg = read(exp.SPEC)
    prior = HOME/forecast.ID
    check(sha(exp.SPEC)==exp.PIN and cfg['inherit']==OLD.ID and cfg['prefix_steps']==START and
          cfg['parents'][forecast.ID]==sha(prior/'summary.json')==sha(forecast.OUT/'summary.json') and
          read(prior/'summary.json')['scores']==sha(prior/'scores.json')==sha(forecast.OUT/'scores.json') and
          read(prior/'start.json')==forecast.plan(),'unverified forecast')
    files = [Path(__file__),exp.SPEC]+[Path(m.__file__) for m in
             (audit,exp,forecast,lab,lab.policy,cadence,exp.lead,audit.dual)]
    return dict(id=exp.ID,baseline=OLD.ID,physical=cfg['physical'],scores=cfg['scores'],
        forecast=sha(prior/'scores.json'),inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        slots=list(exp.SLOTS),origin=START,exposures=read(prior/'start.json')['cases'],
        design='Check all four optical and physical prefixes through the last pre-intervention view. '
        'Report every outcome and stop. For the three actual returns check measured increments, '
        'deep and retained contact minima, maximum drift, lateral seam motion, material labels and '
        'restart. Compare mechanical minima only on common steps from 465 through the earlier '
        'of both endpoints. Report full prediction matches only at the forecast horizon. '
        'Count mechanical histories once. No new control authority or independent trial credit.',
        qualification=False,independent_trials=0)


def verify(module,pin):
    root = module.OUT
    p,q = root/'dual',root/'recovery'
    a,b = read(p/'summary.json'),read(q/'summary.json')
    check(pin==sha(p/'summary.json') and a['scores']==sha(p/'scores.json')
          and a['lock']==sha(p/'lock.json') and a['recovery_pin']==sha(q/'summary.json')
          and b['scores']==sha(q/'scores.json') and b['physical']==sha(root/'lock.json')
          and b['lock']==sha(q/'lock.json') and module.seal()==read(root/'lock.json'),
          'incomplete or changed run')
    rows = read(p/'scores.json')
    check(a==dict(audit.dual.summarize(rows),lock=a['lock'],scores=a['scores'],recovery_pin=a['recovery_pin']),
          'inconsistent dual score')
    return rows,read(q/'scores.json')


def trace(module,name):
    root = module.OUT
    files = read(root/'lock.json')
    def path(key):
        return audit.dual.evidence(root/name,files,key)
    r = read(path('result.json'))
    with np.load(path('support.npz'),allow_pickle=False) as z:
        w = SimpleNamespace(x=z['nodes'],tcp=z['tcp'],u=z['u'],v=z['v'],r=r)
    check(len(w.x)==len(w.tcp)==len(r['monitor']),'different physical histories')
    return w


def contact(w,end):
    records = w.r['monitor'][START:end]
    check(len(records)==end-START>0 and w.r['effective_grip']['layer_m']==.000575,'wrong contact interval')
    deep = [lab.policy.supports(w.x[i],r['contacts'],w.u,w.v,.000575) for i,r in enumerate(records,START)]
    return dict(deep=[min(len(x[a]) for x in deep) for a in ARMS],
        retained=[min(len(x['health'][a]['retained']) for x in records) for a in ARMS],
        slip=[max(x['health'][a]['drift_mm'] for x in records) for a in ARMS],
        stable=all(r['health'][a]['state']=='stable' for r in records for a in ARMS))


def endpoint(row):
    return {k:row[k] for k in ('steps','error','restarted','closures','lost','off_axis','verified',
                               'withdrawn','released','exact')}


def compare(name,a,b,rec,projected,ticks):
    x,y = (trace(m,name) for m in (OLD,exp))
    h = sha256(y.x[462:464].tobytes()+y.tcp[463].tobytes()).hexdigest()
    check(b['prefix']['matched'] and b['prefix']['steps']==START and len(x.x)==a['steps'] and
          len(y.x)==b['steps'] and np.array_equal(x.x[:START],y.x[:START])
          and np.array_equal(x.tcp[:START],y.tcp[:START]),'unmatched pair')
    count = rec['movement']['leading_pairs']
    row = dict(state=h,baseline=endpoint(a),observed=endpoint(b),leading_pairs=count,
               images=b['prefix']['images'],readings=b['prefix']['comparisons'])
    if projected is None:
        check(not count and a['steps']==b['steps']==START and row['baseline']==row['observed']
              and not ticks,'control changed before intervention')
        return row
    check(projected['state']==h and count>=3 and ticks[-1]==len(x.x),'unmatched initial condition')
    end = min(len(x.x),len(y.x))
    check(end>=482,'incomplete return')
    left,right = contact(x,end),contact(y,end)
    predicted = projected['profiles']['right_pulse']
    equal = projected['profiles']['equal']
    full = end==ticks[-1]
    if full:
        check(left['deep']==equal['deep'] and left['retained']==equal['retained']
              and np.max(np.abs(np.subtract(left['slip'],equal['slip'])))<1.e-6,'unmatched control mechanics')
    actual = 1000.*((y.tcp[464:482:2,:,:,3]-y.tcp[463,:,:,3])@y.u)*[-1.,1.]
    change = y.x[START:end]-x.x[START:end]
    offsets = 500.*((change[:,list(ROWS),11]+change[:,list(ROWS),12])@y.u)
    mismatch = float(np.max(abs(actual-predicted['travel'])))
    check(np.isfinite(offsets).all() and mismatch<=.02,'different direction or waypoint')
    frames = {}
    for t in ticks:
        if t>end:
            continue
        f,g = cadence.geometry(x,x.x[t-1]),cadence.geometry(y,y.x[t-1])
        def labels(v):
            return [v['spans'][k]['action'] for k in cadence.STATIONS]
        check(labels(f)==labels(equal['frames'][str(t)]),'changed material reference')
        frames[str(t)] = dict(control=f,observed=g,shift_mm=offsets[t-465].tolist(),
            unchanged=labels(f)==labels(g),forecast_match=labels(g)==labels(predicted['frames'][str(t)]),
            joint_improvement=bool(g['rms_mm'][0]<f['rms_mm'][0] and
                                   all(g['rms_mm'][j]<=f['rms_mm'][j] for j in (1,2))))
    row.update(end=end,full=full,measured=actual.tolist(),maximum_path_error_mm=mismatch,
        peak_shift_mm=float(abs(offsets[:18]).max()),control=left,live=right,
        forecast_deep=predicted['deep'],forecast_retained=predicted['retained'],
        forecast_contact=bool(full and right['deep']==predicted['deep']
                              and right['retained']==predicted['retained']),
        improved=right['deep'][0]>left['deep'][0],frames=frames)
    return row


def summarize(rows):
    check(list(rows)==list(exp.SLOTS),'missing real attempts')
    pairs = [x for x in rows.values() if x['leading_pairs']]
    check(len(pairs)==3 and all(x['leading_pairs']>=3 and x['end']>=482 and
          x['improved']==(x['live']['deep'][0]>x['control']['deep'][0]) and
          x['forecast_contact']==bool(x['full'] and x['live']['deep']==x['forecast_deep'] and
          x['live']['retained']==x['forecast_retained']) for x in pairs),'incorrect pairing')
    frames = [z for x in pairs for z in x['frames'].values()]
    def total(k,group='observed'):
        return sum(x[group][k] for x in rows.values())
    return dict(attempts=len(rows),returns=len(pairs),histories=len({p['state'] for p in pairs}),
        matched_images=sum(x['images'] for x in rows.values()),matched_readings=sum(x['readings'] for x in rows.values()),
        full_windows=sum(p['full'] for p in pairs),contact_prediction=sum(p['forecast_contact'] for p in pairs),
        improved=sum(p['improved'] for p in pairs),improved_histories=len({p['state'] for p in pairs if p['improved']}),
        stable=sum(x['live']['stable'] for x in pairs),max_slip_mm=max(max(x['live']['slip']) for x in pairs),
        peak_shift_mm=max(x['peak_shift_mm'] for x in pairs),
        max_path_error_mm=max(x['maximum_path_error_mm'] for x in pairs),
        frames=len(frames),unchanged=sum(z['unchanged'] for z in frames),
        joint_improvement=sum(z['joint_improvement'] for z in frames),
        forecast_labels=sum(z['forecast_match'] for z in frames),
        restarted=total('restarted'),old_restart=total('restarted','baseline'),verified=total('verified'),
        old_verified=total('verified','baseline'),released=total('released'),withdrawn=total('withdrawn'),
        steps=total('steps'),closures=total('closures'),off_axis=total('off_axis'),
        qualification=False,independent_trials=0)


def score(pin,start):
    cfg = plan()
    check(read(OUT/'start.json')==cfg and sha(OUT/'start.json')==start and not (OUT/'scores.json').exists(),
          'unregistered effect study')
    prior = read(HOME/forecast.ID/'scores.json')
    old,_ = verify(OLD,cfg['scores'][1])
    new,proof = verify(exp,pin)
    rows = {}
    for name in exp.SLOTS:
        key = OLD.ID+'/'+name
        rows[name] = compare(name,old[name],new[name],proof[name]['recovery'],prior.get(key),
                             cfg['exposures'].get(key))
    summary = summarize(rows)
    check(plan()==cfg and sha(exp.OUT/'dual/summary.json')==pin and
          read(exp.OUT/'lock.json')==exp.seal(),'changed source')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,start=start,dual=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--start',action='store_true')
    parser.add_argument('--score',nargs=2)
    args = parser.parse_args()
    check(bool(args.start)!=bool(args.score),'choose one stage')
    if args.start:
        cfg = plan()
        check(exp.OUT.is_dir() and not (exp.OUT/'dual/scores.json').exists(),'already scored or missing run')
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',cfg)
        print('seal',sha(OUT/'start.json'),flush=True)
    else:
        score(*args.score)
