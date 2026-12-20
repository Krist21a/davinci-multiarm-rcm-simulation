"""Counterfactual bilateral unloading on sealed optical warnings, using the original PBD."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_bilateral_warning_audit as parent
import phase4_warning_response as eye
import phase4_outward_contact as native
from phase4_bilateral_warning_audit import ROOT,HOME,DATA,read,sha,check,emit,lock,material,fixed,SLOTS
from phase4_outward_contact import lab,INDEX,ARMS

ID = 'phase4_warning_response_v1'
OUT = DATA/ID
BASE = '82316dc713f81a2199793b7eede724ac051fd9f2d5e27182fb3e268e8836118d'
ERRORS = {'nominal':(0,0),**{f'{a}_{b}':(a,b) for a,b in product((-10,10),repeat=2)}}


def plan():
    p,q = HOME/parent.ID,parent.OUT
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==BASE==sha(q/'summary.json') and s['lock']==sha(p/'lock.json')
          ==sha(q/'lock.json') and lock(q)==read(q/'lock.json') and read(q/'start.json')==parent.plan(),
          'different optical observations')
    paths = [Path(__file__),*(Path(m.__file__) for m in (eye,eye.reader,parent,native,lab,material,
             lab.policy,lab.policy.geometry,lab.specimen,lab.simtools)),lab.LUA,
             lab.specimen.TISSUE/'tissue.lua',lab.specimen.TISSUE/'bilateral_contact_v1.lua']
    return dict(id=ID,parent=BASE,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                physical=lab.PHYSICS,groups=[*parent.prior.PINS,*parent.EXTRA],slots=list(SLOTS),
                modes=list(eye.MODES),errors_um={k:list(v) for k,v in ERRORS.items()},
                authority=False,qualification=False,independent_trials=0,
                design='Retrospective after reviewing the alert pattern. Freeze first-alert plans '
                'from the 48 optical sequences including 38 with no alert. No selection by material. '
                'Require the complete measured reference history to reproduce to 1e-6 mm, including '
                'contact counts and retained points. From first alert compare no motion, equal sharing, '
                'only alerting sides and independent signed unloading. Equal and independent match '
                'total travel. Apply eight alternating single-hand updates of at most 0.05 mm each '
                'held for two steps, followed by one stationary step. Cross nominal with all four '
                'signed 10 micron endpoint errors on active hands only, scaled along each trajectory. '
                'Duplicate inactive-hand corners retained. Stop at first original alarm. Check all '
                'three loaded widths and park-relative full width at both final ticks. Select for '
                'further screening only if all independent cases pass at nominal and all corners, '
                'no alarms and nominal passes exceed equal. No physical state enters the hypothesis. '
                'No new rendered frames, IK, control authorization, continued stopped trial or release.')


def predict(cfg):
    obs = read(parent.OUT/'predictions.json')
    rows = {}
    for group in cfg['groups']:
        for slot in SLOTS:
            queue = obs[group][slot]['samples']
            pred = eye.forecast(queue,fixed.RADII,fixed.LIMITS)
            seen = queue if pred is None else queue[:pred['index']+1]
            rows[group+'/'+slot] = dict(samples=seen,pred=pred)
    check(plan()==cfg and sum(r['pred'] is not None for r in rows.values())==10,'changed alert pattern')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def perturb(pred,mode,key):
    delta = np.array(pred['steps'][mode],float)
    distance = np.asarray(pred['mm'][mode])
    error = np.array(ERRORS[key],float)/1000.
    ratio = 1.+np.divide(error,distance,out=np.zeros(2),where=distance>0.)
    moves = delta*ratio
    check(moves.shape==(8,2) and np.isfinite(moves).all() and np.min(moves)>=0. and
          np.max(moves)<=.05 and np.all((moves>0.).sum(axis=1)<=1) and
          np.allclose(moves.sum(0),distance+np.where(distance>0.,error,0.),atol=1.e-12,rtol=0.),
          'unbudgeted movement')
    return np.vstack((np.repeat(moves.cumsum(0),2,axis=0),moves.sum(0)))


def profile(w,travel):
    before = w.tcp[353:366]
    after = np.repeat(before[-1:],17,axis=0)
    after[:,:,:,3] += .001*travel[:,:,None]*np.array([1.,-1.])[None,:,None]*w.u
    poses = np.concatenate((before,after))
    history = []
    visible = {}
    for sample,xyz in w.simulate(poses):
        t = 353+sample['step']
        if t<=366:
            check(np.max(np.linalg.norm(w.x[t-1]-xyz,axis=2))<1.e-9 and not sample['alarms'],
                  'changed pre-intervention history')
        if t in (366,374,382,383):
            spans = material.spans(w.x[143],xyz)
            spans['change'] = material.spans(w.x[INDEX],xyz)['full']
            visible[str(t)] = spans
        history.append(sample)
    end = 353+len(history)
    return dict(end=end,alarms=history[-1]['alarms'],widths=visible,
                max_slip=max(r[a]['drift_mm'] for r in history for a in ARMS),
                min_deep=min(r[a]['deep'] for r in history for a in ARMS),
                min_kept=min(len(r[a]['retained']) for r in history for a in ARMS),
                goal=travel[-1].tolist(),actual=travel[end-367].tolist() if end>366 else [0.,0.])


def replay(rows):
    runtime = lab.LuaRuntime()
    for key,r in rows.items():
        pred = r['pred']
        if pred is None:
            continue
        name,slot = key.split('/')
        src = HOME/name/'field'
        check(sha(src/'scores.json')==read(src/'summary.json')['scores'],'changed actuator witness')
        original = read(src/'scores.json')[slot]['field']
        tick = original['hd'][pred['index']]
        check(tick['tick']==366 and tick['digest']==pred['images'][3] and
              not pred['authority'] and 'steps' in pred,'unmatched or inactive alert')
        w = lab.Replay(key,runtime)
        control = native.evaluate(w,w.tcp[353:],original['deep_trace'])
        check(len(control['trace'])==30 and not control['trace'][-1]['alarms'],'invalid control')
        r.update(error_mm=control['max_node_mm'],origin=sha256(w.x[:353].tobytes()).hexdigest(),
                 state=sha256(w.x[364:366].tobytes()+w.tcp[365].tobytes()).hexdigest())
        # Identical paths have identical initial state, model, and clock in this replay.
        seen = {}
        r['profiles'] = {}
        for mode in eye.MODES:
            group = r['profiles'][mode] = {}
            for k in ERRORS:
                travel = perturb(pred,mode,k)
                digest = sha256(travel.tobytes()).hexdigest()
                if digest not in seen:
                    seen[digest] = profile(w,travel)
                group[k] = dict(seen[digest],path=digest)
        print(key,len(seen),flush=True)


def passed(x):
    return bool(x['end']==383 and not x['alarms'] and all(
        z['action']=='in_band' for t in ('382','383') for z in x['widths'][t].values()))


def summarize(rows):
    check(list(rows)==[g+'/'+s for g in [*parent.prior.PINS,*parent.EXTRA] for s in SLOTS],'missing slots')
    active = []
    for r in rows.values():
        p = r['pred']
        check(eye.forecast(r['samples'],fixed.RADII,fixed.LIMITS)==p,'changed signed response')
        if p is None:
            check('profiles' not in r,'unsolicited response')
            continue
        active.append(r)
        check(not p['authority'] and r['error_mm']<1.e-6 and list(r['profiles'])==list(eye.MODES)
              and sum(p['mm']['equal'])==sum(p['mm']['independent']),'changed control or travel')
        for mode,group in r['profiles'].items():
            check(list(group)==list(ERRORS),'missing corner')
            for k,v in group.items():
                path = perturb(p,mode,k)
                t = v['end']
                check(366<t<=383 and v['goal']==path[-1].tolist() and v['actual']==path[t-367].tolist()
                      and sha256(path.tobytes()).hexdigest()==v['path'] and
                      (v['alarms'] or (t==383 and v['max_slip']<.15 and v['min_deep']>=2 and v['min_kept']>=3))
                      and list(v['widths'])==[str(i) for i in (366,374,382,383) if i<=t],
                      'unverified profile or incomplete end')
                for w in v['widths'].values():
                    check(list(w)==['left','right','full','change'] and all(
                        parent.prior.action(y['mm'],y['mad'])==y['action'] for y in w.values()),
                        'changed classification')
    stats = {}
    for mode in eye.MODES:
        nominal = [r['profiles'][mode]['nominal'] for r in active]
        cases = [r['profiles'][mode][k] for r in active for k in ERRORS if k!='nominal']
        stats[mode] = dict(nominal=sum(map(passed,nominal)),corners=sum(map(passed,cases)),
                           alarms=sum(bool(r['alarms']) for r in nominal+cases),
                           max_slip_mm=max(r['max_slip'] for r in nominal+cases),
                           unique_paths=len({(r['state'],x['path']) for r in active
                                             for x in r['profiles'][mode].values()}))
    z = stats['independent']
    eligible = z['nominal']==len(active)>stats['equal']['nominal'] and z['corners']==4*len(active) and not z['alarms']
    return dict(sequences=len(rows),alerted=len(active),origins=len({r['origin'] for r in active}),
                states=len({r['state'] for r in active}),comparisons=20*len(active),results=stats,
                unique_paths=len({(r['state'],x['path']) for r in active
                                  for g in r['profiles'].values() for x in g.values()}),
                eligible=eligible,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed or repeated')
    rows = read(OUT/'predictions.json')
    replay(rows)
    summary = summarize(rows)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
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
