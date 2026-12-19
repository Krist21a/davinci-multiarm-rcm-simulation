"""Matched native PBD perturbation and reversal within the same twelve support ticks."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_return_transfer as previous
import phase4_third_challenge as challenge
import phase4_post_relief as relief
from phase4_return_transfer import ROOT,HOME,DATA,sha,emit,read,check,lock,run,material
from phase4_post_relief import lab

ID = 'phase4_return_response_v1'
OUT = DATA/ID
PIN = 'df021784da0939e4e81daed30d4d2cb8ed12d8e78dbbb85977e09e45af55cf90'
BASE = 'phase4_visual_resume_v16'
OUTWARD = {'hold':[0,0],'left_out':[75,0],'right_out':[0,75],'both_out':[75,75]}
INWARD = {'stay':[0,0],'left':[75,0],'right':[0,75],'equal':[37.5,37.5],'double':[75,75]}


def plan():
    p = previous.OUT
    report = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN==sha(HOME/previous.ID/'summary.json')
          and report['lock']==sha(p/'lock.json') and lock(p)==read(p/'lock.json')
          and report['scores']==sha(p/'scores.json') and read(p/'start.json')==previous.plan(),
          'unbound optical probe')
    q = HOME/BASE
    check(sha(q/'resume/summary.json')==challenge.GROUPS[BASE][1] and
          read(q/'resume/summary.json')['physical']==sha(q/'lock.json')==sha(DATA/BASE/'lock.json')
          and challenge.adapter()==relief.ThirdReturn.read_text('utf8'),'unbound replay')
    paths = [Path(__file__),lab.LUA,*(Path(m.__file__) for m in
            (challenge,lab,lab.specimen,lab.policy,relief,material,previous))]
    return dict(id=ID,parent=PIN,base=sha(q/'lock.json'),cases=list(run.SLOTS),out_um=OUTWARD,
        in_um=INWARD,inputs={k.relative_to(ROOT).as_posix():sha(k) for k in paths},solver=lab.PHYSICS,
        adapter=sha256(challenge.adapter().encode()).hexdigest(),
        authority=False,qualification=False,independent_trials=0,
        design='First reproduce all 12 static contact ticks after verified third park. For every V16 '
        'start apply all four outward conditions then all five returns, including inappropriate '
        'interventions on static controls. Three paired transactions each way, at most 25 microns '
        'per side per two ticks. Assess both middle and both final ticks on three original width '
        'tests. Count all contact failures, new narrowing, worst slip and motion of the slit front '
        'relative to the unperturbed control. No image, live actuation, changed solver or cut.')


def poses(start,u,order,mode):
    check(order in OUTWARD and mode in INWARD and start.shape==(2,3,4)
          and np.isfinite(start).all() and u.shape==(3,) and abs(np.linalg.norm(u)-1.)<1.e-7
          and (start[1,:,3]-start[0,:,3])@u>0.,'invalid test')
    out,back = np.asarray(OUTWARD[order]),np.asarray(INWARD[mode])
    travel = np.vstack([np.linspace(0*out,out,4)[1:],np.linspace(out,out-back,4)[1:]])
    check(np.abs(np.diff(np.vstack([[0.,0.],travel]),axis=0)).max()<=25.,'motion cap')
    path = np.broadcast_to(start,(12,2,3,4)).copy()
    path[:,:,:,3] += 1.e-6*np.repeat(travel,2,axis=0)[:,:,None]*np.outer([-1.,1.],u)
    return path


def simulate(world,order,mode):
    trace = []
    with patch.object(lab,'LUA',relief.ThirdReturn):
        for item,x in world.simulate(poses(world.start,world.u,order,mode)):
            i = item['step']
            trace.append(dict(step=i,alarms=item['alarms'],slip=[item[a]['drift_mm'] for a in lab.ARMS],
                retained=[len(item[a]['retained']) for a in lab.ARMS],deep=[item[a]['deep'] for a in lab.ARMS],
                spans=material.spans(world.x[143],x),
                opening=1000.*float(np.median(np.linalg.norm(x[4:8,12]-x[4:8,11],axis=1))),
                centre_mm=(1000.*(x[7,11:13]-world.x[world.idx+i,7,11:13]).mean(0)).tolist()))
    return trace


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    runtime = lab.LuaRuntime()
    cases = {}
    for n in cfg['cases']:
        world = challenge.ThirdPark(BASE+'/'+n,runtime,463)
        baseline = challenge.simulate(world,'hold')
        trials = {o:{m:simulate(world,o,m) for m in INWARD} for o in OUTWARD}
        seed = world.record['monitor'][world.idx]
        support = lab.policy.supports(world.x[world.idx],seed['contacts'],world.u,world.v,.000575)
        initial = dict(step=0,alarms=[],spans=material.spans(world.x[143],world.x[world.idx]),
            centre_mm=[0.,0.,0.],opening=1000.*float(np.median(np.linalg.norm(
                world.x[world.idx,4:8,12]-world.x[world.idx,4:8,11],axis=1))),
            slip=[seed['health'][a]['drift_mm'] for a in lab.ARMS],
            retained=[len(world.kept[a]) for a in lab.ARMS],
            deep=[len(support[a]) for a in lab.ARMS])
        cases[n] = dict(origin=world.origin,initial=initial,error=baseline['maximum_error_mm'],trials=trials)
        print('matched',n,flush=True)
    check(cfg==plan(),'changed source')
    emit(OUT/'predictions.json',cases)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(x):
    check(0.<=x['error']<1.e-6 and list(x['trials'])==list(OUTWARD),'unverified controls')
    scores = {}
    for o,grp in x['trials'].items():
        check(list(grp)==list(INWARD),'incomplete returns')
        rows = scores[o] = {}
        for m,t in grp.items():
            check(t[:6]==grp['stay'][:6] and 1<=len(t)<=12 and
                  (len(t)==12 or t[-1]['alarms']),'different disturbance')
            # Same clock-independent contact and width guard as the third-return study.
            r = relief.grade(dict(error_mm=x['error'],trace=[x['initial'],*t]))
            rows[m] = dict(middle=[q['spans'] for q in t[4:6]],final=r['final'],alarms=r['alarms'],
                ticks=r['ticks'],restored=r['restored'],contacts=r['contacts'],new_pull=r['new_pull'],
                max_slip_mm=r['max_slip_mm'],centre_mm=r['centre_mm'],min_deep=r['min_deep'],
                min_retained=r['min_retained'])
    return dict(origin=x['origin'],error=x['error'],trials=scores)


def summarize(rows,cfg):
    check(list(rows)==cfg['cases'] and cfg['out_um']==OUTWARD and cfg['in_um']==INWARD,'wrong cases')
    for case in rows.values():
        check(0.<=case['error']<1.e-6 and list(case['trials'])==list(OUTWARD),'unmatched controls')
        for grp in case['trials'].values():
            check(list(grp)==list(INWARD),'missing return')
            for r in grp.values():
                check(r['contacts']==(not r['alarms'] and r['ticks']==12) and
                      (not r['contacts'] or r['max_slip_mm']<.15 and r['min_deep']>=2 and r['min_retained']>=3)
                      and r['middle']==grp['stay']['middle'] and r['restored']==(r['contacts'] and
                      len(r['final'])==2 and all(v['action']=='in_band' for x in r['final'] for v in x.values())),
                      'invalid result')
    tests = {}
    for o in OUTWARD:
        part = [c['trials'][o] for c in rows.values()]
        both = {a:sum(len(g['stay']['middle'])==2 and all(q[a]['action']=='overstretch_veto'
                for q in g['stay']['middle']) for g in part) for a in material.STATIONS}
        modes = {}
        for m in INWARD:
            seq = [g[m] for g in part]
            modes[m] = dict(contacts=sum(r['contacts'] for r in seq),restored=sum(r['restored'] for r in seq),
                pull=sum(r['new_pull'] for r in seq),max_drift_mm=max(r['max_slip_mm'] for r in seq),
                max_centre_mm=max(r['centre_mm'] for r in seq))
        tests[o] = dict(over=both,modes=modes)
    return dict(profiles=len(rows)*len(OUTWARD)*len(INWARD),starts=len({c['origin'] for c in rows.values()}),
                tests=tests,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed or repeated')
    rows = {n:grade(x) for n,x in read(OUT/'predictions.json').items()}
    s = summarize(rows,cfg)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed source')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected seal')
        score(cfg,sys.argv[2])
