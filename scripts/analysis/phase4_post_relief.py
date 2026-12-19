"""Isolated third-return dynamics only. No visual decision, actuator or modification to the solver."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_post_partition as parent
from phase4_post_partition import (DATA,HOME,ROOT,END,POST,GROUPS,CONTROL,material,dual,read,sha,check,emit)
import phase4_contact_checkpoint as lab

ID = 'phase4_post_relief_v1'
OUT = DATA/ID
PIN = '6a846249e57cd92df1a3fc285e578ff7822eb1f7668de2794e8cd1b579479d84'
ADAPTER = lab.LUA
REST = 45
EXTRA = 12
PROFILE = {'hold':[0.,0.],**{side+'_'+str(microns):[fraction*microns/1000,(1.-fraction)*microns/1000]
           for microns in (100,200) for side,fraction in (('left',1.),('equal',.5),('right',0.))}}


class ThirdReturn:
    """Initialize exactly the fourteen removed horizontal and diagonal seam links."""
    @staticmethod
    def read_text(encoding):
        text = ADAPTER.read_text(encoding=encoding)
        check(text.count('a<24*5')==1 and text.count('assert(count==10)')==1,'unexpected snapshot adapter')
        return text.replace('a<24*5','a<24*7').replace('assert(count==10)','assert(count==14)')


def restore(g,n,runtime):
    world = lab.Replay(g+'/'+n,runtime)
    p = DATA/g
    d = read(dual.evidence(p/n,read(p/'lock.json'),'run.json'))
    t,j = d[END]['steps']+8,d[POST]['steps']
    cp = world.record['checkpoints']['visual_step_3_4']
    sample = world.record['monitor'][t-1]
    check(j==t+REST and cp['edges']==dict(prefix_rows=7,farthest_row_end=7,farthest_partial_row_end=7,
          newly_dead_edges=14) and cp['t']==sample['time_s'] and cp['closures']==sample['closures']==3
          and not cp['stats']['torn'] and all(sample['health'][a]['state']=='stable' for a in lab.ARMS)
          and np.array_equal(world.tcp[t-1:j],np.broadcast_to(world.tcp[t-1],world.tcp[t-1:j].shape)),
          'not the stationary third return')
    world.start = world.tcp[t-1].copy()
    state = dict(start=world.start.reshape(2,12).tolist(),x=world.x[t-1].reshape(-1,3).tolist(),
                 previous=world.x[t-2].reshape(-1,3).tolist(),contacts=[sample['contacts'][a] for a in lab.ARMS])
    world.kept = {a:set(sample['health'][a]['retained']) for a in lab.ARMS}
    world.code += 'local after='+lab.simtools.lua(state)+'\nfor k,v in pairs(after) do S[k]=v end\n'
    return world,t,j


def poses(start,u,mm):
    check(start.shape==(2,3,4) and u.shape==(3,) and np.isfinite([*mm,*u]).all()
          and abs(np.linalg.norm(u)-1.)<1.e-6 and list(mm) in PROFILE.values(),'unscheduled inward motion')
    path = np.broadcast_to(start,(REST+EXTRA,2,3,4)).copy()
    scale = np.repeat([1/3,2/3,1.,1.,1.,1.],2)
    direction = np.array([mm[0],-mm[1]])[:,None]*u
    path[REST:,:,:,3] += scale[:,None,None]*direction*.001
    return path


def simulate(world,t,j,mm):
    commands = poses(world.start,world.u,mm)
    err,trace = 0.,[]
    with patch.object(lab,'LUA',ThirdReturn):
        for item,x in world.simulate(commands):
            step = item['step']
            if step<=REST:
                idx = t+step-1
                err = max(err,float(1000.*np.linalg.norm(x-world.x[idx],axis=2).max()))
                ref = world.record['monitor'][idx]
                for a in lab.ARMS:
                    check(sorted(item[a]['active'])==sorted(c['node'] for c in ref['contacts'][a])
                          and item[a]['retained']==sorted(ref['health'][a]['retained'])
                          and abs(item[a]['drift_mm']-ref['health'][a]['drift_mm'])<1.e-6,
                          'different initial contacts')
                check(not item['alarms'] and err<1.e-6,'different closed baseline')
            if step>=REST:
                trace.append(dict(step=step-REST,alarms=item['alarms'],
                    slip=[item[a]['drift_mm'] for a in lab.ARMS],
                    retained=[len(item[a]['retained']) for a in lab.ARMS],
                    deep=[item[a]['deep'] for a in lab.ARMS],spans=material.spans(world.x[143],x),
                    opening=1000.*float(np.median(np.linalg.norm(x[4:8,12]-x[4:8,11],axis=1))),
                    centre_mm=(1000.*(x[7,11:13]-world.x[j-1,7,11:13]).mean(0)).tolist()))
    check(trace and trace[0]['step']==0 and (len(trace)==EXTRA+1 or trace[-1]['alarms']),'short replay')
    return dict(error_mm=err,trace=trace)


def plan():
    p = parent.OUT
    report = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN==sha(HOME/parent.ID/'summary.json') and
          read(p/'lock.json')==parent.lock(p) and report['scores']==sha(p/'scores.json')
          and read(p/'start.json')==parent.plan(),'changed comparison')
    paths = [Path(__file__),ADAPTER,*(Path(m.__file__) for m in (lab,parent,material,lab.policy,lab.specimen))]
    return dict(id=ID,parent=PIN,profiles=PROFILE,cohorts={k:list(v) for k,v in GROUPS.items()},
        solver=lab.PHYSICS,adapter=sha256(ThirdReturn.read_text('utf8').encode()).hexdigest(),
        inputs={k.relative_to(ROOT).as_posix():sha(k) for k in paths},authority=False,qualification=False,
        independent_trials=0,design='Third-cut dynamics in isolation. Rebuild actual node and contact states '
        'at closure, including the 14 removed links. Require original positions and original per-step '
        'active and retained contacts plus drift through all 45 steps of the recorded return before '
        'testing each profile. Extend only the isolated dynamics for twelve ticks with constant grasp. '
        'Hold, move left only, equally, or right only, inward 0.10 and 0.20 mm total in three two-tick '
        'increments followed by six ticks at rest. Require all three loaded widths in band on both final '
        'ticks and every original contact check throughout. Record central displacement, new opposite '
        'alarms, slip and all failures. Compare all four completed V16 controls and both new returns '
        'without counting duplicated mechanical histories as independent. A physical screen cannot '
        'authorize recovery. No simulation step or motion budget change in the live controller.')


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    runtime = lab.LuaRuntime()
    out = {}
    for g,names in GROUPS.items():
        group = out[g] = {}
        for n in names:
            world,t,j = restore(g,n,runtime)
            origin = sha256(world.x[t-2:t].tobytes()+world.start.tobytes()).hexdigest()
            profiles = {k:simulate(world,t,j,mm) for k,mm in PROFILE.items()}
            check(all(r['trace'][0]==profiles['hold']['trace'][0] for r in profiles.values()),
                  'mismatched initial condition')
            group[n] = dict(origin=origin,ticks=[t,j],profiles=profiles)
            print('replayed',g,n,len(profiles),flush=True)
    check(cfg==plan(),'changed replay inputs')
    emit(OUT/'predictions.json',out)
    emit(OUT/'lock.json',parent.lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(profile):
    seq = profile['trace']
    check(0.<=profile['error_mm']<1.e-6 and 1<=len(seq)<=EXTRA+1 and
          [x['step'] for x in seq]==list(range(len(seq))) and not any(x['alarms'] for x in seq[:-1])
          and (len(seq)==EXTRA+1 or seq[-1]['alarms']),'incomplete replay')
    for x in seq:
        check(np.isfinite([*x['slip'],*x['centre_mm'],x['opening']]).all() and
              (x['alarms'] or min(x['deep'])>=2 and min(x['retained'])>=3 and max(x['slip'])<.15)
              and list(x['spans'])==list(material.STATIONS),'undisclosed contact failure')
        for v in x['spans'].values():
            check(np.isfinite([v['mm'],v['mad']]).all() and v['mad']>=0.
                  and v['action']==('dispersion' if v['mad']>.15 else 'would_pull' if v['mm']>.12
                       else 'overstretch_veto' if v['mm']<-.12 else 'in_band'),'different width test')
    ok = not seq[-1]['alarms'] and len(seq)==EXTRA+1
    last = seq[-1]
    return dict(error_mm=profile['error_mm'],ticks=last['step'],alarms=last['alarms'],
                max_slip_mm=max(max(x['slip']) for x in seq),min_deep=min(min(x['deep']) for x in seq),
                min_retained=min(min(x['retained']) for x in seq),first=seq[0]['spans'],
                final=[x['spans'] for x in seq[-2:]],centre_mm=float(np.linalg.norm(last['centre_mm'])),
                opening_change_mm=last['opening']-seq[0]['opening'],contacts=ok,
                new_pull=any(v['action']=='would_pull' for x in seq[1:] for v in x['spans'].values()),
                restored=ok and all(v['action']=='in_band' for x in seq[-2:] for v in x['spans'].values()))


def summarize(rows):
    check(list(rows)==list(GROUPS),'changed cohorts')
    groups = {}
    for g,group in rows.items():
        check(list(group)==list(GROUPS[g]),'changed cases')
        for row in group.values():
            check(row['ticks'][1]-row['ticks'][0]==REST and list(row['profiles'])==list(PROFILE),
                  'missing control or profile')
            for x in row['profiles'].values():
                check(x['first']==row['profiles']['hold']['first'] and x['error_mm']<1.e-6
                      and x['contacts']==(x['ticks']==EXTRA and not x['alarms'])
                      and (not x['contacts'] or x['max_slip_mm']<.15 and x['min_deep']>=2 and x['min_retained']>=3)
                      and x['restored']==(x['contacts'] and len(x['final'])==2 and all(
                          v['action']=='in_band' for t in x['final'] for v in t.values())),'changed outcome')
        data = {}
        for mode in PROFILE:
            samples = [r['profiles'][mode] for r in group.values()]
            data[mode] = dict(contacts=sum(x['contacts'] for x in samples),
                 restored=sum(x['restored'] for x in samples),new_pull=sum(x['new_pull'] for x in samples),
                 max_slip_mm=max(x['max_slip_mm'] for x in samples),max_centre_mm=max(x['centre_mm'] for x in samples))
        groups[g] = dict(n=len(group),histories=len({r['origin'] for r in group.values()}),profiles=data)
    return dict(groups=groups,profiles=len(PROFILE)*sum(len(q) for q in rows.values()),
                authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and parent.lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed or already scored')
    original = read(parent.OUT/'scores.json')
    rows = read(OUT/'predictions.json')
    for g,group in rows.items():
        for n,x in group.items():
            x['profiles'] = {k:grade(q) for k,q in x['profiles'].items()}
            check(all(abs(v['mm']-original[g][n]['loaded'][k]['total_mm'])<1.e-6 for k,v in
                      x['profiles']['hold']['first'].items()),'wrong starting width')
    result = summarize(rows)
    check(plan()==cfg and parent.lock(OUT)==read(OUT/'lock.json'),'changed traces')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
