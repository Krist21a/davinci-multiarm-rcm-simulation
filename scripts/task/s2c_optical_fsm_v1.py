"""Optical controller. The capabilities contain no world, case, scoring record or sheet geometry."""
from dataclasses import dataclass
import math

import numpy as np

from s2b_m6a_policy import Policy
from s2c_markerless_view_v1 import clearance,steer

WORK=(3.,0.,.080)
REVIEW=(0.,4.5,.088)


class Stop(RuntimeError):pass


def check(ok,reason):
    if not ok:raise Stop(reason)


@dataclass(frozen=True,slots=True)
class IO:
    sample:object
    token:object
    joints:object
    solve:object
    move:object
    camera:object
    grip:object
    arm:object
    normal:object
    entrance:object
    checkpoint_hook:object
    withdrawal:object
    blade_local:tuple
    rig:dict
    event:object


def vec(x,n):
    x=np.asarray(x,dtype=float);check(x.shape==(n,) and np.isfinite(x).all(),'invalid optical vector')
    return x


def read_work(row):
    check(row['action']=='work','WORK refused: '+str(row.get('reason')))
    g=row.get('chart');p=row.get('tool')
    check(g is not None and p is not None,'same-exposure WORK lacks '+('chart and tool' if g is None and p is None else 'chart' if g is None else 'tool'))
    tip,jaw,hinge=[vec(p[k],3) for k in ('tip','jaw','hinge')]
    d,op,front,aim,limit=[vec(g[k],3) for k in ('direction','opening','front','aim','limit')]
    for a,b in ((d,op),(jaw,hinge)):
        check(abs(a@a-1)<1e-5 and abs(b@b-1)<1e-5 and abs(a@b)<1e-5,'optical axes not orthonormal')
    return tip,jaw,hinge,d,op,front,aim,limit


def sweep_room(blades,tip,jaw,hinge,d,limit):
    rot=np.column_stack((hinge,np.cross(jaw,hinge),jaw));end=-math.inf
    for pivot,axis in blades:
        a=rot@vec(axis,3);p=rot@vec(pivot,3);a/=np.linalg.norm(a);line=-p;along=a*(a@line)
        angles=np.linspace(0.,.5,11)[:,None]
        sweep=p+along+np.cos(angles)*(line-along)+np.sin(angles)*np.cross(a,line)
        end=max(end,float(p@d),float(np.max(sweep@d)))
    return float((limit-tip)@d)-end-.0003-.2*.0005


def main(io):
    ready=io.joints();anchor=offsets=None;corrections=updates=closures=0;travel=0.;prefix=0
    def sample(state,ref=False,closed=True,recovery=False,tag=''):
        r=io.sample(state,ref,closed,recovery,tag)
        check(tuple(r[k] for k in ('epoch','tick'))==io.token(),'stale observation')
        check(r['action'] not in ('timeout','stale','inference_error','error'),'rejected '+state+': '+r['action'])
        return r
    def correct(r,recovery=False):
        nonlocal offsets,corrections
        recalled=False
        while True:
            obs=r.get('view');check(r['action']=='work' and obs is not None,'missing optical view geometry')
            current=obs.get('tool_uv') is not None
            check(current or offsets is not None and not recalled,'no fresh or single-use tool direction')
            q=np.asarray(r['ecm'],float);off=offsets
            try:
                distance=clearance(obs,off)
                step,new_offsets=steer(obs,off,anchor,q,np.asarray(r['R']),np.asarray(r['t']),r['focal'],io.rig)
            except ValueError as e:
                io.event('view_check',tick=r['tick'],reason=str(e),clearance_px=locals().get('distance'));raise Stop(str(e)) from e
            io.event('view_check',tick=r['tick'],clearance_px=distance,objects=obs['objects'],mode=step and step['mode'],current_tool=current)
            if current:offsets=new_offsets
            if step is None:
                check(current and (distance is None or distance>=10),'unproven current tool clearance')
                return r
            delta=vec(step['delta_deg'],2);new=q.copy();new[:2]+=delta
            check(np.linalg.norm(delta)<=1.25+1e-9 and corrections<3 and -2<=new[0]<=4.5 and -1.5<=new[1]<=4.5,'camera budget or envelope')
            if not current:recalled=True;offsets=None
            io.camera(new.tolist(),'feedback',recovery);corrections+=1
            r=sample('WORK',recovery=recovery,tag='view_recheck')
    def hold():
        nonlocal travel,updates
        fsm=Policy(io.token()[0]);fsm.travel=travel;fsm.updates=updates
        while True:
            r=sample('HOLD',recovery=True,tag='support')
            fsm.epoch=r['epoch'];state,steps=fsm.consume(r,*io.token())
            io.event('support',tick=r['tick'],transition=state,micro_m=list(steps),requested_m=sum(steps))
            if state=='COMPLETE':io.normal();return
            if state=='CONFIRM_SECOND_READ':continue
            check(state=='RECOVER_TENSION','optical traction hold: '+r['action'])
            for st in steps:
                for side in (0,1):
                    if not io.arm(side,st):fsm.refuse();raise Stop('protected scalar retraction rejected')
            travel,updates=fsm.travel,fsm.updates
    def review(ref,work):
        io.camera(REVIEW,'scheduled_review',False)
        r=sample('READ',ref,tag='review_ref' if ref else 'review')
        a=r.get('s_hat_mm');secondary=0. if work.get('uncut') else work.get('mm')
        if r['action']=='UNCUT':a=0.
        conflict=a is not None and secondary is not None and abs(a-secondary)>.80
        status='UNKNOWN' if conflict else r['action']
        io.event('review',tick=r['tick'],status=status,work_mm=secondary,primary_mm=a,conflict=conflict,interval_mm=r.get('interval_mm'))
        return status,r
    h=sample('HOLD',True,tag='loaded_ready')
    check(h['action']=='in_band','loaded ready support reference: '+h['action'])
    r=sample('WORK',True,tag='ready_work_ref')
    tip,jaw,hinge,d,op,front,aim,limit=read_work(r)
    check(r.get('view') is not None,'no initial visible sheet centre')
    anchor=vec(r['view']['center'],2);r=correct(r)
    tip,jaw,hinge,d,op,front,aim,limit=read_work(r)
    entrance=io.solve(front-.005*d,d,op)
    check(not np.allclose(entrance,ready,rtol=0,atol=1e-6),'ready equals entrance')
    io.move(entrance,True);io.entrance(entrance)
    io.camera(WORK,'scheduled_hold',False)
    h=sample('HOLD',True,tag='loaded_entrance')
    check(h['action']=='in_band','loaded entrance support reference: '+h['action'])
    wr=sample('WORK',tag='uncut_work')
    status,_=review(True,wr);check(status=='UNCUT','initial review did not prove UNCUT: '+status)
    while closures<5:
        io.camera(WORK,'scheduled_work',False)
        w=correct(sample('WORK',tag='work_entrance'));trail=[ready,entrance]
        for _ in range(10):
            tip,jaw,hinge,d,op,front,aim,limit=read_work(w)
            check(w['chart']['prefix_mm']==prefix,'work front disagrees with optical review')
            diff=front-tip;cos=math.cos(math.radians(5))
            if jaw@d>=cos and abs(hinge@op)>=cos and np.linalg.norm(np.cross(diff,jaw))<=.00028 and abs(diff@d-.001)<=.0004:break
            q=io.solve(front-.001*d,d,op);io.move(q,True);trail.append(q)
            w=sample('WORK',tag='closed_alignment')
        else:raise Stop('closed alignment budget')
        check(len(trail)>=3,'missing guarded approach path')
        room=sweep_room(io.blade_local,tip,jaw,hinge,d,limit)
        amount=min(.003 if prefix==0 else .002,.001*(9-prefix),float((aim-tip)@d)/(jaw@d),room-.00015)
        check(math.isfinite(amount) and amount>=.0002,'optical advance sweep veto')
        q=io.solve(tip+amount*jaw,jaw,hinge);io.grip(True);io.move(q,False);trail.append(q)
        r=sample('WORK',closed=False,tag='open_closure_gate')
        tip,jaw,hinge,d,op,front,aim,limit=read_work(r);room=sweep_room(io.blade_local,tip,jaw,hinge,d,limit)
        check(r['chart']['prefix_mm']==prefix and jaw@d>=cos and abs(hinge@op)>=cos and
              np.linalg.norm(np.cross(front-tip,jaw))<=.0015 and room>=-1e-12,'fresh open alignment/sweep veto')
        io.grip(False);closures+=1
        for q in reversed(trail[1:-1]):io.move(q,True)
        io.checkpoint_hook()
        wr=correct(sample('WORK',recovery=True,tag='post_bite_view'),True)
        io.camera(WORK,'scheduled_hold',True);hold()
        wr=sample('WORK',tag='closed_secondary')
        status,r=review(False,wr)
        if status=='TARGET_CERT':
            lo,hi=r['interval_mm'];check(8.5<lo<=hi<10.5 and hi-lo<=.50,'invalid narrow interval')
            io.withdrawal(ready);return
        check(status=='BELOW_CERT' and r.get('s_hat_mm') is not None,'review refuses advance: '+status)
        new=int(np.floor(r['s_hat_mm']+.5));check(prefix<new<9,'no fresh growing below-target front')
        prefix=new
    raise Stop('five closures without target certificate')
