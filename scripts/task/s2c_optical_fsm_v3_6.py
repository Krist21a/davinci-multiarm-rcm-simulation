"""V3.6 optical controller. Capabilities contain no world, case, scoring record or sheet geometry."""
import copy
from dataclasses import dataclass
import math

import numpy as np

from s2b_m6a_policy import Policy,expected_action
from s2c_markerless_view_v2 import clearance,steer

WORK=(3.,0.,.080)
REVIEW=(0.,4.5,.088)
CERTIFIED_ROUTES=('certified_prior_state','certified_uncut_open_extrapolated','certified_prior_row8_clamped','certified_uncut_open_extrapolated_row8_clamped')


class SupportPolicy(Policy):
    def __init__(self,epoch):
        super().__init__(epoch);self.passive_count=0;self.active_latched=False;self.passive_no_pull=False
    def consume(self,row,epoch,tick):
        self.passive_no_pull=False
        if self.stopped:return 'HOLD',()
        action=row.get('action') if type(row) is dict else None
        active_before=self.active_latched
        if not active_before and action in ('in_band','overstretch_veto'):
            e=row.get('e_out_mm') if type(row) is dict else None
            mad=row.get('MAD_out_mm') if type(row) is dict else None
            wall=row.get('wall_ms') if type(row) is dict else None
            valid=(type(row) is dict and row.get('state')=='HOLD' and type(epoch) is int and type(tick) is int and
                epoch==self.epoch and row.get('epoch')==epoch and row.get('tick')==tick and
                type(row.get('epoch')) is int and type(row.get('tick')) is int and tick>self.tick and
                type(e) in (int,float) and type(mad) in (int,float) and type(wall) in (int,float) and
                math.isfinite(e) and math.isfinite(mad) and math.isfinite(wall) and
                0<=mad<=.15 and 0<=wall<=200 and action==expected_action(float(e),float(mad)))
            if not valid:return self._fail()
            self.tick=tick;self.passive_count+=1;self.passive_no_pull=True
            if self.passive_count>=2:
                self.stopped=True;return 'COMPLETE',()
            return 'CONFIRM_SECOND_READ',()
        if action=='would_pull':
            self.passive_count=0;self.active_latched=True
        return super().consume(row,epoch,tick)


class Stop(RuntimeError):pass


def check(ok,reason):
    if not ok:raise Stop(reason)


@dataclass(frozen=True,slots=True)
class IO:
    sample:object
    token:object
    joints:object
    solve:object
    solve_staging:object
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


def unit_vec(x,name):
    x=vec(x,3);n=float(np.linalg.norm(x))
    check(np.isfinite(n) and abs(n-1)<1e-5,'invalid '+name)
    return x/n


def valid_staging(staging):
    check(type(staging) is dict and set(staging)=={'row0','entrance','direction','opening'},'incomplete optical staging')
    row0=vec(staging['row0'],3);entrance=vec(staging['entrance'],3)
    d=unit_vec(staging['direction'],'staging direction');op=unit_vec(staging['opening'],'staging opening')
    check(abs(d@op)<1e-5,'staging axes not orthogonal')
    check(np.allclose(entrance,row0-.005*d,atol=1e-8,rtol=0),'staging entrance/row0 relation')
    return dict(row0=row0,entrance=entrance,direction=d,opening=op)


def read_work(row):
    check(row['action']=='work','WORK refused: '+str(row.get('reason')))
    g=row.get('chart');p=row.get('tool')
    check(g is not None and p is not None,'same-exposure WORK lacks '+('chart and tool' if g is None and p is None else 'chart' if g is None else 'tool'))
    tip,jaw,hinge=[vec(p[k],3) for k in ('tip','jaw','hinge')]
    d,op,front,aim,limit=[vec(g[k],3) for k in ('direction','opening','front','aim','limit')]
    for a,b in ((d,op),(jaw,hinge)):
        check(abs(a@a-1)<1e-5 and abs(b@b-1)<1e-5 and abs(a@b)<1e-5,'optical axes not orthonormal')
    return tip,jaw,hinge,d,op,front,aim,limit


def advance_amount(review_mm,tip,d,aim,room):
    return min(.003 if review_mm==0 else .002,.001*(9.5-review_mm),float((aim-tip)@d),room-.00015)


def first_shot(row):
    return (type(row.get('attempt_at_pause')) is int and row['attempt_at_pause']==1 and
        'retry_cause' in row and row['retry_cause'] is None)


def review_status(row,conflict):
    downgraded=row['action']=='TARGET_CERT' and not first_shot(row)
    effective='UNKNOWN' if conflict or downgraded else row['action']
    return effective,downgraded


def _certified_route_valid(row,review_mm):
    route=row.get('chart_route')
    if route not in CERTIFIED_ROUTES or row.get('chart') is None:
        return False
    anchor=row.get('chart_anchor_mm')
    if type(anchor) not in (float,int) or not math.isfinite(anchor) or float(anchor)!=float(review_mm):
        return False
    rows=row.get('valid_rows')
    stations=(0,2,4,6,8,10)
    if (type(rows) is not list or len(rows)<3 or any(type(v) is not int or v not in stations for v in rows) or
        rows!=sorted(rows) or len(set(rows))!=len(rows)):
        return False
    closed=row.get('closed');tag=row.get('tag')
    if route in ('certified_prior_state','certified_prior_row8_clamped'):
        if not ((tag=='closed_alignment' and closed is True) or (tag=='open_closure_gate' and closed is False)):
            return False
        if float(review_mm)<float(rows[0]):
            return False
        if route=='certified_prior_row8_clamped':
            return 10 not in rows and 6 in rows and 8 in rows and float(review_mm)<6
        return 10 in rows
    if tag!='open_closure_gate' or closed is not False or float(review_mm)!=0.0:
        return False
    if route=='certified_uncut_open_extrapolated':
        return 0 not in rows and 2 in rows and 4 in rows and 10 in rows
    return 0 not in rows and 2 in rows and 4 in rows and 10 not in rows and 6 in rows and 8 in rows


def consistent(row,review_mm):
    mm=row.get('mm')
    route=row.get('chart_route')
    prior_tag=row.get('tag') in ('closed_alignment','open_closure_gate')
    valid_certified=_certified_route_valid(row,review_mm)
    if not prior_tag and row.get('chart_anchor_mm') is not None:
        raise Stop('independent WORK carries a certified anchor')
    if prior_tag and row.get('chart') is not None and not valid_certified:
        raise Stop('prior-gate chart lacks a valid certified anchor')
    if route in CERTIFIED_ROUTES:
        if not valid_certified:
            raise Stop('certified prior chart anchor/row mismatch')
        if row.get('tag')=='closed_alignment':
            return
    check(mm is None or (type(mm) in (float,int) and math.isfinite(mm) and abs(mm-review_mm)<=.80),'WORK/review direct length conflict')


def sweep_room(blades,tip,jaw,hinge,d,limit):
    rot=np.column_stack((hinge,np.cross(jaw,hinge),jaw));end=-math.inf
    for pivot,axis in blades:
        a=rot@vec(axis,3);p=rot@vec(pivot,3);a/=np.linalg.norm(a);line=-p;along=a*(a@line)
        angles=np.linspace(0.,.5,11)[:,None]
        sweep=p+along+np.cos(angles)*(line-along)+np.sin(angles)*np.cross(a,line)
        end=max(end,float(p@d),float(np.max(sweep@d)))
    return float((limit-tip)@d)-end-.0003-.2*.0005


def main(io):
    ready=io.joints();anchor=offsets=None;corrections=updates=closures=0;travel=0.;review_mm=0.
    work_cam=np.asarray(WORK,dtype=float)
    def sample(state,ref=False,closed=True,recovery=False,tag='',prior_mm=None):
        r=io.sample(state,ref,closed,recovery,tag,prior_mm=prior_mm)
        check(tuple(r[k] for k in ('epoch','tick'))==io.token(),'stale observation')
        check(r['action'] not in ('timeout','stale','inference_error','error'),'rejected '+state+': '+r['action'])
        return r
    def correct(r,recovery=False):
        nonlocal offsets,corrections,work_cam
        recalled=False;feedback=False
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
                if feedback:
                    read_work(r)
                    work_cam=q.copy()
                return r
            delta=vec(step['delta_deg'],2);new=q.copy();new[:2]+=delta
            check(np.linalg.norm(delta)<=1.25+1e-9 and corrections<3 and -2<=new[0]<=4.5 and -1.5<=new[1]<=4.5,'camera budget or envelope')
            if not current:recalled=True;offsets=None
            io.camera(new.tolist(),'feedback',recovery);corrections+=1;feedback=True
            r=sample('WORK',recovery=recovery,tag='view_recheck')
    def hold():
        nonlocal travel,updates
        fsm=SupportPolicy(io.token()[0]);fsm.travel=travel;fsm.updates=updates
        while True:
            r=sample('HOLD',recovery=True,tag='support')
            if fsm.active_latched:fsm.epoch=r['epoch']
            state,steps=fsm.consume(r,*io.token())
            io.event('support',tick=r['tick'],transition=state,micro_m=list(steps),requested_m=sum(steps),passive_no_pull=fsm.passive_no_pull,e_out_mm=r.get('e_out_mm'))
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
        a=r.get('s_hat_mm');secondary=0. if work.get('uncut') else work.get('mm');post=r.get('post_bite_mm')
        if r['action']=='UNCUT':a=0.
        num=lambda x:type(x) in (int,float) and math.isfinite(float(x))
        conflict=any(num(a) and num(b) and abs(float(a)-float(b))>.80 for b in (secondary,post))
        status,downgraded=review_status(r,conflict)
        io.event('review',tick=r['tick'],status=status,work_mm=secondary,primary_mm=a,post_bite_mm=post,conflict=conflict,interval_mm=r.get('interval_mm'),reshoot_target_downgraded=downgraded)
        return status,r,a
    h=sample('HOLD',True,tag='loaded_ready')
    check(h.get('tag')=='loaded_ready' and h['action']=='in_band' and h.get('wall_ms',math.inf)<=200,'loaded ready support reference not fresh/in-band')
    check(h.get('e_out_mm') is not None and abs(h['e_out_mm'])<=.12 and h.get('MAD_out_mm') is not None and 0<=h['MAD_out_mm']<=.15,'loaded ready support outside .12/.15 gates')
    staging=valid_staging(copy.deepcopy(h.get('staging')))
    entrance=io.solve_staging(copy.deepcopy(h.get('staging')))
    check(not np.allclose(entrance,ready,rtol=0,atol=1e-6),'ready equals entrance')
    io.move(entrance,True);io.entrance(entrance)
    io.camera(WORK,'scheduled_hold',False)
    h=sample('HOLD',True,tag='loaded_entrance')
    check(h.get('tag')=='loaded_entrance' and h['action']=='in_band','loaded entrance support reference: '+h['action'])
    wr=sample('WORK',True,tag='entrance_work_ref')
    tip,jaw,hinge,d,op,front,aim,limit=read_work(wr)
    check(wr.get('view') is not None,'no entrance visible sheet centre')
    anchor=vec(wr['view']['center'],2);wr=correct(wr)
    status,_,_=review(True,wr);check(status=='UNCUT','initial review did not prove UNCUT: '+status)
    while closures<5:
        io.camera(work_cam,'scheduled_work',False)
        w=sample('WORK',tag='work_entrance')
        consistent(w,review_mm)
        w=correct(w);trail=[ready,entrance]
        for _ in range(10):
            consistent(w,review_mm)
            tip,jaw,hinge,d,op,front,aim,limit=read_work(w)
            diff=front-tip;cos=math.cos(math.radians(5))
            aligned=(abs(hinge@op)>=cos and abs(jaw@op)<=math.sin(math.radians(5)) and
                jaw@d>=math.cos(math.radians(15)) and np.linalg.norm(np.cross(diff,d))<=.00028 and
                abs(diff@d-.001)<=.0004)
            if aligned:break
            q=io.solve(front-.001*d,d,op);io.move(q,True);trail.append(q)
            w=sample('WORK',tag='closed_alignment',prior_mm=float(review_mm))
        else:raise Stop('closed alignment budget')
        check(len(trail)>=3,'missing guarded approach path')
        room=sweep_room(io.blade_local,tip,jaw,hinge,d,limit)
        amount=advance_amount(review_mm,tip,d,aim,room)
        check(math.isfinite(amount) and amount>=.0002,'optical advance sweep veto')
        q=io.solve(tip+amount*d,jaw,hinge);io.grip(True);io.move(q,False);trail.append(q)
        r=sample('WORK',closed=False,tag='open_closure_gate',prior_mm=float(review_mm))
        consistent(r,review_mm)
        tip,jaw,hinge,d,op,front,aim,limit=read_work(r);room=sweep_room(io.blade_local,tip,jaw,hinge,d,limit)
        check(abs(hinge@op)>=cos and abs(jaw@op)<=math.sin(math.radians(5)) and jaw@d>=math.cos(math.radians(15)) and
              np.linalg.norm(np.cross(front-tip,d))<=.0015 and room>=-1e-12,'fresh open alignment/sweep veto')
        io.grip(False);closures+=1
        for q in reversed(trail[1:-1]):io.move(q,True)
        io.checkpoint_hook()
        wr=correct(sample('WORK',recovery=True,tag='post_bite_view'),True)
        io.camera(WORK,'scheduled_hold',True);hold()
        if not np.allclose(work_cam,WORK,rtol=0,atol=1e-7):
            io.camera(work_cam,'post_hold_secondary',False)
        wr=sample('WORK',tag='closed_secondary')
        status,r,primary=review(False,wr)
        if status=='TARGET_CERT':
            lo,hi=r['interval_mm'];check(8.5<lo<=hi<10.5 and hi-lo<=.50,'invalid narrow interval')
            io.withdrawal(ready);return
        check(status=='BELOW_CERT' and primary is not None,'review refuses advance: '+status)
        check(review_mm<primary<9,'no fresh growing below-target front')
        review_mm=float(primary)
    raise Stop('five closures without target certificate')
