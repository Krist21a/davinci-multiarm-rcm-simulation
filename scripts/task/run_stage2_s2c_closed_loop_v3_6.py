"""V3.6 simulation adapter: optical permits, stationary shutters, and separate wake timing."""
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
from threading import Thread
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'learn'))
import run_stage2_s2c_closed_loop_v2 as base
import s2c_protocol_v3_6 as c
import s2c_optical_fsm_v3_6 as optical_fsm

Stop=optical_fsm.Stop
WORK=optical_fsm.WORK
REVIEW=np.asarray(optical_fsm.REVIEW,dtype=float)
_ensure=base._ensure
finite_scalar=base.finite_scalar
drv=base.drv


class Pipe(base.Pipe):
    def start(self):
        self.proc=subprocess.Popen([str(c.ROOT/'.venv-learn/Scripts/python.exe'),'-B',str(c.HERE/'s2c_online_perception_v3_6.py'),
            self.mem.name],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='ascii',bufsize=1)
        def read():
            try:
                for line in self.proc.stdout:self.q.put(line)
            finally:self.q.put(None)
        Thread(target=read,daemon=True).start();ack=self.receive(180)
        assert ack['ready'] is True and ack['warmups']==5
        return ack


def _finite_array(x,shape,name):
    a=np.asarray(x,dtype=float)
    if a.shape!=shape or not np.isfinite(a).all():
        raise Stop('invalid '+name)
    return a


def _unit_strict(x,name):
    a=_finite_array(x,(3,),name)
    if abs(float(np.linalg.norm(a))-1)>1e-8:
        raise Stop('nonunit '+name)
    return a


def solve_inplane(fk,q,limits,xyz,d,op,*,staging=False):
    q0=np.asarray(q,dtype=float)
    if not callable(fk) or q0.shape!=(6,) or not np.isfinite(q0).all():
        raise Stop('invalid IK interface')
    try:
        lo=np.asarray(limits[0],dtype=float);hi=np.asarray(limits[1],dtype=float)
    except (TypeError,IndexError,ValueError) as exc:
        raise Stop('invalid IK limits') from exc
    if lo.shape!=q0.shape or hi.shape!=q0.shape or not np.isfinite(lo).all() or not np.isfinite(hi).all() or not np.all(hi>lo):
        raise Stop('invalid IK limits')
    if not np.all((lo-1e-12<=q0)&(q0<=hi+1e-12)):
        raise Stop('IK seed outside limits')
    point=_finite_array(xyz,(3,),'IK target')
    direction=_unit_strict(d,'IK direction')
    opening=_unit_strict(op,'IK opening')
    if abs(float(direction@opening))>1e-8:
        raise Stop('nonorthogonal IK axes')
    plane_normal=np.cross(opening,direction)
    normal_norm=float(np.linalg.norm(plane_normal))
    if not np.isfinite(normal_norm) or abs(normal_norm-1)>1e-8:
        raise Stop('degenerate IK plane')
    n=plane_normal/normal_norm
    angles=[0.]
    for magnitude in np.arange(.5,15.+1e-12,.5):
        angles.extend((float(magnitude),float(-magnitude)))
    candidates=[]
    for alpha in angles:
        rad=math.radians(alpha)
        axis=direction*math.cos(rad)+n*math.sin(rad)
        axis=axis/np.linalg.norm(axis)
        target=point-.005*axis if staging else point
        ans=drv.ik.solve(fk,q0,limits,target,axis,opening,axis_col=2,yaw_col=0)
        cand=np.asarray(ans['q'],dtype=float)
        if (not ans.get('converged') or cand.shape!=q0.shape or not np.isfinite(cand).all() or
            not np.all((lo-1e-12<=cand)&(cand<=hi+1e-12))):
            continue
        reserve=float(np.min(4.5-np.abs(cand[:2])))
        if not np.isfinite(reserve):
            continue
        row=dict(q=np.array(cand,dtype=float),elevation_deg=float(alpha),reserve_deg=reserve)
        if reserve>=1.8:
            return row
        if reserve>=1.5:
            candidates.append(row)
    if candidates:
        candidates.sort(key=lambda row:(-row['reserve_deg'],abs(row['elevation_deg'])))
        best=candidates[0]
        tied=[row for row in candidates if row['reserve_deg']==best['reserve_deg']]
        if len(tied)>1:
            tied.sort(key=lambda row:abs(row['elevation_deg']))
            best=tied[0]
        return best
    raise Stop('bounded planar optical IK/reserve refused')


def read_retry_band(ref,tag,s_hat_mm):
    return bool((ref is True and tag=='review_ref') or
        (ref is False and tag=='review' and (s_hat_mm is None or
        (type(s_hat_mm) in (int,float) and math.isfinite(s_hat_mm) and s_hat_mm<8.5))))


class Station(base.Station):
    def _review_binding(self):
        work=self.review_work
        if work is None or work.get('index')!=self.closed_work_count or work.get('closures')!=self.p.closures:
            return None
        if work.get('tag') not in ('closed_secondary','entrance_work_ref','view_recheck'):
            return None
        try:
            if not np.allclose(self.joints(),work['joints'],rtol=0,atol=1e-7):
                return None
        except (TypeError,ValueError,KeyError):
            return None
        return work

    def __init__(self,w,p,job,r,pipe,ready):
        super().__init__(w,p,job,r,pipe,ready)
        self.post_bite_mm=None;self.post_bite_cut=None;self._passive_ticks=[];self._passive_epoch=None;self._passive_closures=None
        self._active_in_current_hold=False;self._accepted_reviews={}

    def grip(self,opened):
        super().grip(opened)
        if opened is False:
            self.post_bite_mm=None;self.post_bite_cut=None;self._active_in_current_hold=False

    def _post_bite_scalar(self):
        if self.post_bite_cut==self.p.closures:
            return self.post_bite_mm
        return None

    def _finite_actual(self,x):
        return type(x) in (int,float) and math.isfinite(float(x))

    def _scalar_conflict(self,primary,*bounds):
        numeric=lambda x:type(x) in (int,float) and math.isfinite(float(x))
        return any(numeric(primary) and numeric(b) and abs(float(primary)-float(b))>.80 for b in bounds)

    def _read_scalars(self,out):
        primary=0. if out.get('action')=='UNCUT' else out.get('s_hat_mm')
        work=self._review_binding()
        secondary=None if work is None else work.get('mm')
        post=self._post_bite_scalar()
        conflict=self._scalar_conflict(primary,secondary,post)
        return primary,secondary,conflict,work

    def event(self,kind,**v):
        if kind=='review':
            row=self.fresh('READ')
            entrance_q=self.p.report.get('entrance_q')
            _ensure(v.get('tick')==row.get('tick') and row.get('closed') is True and self.p.closed() and
                row.get('wall_ms',201)<=200 and row.get('observer_wall_ms',201)<=200 and
                row.get('ready_to_reply_ms',201)<=200 and entrance_q is not None and
                np.allclose(self.joints(),entrance_q,rtol=0,atol=1e-6),'review is not a fresh closed entrance observation')
            primary=0. if row['action']=='UNCUT' else row.get('s_hat_mm')
            _ensure(finite_scalar(primary),'nonfinite READ primary scalar')
            work=self._review_binding()
            _ensure(work is not None,'review lacks immediately preceding bound closed WORK')
            secondary=work['mm'];post=self._post_bite_scalar()
            conflict=self._scalar_conflict(primary,secondary,post)
            first=optical_fsm.first_shot(row)
            status,downgraded=optical_fsm.review_status(row,conflict)
            _ensure(v.get('primary_mm')==primary and v.get('work_mm')==secondary and
                v.get('post_bite_mm')==post and v.get('status')==status and v.get('conflict')==conflict and
                v.get('reshoot_target_downgraded') is downgraded,
                'spoofed review scalar/status')
            v=dict(v,primary_mm=primary,work_mm=secondary,post_bite_mm=post,status=status,conflict=conflict,
                reshoot_target_downgraded=downgraded,first_shot=first,
                bound_work_tick=work['tick'],bound_work_tag=work['tag'])
            if not conflict and not downgraded and status in ('UNCUT','BELOW_CERT') and primary is not None:
                self.review_prior=0. if status=='UNCUT' else float(primary)
                self.review_prior_cut=self.p.closures
            else:
                self.review_prior=None;self.review_prior_cut=None
            self._accepted_reviews[row['tick']]=dict(status=status,conflict=conflict,downgraded=downgraded,first_shot=first)
        elif kind=='support' and v.get('passive_no_pull'):
            row=self.fresh('HOLD')
            _ensure(v.get('tick')==row.get('tick') and row.get('closed') is True and self.p.closed() and
                not self.arm_permit and not self._active_in_current_hold and not v.get('micro_m') and v.get('requested_m')==0 and
                row.get('action') in ('in_band','overstretch_veto') and row.get('tag')=='support' and row.get('reference') is False and
                row.get('e_out_mm')==v.get('e_out_mm') and type(row.get('e_out_mm')) in (int,float) and
                math.isfinite(row['e_out_mm']) and row['e_out_mm']<=.12 and
                row.get('action')==optical_fsm.expected_action(float(row['e_out_mm']),float(row.get('MAD_out_mm',math.inf))) and
                type(row.get('MAD_out_mm')) in (int,float) and 0<=row['MAD_out_mm']<=.15 and
                row.get('wall_ms',201)<=200 and row.get('observer_wall_ms',201)<=200 and
                row.get('ready_to_reply_ms',201)<=200 and v.get('transition') in ('CONFIRM_SECOND_READ','COMPLETE'),
                'invalid passive support completion evidence')
            if self._passive_epoch!=row['epoch'] or getattr(self,'_passive_closures',None)!=self.p.closures:
                self._passive_ticks=[];self._passive_epoch=row['epoch'];self._passive_closures=self.p.closures;self._passive_last_transition=None
            _ensure(row['tick'] not in self._passive_ticks,'duplicate passive support source tick')
            if v.get('transition')=='COMPLETE':
                _ensure(len(self._passive_ticks)>=1 and self._passive_ticks[-1]<row['tick'] and
                    getattr(self,'_passive_last_transition',None)=='CONFIRM_SECOND_READ',
                    'passive completion lacks an immediately preceding fresh confirmation')
            self._passive_ticks.append(row['tick']);self._passive_last_transition=v.get('transition')
            if v.get('transition')=='COMPLETE':
                self._passive_ticks=[];self._passive_epoch=None;self._passive_closures=None;self._passive_last_transition=None
        elif kind=='support':
            self._passive_ticks=[];self._passive_epoch=None;self._passive_closures=None;self._passive_last_transition=None
        if kind=='support' and v['transition']=='RECOVER_TENSION':
            row=self.fresh('HOLD')
            _ensure(not self.arm_permit and self.update_count<4 and row['action']=='would_pull' and
                row['e_out_mm']>.12 and 0<=row['MAD_out_mm']<=.15 and row['wall_ms']<=200,'no fresh positive support permit')
            target=min(.0015*row['e_out_mm'],.0006,.0015-max(self.travel))
            _ensure(v['micro_m'] and all(0<m<=.00015+1e-15 for m in v['micro_m']) and
                abs(sum(v['micro_m'])-target)<1e-12,'support budget mismatch')
            self.arm_permit=[(i,m) for m in v['micro_m'] for i in (0,1)];self.update_count+=1;self._active_in_current_hold=True
        self.events.append(dict(kind=kind,epoch=self.epoch,world_tick=self.w.ticks,**v))

    def _freeze_readback(self,x):
        if isinstance(x,np.ndarray):return ('array',x.dtype.str,tuple(x.shape),tuple(np.asarray(x).reshape(-1).tolist()))
        if type(x) is dict:return ('dict',tuple((k,self._freeze_readback(x[k])) for k in sorted(x)))
        if type(x) in (list,tuple):return ('seq',tuple(self._freeze_readback(v) for v in x))
        return x

    def _physical_snapshot(self):
        w,p=self.w,self.p
        names=[]
        for name in (getattr(w,'primary',None),w.cutter,getattr(w,'assist',None)):
            if name is not None and name not in names:names.append(name)
        arms={}
        for name in names:
            got=w._tool_q(name)
            _ensure(got is not None,'missing arm readback')
            q,ws=got
            jaw=None if type(ws) is not dict else ws.get('jaw')
            _ensure(type(jaw) in (int,float) and math.isfinite(float(jaw)),'missing jaw readback')
            arms[name]=(np.asarray(q,dtype=float).copy(),float(jaw))
        R,t=w.camera()
        return dict(arms=arms,grip=np.asarray(p.grip(),dtype=float).copy(),R=R.copy(),t=t.copy(),
            ecm=copy.deepcopy(w.target_of(w.view)),closures=p.closures,closed=p.closed())

    def _freeze_physical(self,snap):
        return self._freeze_readback(dict(snap))

    def _same_physical(self,a,b):
        return self._freeze_physical(a)==self._freeze_physical(b)

    def _read_base_eligible(self,ref,tag,closed):
        if closed is not True or (ref and tag!='review_ref') or (not ref and tag!='review'):
            return False
        entrance_q=self.p.report.get('entrance_q')
        try:
            return bool(self.p.stationary() and entrance_q is not None and
                np.allclose(self.joints(),entrance_q,rtol=0,atol=1e-6) and
                np.allclose(self.w.target_of(self.w.view),REVIEW,rtol=0,atol=1e-7))
        except (TypeError,ValueError):
            return False

    def capture(self,state,ref,closed,rec,tag,prior_mm=None):
        w,p=self.w,self.p
        use_prior=None
        _ensure(type(closed) is bool and type(ref) is bool,'non-boolean capture flags')
        if state=='WORK':
            _ensure(self.entrance_set,'WORK before latched entrance')
            rules={
                'entrance_work_ref':(True,True),'work_entrance':(True,False),
                'closed_secondary':(True,False),'post_bite_view':(True,False),
                'closed_alignment':(True,False),'view_recheck':(True,False),
                'open_closure_gate':(False,False),
            }
            _ensure(type(tag) is str and tag in rules and
                (closed,ref)==rules[tag],'WORK tag/closed/reference mismatch')
            if tag in ('closed_alignment','open_closure_gate'):
                _ensure(type(prior_mm) is float and math.isfinite(prior_mm) and
                    type(self.review_prior) in (int,float) and math.isfinite(float(self.review_prior)) and
                    self.review_prior_cut==p.closures and prior_mm==float(self.review_prior),'unbound alignment prior')
                use_prior=float(self.review_prior)
            else:
                _ensure(prior_mm is None,'prior outside alignment gates')
        else:
            _ensure(prior_mm is None,'prior outside WORK')
        read_base=state=='READ' and self._read_base_eligible(ref,tag,closed)
        work_base=(state=='WORK' and closed is True and
            ((ref is True and tag=='entrance_work_ref') or
             (ref is False and tag in ('work_entrance','closed_alignment'))))
        max_attempts=3 if (read_base or work_base) else 2
        retry_cause=None
        previous=None
        for attempt in range(max_attempts):
            p.guard(recovering=rec);_ensure(p.closed()==closed,'unexpected jaws at shutter')
            if state=='READ':_ensure(p.stationary() and np.allclose(w.target_of(w.view),REVIEW,rtol=0,atol=1e-7),'review pose veto')
            if state=='WORK' and ref and tag=='entrance_work_ref':
                _ensure(p.stationary() and np.allclose(w.target_of(w.view),WORK,rtol=0,atol=1e-7) and
                    np.allclose(self.joints(),self.p.report.get('entrance_q',np.inf),rtol=0,atol=1e-6),'noncanonical entrance WORK reference')
            if state=='HOLD' and ref:
                _ensure(p.stationary() and np.allclose(w.target_of(w.view),WORK,rtol=0,atol=1e-7),'noncanonical HOLD reference camera')
                if self.entrance_set:
                    _ensure(np.allclose(self.joints(),self.p.report.get('entrance_q',np.inf),rtol=0,atol=1e-6),'entrance moved before second HOLD')
            if state=='HOLD' and not ref:
                R,t=w.camera();_ensure(p.stationary() and self.hold_pose is not None and
                    np.allclose(R,self.hold_pose[0],rtol=0,atol=1e-7) and np.allclose(t,self.hold_pose[1],rtol=0,atol=1e-7),'unmatched HOLD reference')
            if attempt==0 and state=='WORK' and p.obstacle is not None and self.e['scenario']=='occlusion_moving':
                self.mover+=1;p.offset(self.mover)
            physical0=self._physical_snapshot()
            if attempt:
                _ensure(previous is not None and self._same_physical(physical0,previous['physical']),'physical drift before retry tick')
            if w.ticks<=self.last_tick or attempt:
                w.steps(1)
                stepped=self._physical_snapshot()
                if attempt:_ensure(self._same_physical(stepped,previous['physical']),'physical drift during uncommanded retry tick')
                physical0=stepped
            p.guard(recovering=rec);seq=len(self.r['frames']);_ensure(seq<128,'exposure cap')
            self.last_tick=w.ticks;stamp=self.token();q0=self.joints()
            if attempt:
                _ensure(previous is not None and stamp[0]==previous['epoch'] and stamp[1]==previous['tick']+1 and
                    np.array_equal(q0,previous['joints']),'reshoot epoch/tick/arm-pose mismatch')
            pkt,meta,side,z,render_start,sensor_ready=base.raw(w,self.e,seq)
            _ensure(meta.get('rgbd_seed')==self.e['rgbd_seed_base']+seq,'nonunique rgbd seed')
            if attempt:
                _ensure(np.array_equal(np.asarray(meta['K']),previous['K']) and
                    np.array_equal(np.asarray(meta['R']),previous['R']) and
                    np.array_equal(np.asarray(meta['t']),previous['t']),'reshoot extrinsics mismatch')
            wake_start=time.perf_counter_ns()
            ack=self.pipe.request({'wake':True})
            wake_end=time.perf_counter_ns()
            _ensure(type(ack) is dict and set(ack)=={'awake'} and ack['awake'] is True,'wake acknowledgement mismatch')
            copy_start=time.perf_counter_ns()
            self.pipe.image[:]=pkt[0];self.pipe.depth[:]=pkt[1]
            request=dict(state=state,reference=ref,epoch=stamp[0],tick=stamp[1],K=meta['K'],R=meta['R'],t=meta['t'])
            if state=='WORK':request.update(prior_mm=use_prior,tag=tag,closed=closed)
            out=self.pipe.request(request)
            end=time.perf_counter_ns()
            p.guard(recovering=rec)
            physical1=self._physical_snapshot()
            physically_unchanged=self._same_physical(physical0,physical1)
            _ensure((out['epoch'],out['tick'])==stamp==self.token() and out['state']==state and
                p.closed()==closed and np.allclose(q0,self.joints(),rtol=0,atol=1e-7),'stale/mismatched optical reply')
            wall=(end-copy_start)*1e-6
            wake_ms=(wake_end-wake_start)*1e-6
            ready_to_reply=(end-sensor_ready)*1e-6
            action=out['action'];original=out.get('raw_action',action)
            observer_ms=out.get('wall_ms')
            numeric=lambda x:type(x) in (int,float) and math.isfinite(float(x)) and float(x)>=0
            _ensure(numeric(observer_ms) and numeric(wall) and numeric(ready_to_reply) and numeric(wake_ms),'nonfinite optical timing')
            if wall>200 or observer_ms>200 or ready_to_reply>200:action='timeout'
            if state=='READ':out=dict(out,post_bite_mm=self._post_bite_scalar())
            out=dict(out,action=action,raw_action=original,observer_wall_ms=float(observer_ms),wall_ms=wall,
                wake_ms=wake_ms,ready_to_reply_ms=ready_to_reply)
            primary=secondary=None;read_conflict=False;bound_work=None;read_veto=False
            work_independent=0. if out.get('uncut') else out.get('mm')
            benchmark=None
            if self.review_prior_cut==p.closures and self._finite_actual(self.review_prior):benchmark=float(self.review_prior)
            elif self.review_work is not None and self.review_work.get('closures')==p.closures:benchmark=self.review_work.get('mm')
            work_conflict=self._scalar_conflict(work_independent,benchmark)
            probe=dict(out,tag=tag,closed=closed)
            claimed_certified=(state=='WORK' and out.get('chart_route') in optical_fsm.CERTIFIED_ROUTES)
            valid_certified=(claimed_certified and use_prior is not None and
                optical_fsm._certified_route_valid(probe,use_prior))
            certified=valid_certified and tag=='closed_alignment'
            prior_tag=tag in ('closed_alignment','open_closure_gate')
            bad_credential=(state=='WORK' and ((claimed_certified and not valid_certified) or
                (not prior_tag and out.get('chart_anchor_mm') is not None) or
                (prior_tag and out.get('chart') is not None and not valid_certified)))
            if bad_credential:work_conflict=True
            if not certified:
                work_conflict=work_conflict or self._scalar_conflict(out.get('direct_lips_mm'),benchmark)
            else:work_conflict=False
            if state=='READ':
                primary,secondary,read_conflict,bound_work=self._read_scalars(out)
                raw_primary=0. if original=='UNCUT' else out.get('s_hat_mm')
                read_veto=(original in ('BELOW_CERT','TARGET_CERT') or bound_work is None or
                    (raw_primary is not None and (not finite_scalar(raw_primary) or
                    self._scalar_conflict(raw_primary,secondary,self._post_bite_scalar()))))
            conflict=read_conflict if state=='READ' else work_conflict
            stationary=bool(physically_unchanged and p.closed()==closed and np.allclose(q0,self.joints(),rtol=0,atol=1e-7) and
                np.allclose(np.asarray(meta['R']),np.asarray(w.camera()[0]),rtol=0,atol=1e-7) and
                np.allclose(np.asarray(meta['t']),np.asarray(w.camera()[1]),rtol=0,atol=1e-7))
            if ref:
                ok=action=={'HOLD':'in_band','READ':'UNCUT','WORK':'work'}[state]
                if attempt and not stationary:ok=False
                if state=='WORK':ok=ok and stationary and out.get('chart') is not None and out.get('tool') is not None and out.get('view') is not None
                if state=='HOLD' and not self.entrance_set:ok=ok and out.get('staging') is not None
                if action in ('UNKNOWN','timeout') or conflict:ok=False
                if state=='READ' and (not read_base or bound_work is None):ok=False
                if bad_credential:ok=False
                ack=self.pipe.request(dict(commit=ok,tick=stamp[1],state=state))
                _ensure(ack['committed'] is ok,'reference commit mismatch')
                if ok and state=='HOLD' and not self.entrance_set:
                    self.accepted_staging=copy.deepcopy(out['staging']);self.accepted_staging_tick=stamp[1]
                if ok and state=='HOLD' and self.entrance_set:self.hold_pose=w.camera()
            out=dict(out,attempt_at_pause=attempt+1,retry_cause=retry_cause)
            receipt=dict(meta,epoch=self.epoch,serial=seq,state=state,reference=ref,closed=closed,tag=tag,
                attempt_at_pause=attempt+1,retry_cause=retry_cause,
                work_retry_conflict=bool(work_conflict) if state=='WORK' else None,
                work_stationary=stationary if state=='WORK' else None,
                shutter_to_reply_ms=(end-render_start)*1e-6,decision=out)
            self.saved.append((dict(rgb=pkt[0],depth=pkt[1],native_depth=z,K=meta['K']),side))
            self.r['frames'].append(receipt)
            if attempt:_ensure(stationary,'physical drift during replacement exposure')
            if state=='WORK':_ensure(not bad_credential,'forged optical output credential')
            result=dict(out,ecm=meta['ecm'],R=meta['R'],t=meta['t'],focal=meta['K'][2],tag=tag,reference=ref,closed=closed)
            previous=dict(epoch=stamp[0],tick=stamp[1],joints=q0.copy(),K=np.asarray(meta['K']).copy(),
                R=np.asarray(meta['R']).copy(),t=np.asarray(meta['t']).copy(),physical=physical1)
            timeout_allowed=(state!='HOLD' or tag!='support')
            if state=='READ':timeout_allowed=read_base and not read_veto and (original!='UNKNOWN' or read_retry_band(ref,tag,out.get('s_hat_mm')))
            if state=='WORK':timeout_allowed=not work_conflict
            if (action=='timeout' and closed and attempt==0 and retry_cause is None and timeout_allowed):
                self.event('timeout_reshoot',source_serial=seq,state=state)
                retry_cause='timeout'
                continue
            can_read_retry=(state=='READ' and read_base and read_retry_band(ref,tag,out.get('s_hat_mm')) and
                action=='UNKNOWN' and original=='UNKNOWN' and
                not read_conflict and bound_work is not None and wall<=200 and observer_ms<=200 and ready_to_reply<=200 and
                attempt+1<max_attempts)
            if can_read_retry:
                self.last=result
                self.event('review',tick=stamp[1],status='UNKNOWN',work_mm=secondary,primary_mm=primary,
                    post_bite_mm=self._post_bite_scalar(),conflict=False,interval_mm=out.get('interval_mm'),reshoot_target_downgraded=False)
                self.event('read_unknown_reshoot',source_serial=seq,state=state,attempt_at_pause=attempt+1)
                retry_cause='read_unknown'
                continue
            missing=state=='WORK' and action=='work' and (out.get('chart') is None or out.get('tool') is None)
            can_work_retry=(work_base and missing and original=='work' and not work_conflict and
                wall<=200 and observer_ms<=200 and ready_to_reply<=200 and stationary and attempt+1<max_attempts)
            if can_work_retry:
                self.event('work_missing_reshoot',source_serial=seq,state=state,tag=tag,attempt_at_pause=attempt+1)
                retry_cause='work_missing'
                continue
            if state=='WORK' and closed:
                self.closed_work_count+=1
                if action=='work' and tag in ('closed_secondary','entrance_work_ref','view_recheck'):
                    secondary_work=0. if out.get('uncut') else out.get('mm')
                    _ensure(finite_scalar(secondary_work),'nonfinite closed WORK review scalar')
                    self.review_work=dict(index=self.closed_work_count,tick=stamp[1],closures=p.closures,tag=tag,
                        mm=None if secondary_work is None else float(secondary_work),joints=self.joints())
                if (action=='work' and tag=='post_bite_view' and wall<=200 and observer_ms<=200 and
                    ready_to_reply<=200):
                    post=0. if out.get('uncut') else out.get('mm')
                    if self._finite_actual(post):
                        self.post_bite_mm=float(post);self.post_bite_cut=p.closures
            self.last=result;return result
        raise AssertionError('unreachable exposure loop')

    def withdrawal(self,q):
        row=self.fresh('READ')
        accepted=self._accepted_reviews.get(row.get('tick'))
        _ensure(optical_fsm.first_shot(row) and accepted is not None and
            accepted.get('status')=='TARGET_CERT' and not accepted.get('conflict') and
            not accepted.get('downgraded') and accepted.get('first_shot') is True,
            'withdrawal lacks a first-shot accepted target review')
        base.Station.withdrawal(self,q)

    def solve(self,xyz,d,op):
        s=self.fresh('WORK');_ensure(s['tool'] is not None and s['chart'] is not None,'IK without complete work')
        w=self.w;q,ws=w._tool_q(w.cutter)
        ans=solve_inplane(w.args.model.pose,q,w._tool_limits(w.cutter,ws),xyz,d,op,staging=False)
        self.event('inplane_solve',staging=False,elevation_deg=ans['elevation_deg'],reserve_deg=ans['reserve_deg'])
        return ans['q']

    def solve_staging(self,staging):
        row=self.fresh('HOLD');p=self.p
        _ensure(row.get('reference') is True and row.get('tag')=='loaded_ready' and row['action']=='in_band' and
            row.get('wall_ms',201)<=200 and row.get('observer_wall_ms',201)<=200,'unfresh loaded-ready staging credential')
        _ensure(row.get('e_out_mm') is not None and abs(row['e_out_mm'])<=.12 and row.get('MAD_out_mm') is not None and
            0<=row['MAD_out_mm']<=.15,'loaded-ready support outside .12/.15 gates')
        _ensure(not self.entrance_set,'entrance already latched before staging solve')
        _ensure(p.closed() and p.closures==0 and np.allclose(self.joints(),self.ready,rtol=0,atol=1e-7),'staging not closed at ready/no-closure state')
        _ensure(self.accepted_staging is not None and self.accepted_staging_tick==row['tick'] and
            staging==self.accepted_staging,'staging is not an exact copy of the accepted reference')
        try:
            _ensure(type(staging) is dict and set(staging)=={'row0','entrance','direction','opening'},'invalid staging keys')
            row0=np.asarray(staging['row0'],dtype=float);entrance=np.asarray(staging['entrance'],dtype=float)
            d=np.asarray(staging['direction'],dtype=float);op=np.asarray(staging['opening'],dtype=float)
            _ensure(row0.shape==(3,) and entrance.shape==(3,) and d.shape==(3,) and op.shape==(3,) and
                np.isfinite(row0).all() and np.isfinite(entrance).all() and np.isfinite(d).all() and np.isfinite(op).all() and
                abs(np.linalg.norm(d)-1)<1e-5 and abs(np.linalg.norm(op)-1)<1e-5 and abs(d@op)<1e-5 and
                np.allclose(entrance,row0-.005*d,rtol=0,atol=1e-8),'invalid staging vectors')
        except (TypeError,ValueError,KeyError):
            raise Stop('invalid staging vectors')
        w=self.w;q,ws=w._tool_q(w.cutter)
        ans=solve_inplane(w.args.model.pose,q,w._tool_limits(w.cutter,ws),row0,d,op,staging=True)
        if np.allclose(ans['q'],self.ready,rtol=0,atol=1e-6):raise Stop('staging entrance equals ready')
        self.event('inplane_solve',staging=True,elevation_deg=ans['elevation_deg'],reserve_deg=ans['reserve_deg'])
        return ans['q']


episode=c.monitored(c.bind(base.episode,c=c,Station=Station,Pipe=Pipe,run_optical=optical_fsm.main,Stop=optical_fsm.Stop))
main=c.bind(base.main,c=c,episode=episode)


if __name__=='__main__':main()
