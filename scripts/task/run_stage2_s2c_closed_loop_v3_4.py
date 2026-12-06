"""V3.4 motion adapter with planar elevation selection and bounded READ reshoots."""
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
import s2c_protocol_v3_4 as c
import s2c_optical_fsm_v3_4 as optical_fsm

Stop=optical_fsm.Stop
WORK=optical_fsm.WORK
REVIEW=np.asarray(optical_fsm.REVIEW,dtype=float)
_ensure=base._ensure
finite_scalar=base.finite_scalar
drv=base.drv


class Pipe(base.Pipe):
    def start(self):
        self.proc=subprocess.Popen([str(c.ROOT/'.venv-learn/Scripts/python.exe'),'-B',str(c.HERE/'s2c_online_perception_v3_4.py'),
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

    def _read_scalars(self,out):
        primary=0. if out.get('action')=='UNCUT' else out.get('s_hat_mm')
        work=self._review_binding()
        secondary=None if work is None else work.get('mm')
        numeric=lambda x:type(x) in (int,float) and math.isfinite(float(x))
        conflict=numeric(primary) and numeric(secondary) and abs(primary-secondary)>.80
        return primary,secondary,conflict,work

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
        if state=='WORK':
            _ensure(self.entrance_set,'WORK before latched entrance')
            allowed=(not ref and ((closed and tag=='closed_alignment') or (not closed and tag=='open_closure_gate')))
            if allowed:
                _ensure(type(prior_mm) is float and math.isfinite(prior_mm) and
                    type(self.review_prior) in (int,float) and math.isfinite(float(self.review_prior)) and
                    self.review_prior_cut==p.closures and prior_mm==float(self.review_prior),'unbound alignment prior')
                use_prior=float(self.review_prior)
            else:
                _ensure(prior_mm is None,'prior outside alignment gates')
        else:
            _ensure(prior_mm is None,'prior outside WORK')
        read_base=state=='READ' and self._read_base_eligible(ref,tag,closed)
        max_attempts=3 if read_base else 2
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
            if w.ticks<=self.last_tick or attempt:w.steps(1)
            p.guard(recovering=rec);seq=len(self.r['frames']);_ensure(seq<128,'exposure cap')
            self.last_tick=w.ticks;stamp=self.token();q0=self.joints()
            if attempt:
                _ensure(previous is not None and stamp[0]==previous['epoch'] and stamp[1]==previous['tick']+1 and
                    np.array_equal(q0,previous['joints']),'reshoot epoch/tick/arm-pose mismatch')
            pkt,meta,side,z,start,t0=base.raw(w,self.e,seq)
            _ensure(meta.get('rgbd_seed')==self.e['rgbd_seed_base']+seq,'nonunique rgbd seed')
            if attempt:
                _ensure(np.array_equal(np.asarray(meta['K']),previous['K']) and
                    np.array_equal(np.asarray(meta['R']),previous['R']) and
                    np.array_equal(np.asarray(meta['t']),previous['t']),'reshoot extrinsics mismatch')
            self.pipe.image[:]=pkt[0];self.pipe.depth[:]=pkt[1]
            request=dict(state=state,reference=ref,epoch=stamp[0],tick=stamp[1],K=meta['K'],R=meta['R'],t=meta['t'])
            if state=='WORK':request['prior_mm']=use_prior
            out=self.pipe.request(request)
            _ensure((out['epoch'],out['tick'])==stamp==self.token() and out['state']==state and
                p.closed()==closed and np.allclose(q0,self.joints(),rtol=0,atol=1e-7),'stale/mismatched optical reply')
            wall=(time.perf_counter_ns()-t0)*1e-6
            action=out['action'];original=out.get('raw_action',action)
            observer_ms=out.get('wall_ms')
            observer_late=type(observer_ms) in (int,float) and observer_ms>200
            if wall>200 or observer_late:action='timeout'
            out=dict(out,action=action,raw_action=original,observer_wall_ms=observer_ms,wall_ms=wall)
            primary=secondary=None;conflict=False;bound_work=None;read_veto=False
            if state=='READ':
                primary,secondary,conflict,bound_work=self._read_scalars(out)
                raw_primary=0. if original=='UNCUT' else out.get('s_hat_mm')
                read_veto=(original in ('BELOW_CERT','TARGET_CERT') or bound_work is None or
                    (raw_primary is not None and (not finite_scalar(raw_primary) or
                    (secondary is not None and abs(raw_primary-secondary)>.80))))
            if ref:
                ok=action=={'HOLD':'in_band','READ':'UNCUT','WORK':'work'}[state]
                if state=='WORK':ok=ok and out.get('chart') is not None and out.get('tool') is not None and out.get('view') is not None
                if state=='HOLD' and not self.entrance_set:ok=ok and out.get('staging') is not None
                if action in ('UNKNOWN','timeout') or conflict:ok=False
                if state=='READ' and (not read_base or bound_work is None):ok=False
                ack=self.pipe.request(dict(commit=ok,tick=stamp[1],state=state))
                _ensure(ack['committed'] is ok,'reference commit mismatch')
                if ok and state=='HOLD' and not self.entrance_set:
                    self.accepted_staging=copy.deepcopy(out['staging']);self.accepted_staging_tick=stamp[1]
                if ok and state=='HOLD' and self.entrance_set:self.hold_pose=w.camera()
            receipt=dict(meta,epoch=self.epoch,serial=seq,state=state,reference=ref,closed=closed,tag=tag,
                attempt_at_pause=attempt+1,retry_cause=retry_cause,
                shutter_to_reply_ms=(time.perf_counter_ns()-start)*1e-6,decision=out)
            self.saved.append((dict(rgb=pkt[0],depth=pkt[1],native_depth=z,K=meta['K']),side))
            self.r['frames'].append(receipt)
            result=dict(out,ecm=meta['ecm'],R=meta['R'],t=meta['t'],focal=meta['K'][2],tag=tag,reference=ref,closed=closed)
            previous=dict(epoch=stamp[0],tick=stamp[1],joints=q0.copy(),K=np.asarray(meta['K']).copy(),
                R=np.asarray(meta['R']).copy(),t=np.asarray(meta['t']).copy())
            if (action=='timeout' and closed and attempt==0 and retry_cause is None and
                (state!='READ' or (read_base and not read_veto))):
                self.event('timeout_reshoot',source_serial=seq,state=state)
                retry_cause='timeout'
                continue
            can_read_retry=(state=='READ' and read_base and action=='UNKNOWN' and original=='UNKNOWN' and
                not conflict and bound_work is not None and wall<=200 and
                type(out.get('observer_wall_ms')) in (int,float) and math.isfinite(out.get('observer_wall_ms')) and
                out.get('observer_wall_ms')<=200 and attempt+1<max_attempts)
            if can_read_retry:
                self.last=result
                self.event('review',tick=stamp[1],status='UNKNOWN',work_mm=secondary,primary_mm=primary,
                    conflict=False,interval_mm=out.get('interval_mm'))
                self.event('read_unknown_reshoot',source_serial=seq,state=state,attempt_at_pause=attempt+1)
                retry_cause='read_unknown'
                continue
            if state=='WORK' and closed:
                self.closed_work_count+=1
                if action=='work' and tag in ('closed_secondary','entrance_work_ref','view_recheck'):
                    secondary_work=0. if out.get('uncut') else out.get('mm')
                    _ensure(finite_scalar(secondary_work),'nonfinite closed WORK review scalar')
                    self.review_work=dict(index=self.closed_work_count,tick=stamp[1],closures=p.closures,tag=tag,
                        mm=None if secondary_work is None else float(secondary_work),joints=self.joints())
            self.last=result;return result
        raise AssertionError('unreachable exposure loop')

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
