"""Privileged World B adapter. Only bounded motions, calibrated optics and joint readbacks cross into the FSM."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
import traceback
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'learn'))
import s2c_protocol_v2 as c
import run_stage2_s2b_m6a_v2 as old
from s2c_optical_fsm_v2 import IO,Stop,WORK,main as run_optical
from render_twin_unprinted import make_stream_rgbd

drv=old.drv
u=old.u1
ALLOWED={'dataset_label','safety_monitor','retractor_planning','scenario_injection','sensor_render','scoring'}


def _ensure(ok,msg):
    if not ok:raise drv.MotionVeto(msg)


def finite_scalar(x):
    return x is None or (type(x) in (int,float) and np.isfinite(x))


class Pipe(old.Bridge):
    def start(self):
        self.proc=subprocess.Popen([str(c.ROOT/'.venv-learn/Scripts/python.exe'),'-B',str(c.HERE/'s2c_online_perception_v2.py'),
            self.mem.name],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='ascii',bufsize=1)
        def read():
            try:
                for s in self.proc.stdout:self.q.put(s)
            finally:self.q.put(None)
        Thread(target=read,daemon=True).start();ack=self.receive(180)
        assert ack['ready'] is True and ack['warmups']==5
        return ack
    def request(self,d):
        self.proc.stdin.write(json.dumps(d,allow_nan=False)+'\n');self.proc.stdin.flush()
        return self.receive(30)


def raw(w,e,serial):
    start=time.perf_counter_ns();s=w.sim
    assert w.truth.strict and not w.markers
    assert list(s.getVisionSensorRes(w.cam))==[640,480] and abs(s.getObjectFloatParam(w.cam,s.visionfloatparam_perspective_angle)-np.deg2rad(70))<1e-6
    hidden={n:u.optics(s,w.by[v['alias']]) for n,v in w.green.items()}
    _ensure(set(hidden)=={'psm1','psm2','psm3'} and all(x==w.green[n]['after'] and x[1]==0 and not x[0]&w.green[n]['render_bit'] for n,x in hidden.items()),'marker readback veto')
    R,t=w.camera()
    with w.truth.purpose('sensor_render'):
        nodes=w.truth.nodes();edges=np.asarray(w.call('tissueConstraints'),dtype=np.int64).reshape(-1,3)
    with w.truth.purpose('scoring'):strain=w.cut_line_tension()
    s.setIntArray2Property(w.cam,'resolution',[1280,960])
    try:
        s.handleVisionSensor(w.cam);im,rs=s.getVisionSensorImg(w.cam);buf,ds=s.getVisionSensorDepth(w.cam,1)
        assert list(rs)==list(ds)==[1280,960]
    finally:s.setIntArray2Property(w.cam,'resolution',[640,480])
    im=np.frombuffer(im,np.uint8).reshape(960,1280,3)[::-1];z=np.frombuffer(buf,'<f4').reshape(960,1280)[::-1].copy()
    K=np.array([1280,960,640/np.tan(np.deg2rad(35)),w.far])
    im=u.render_unprinted_twin(im,z,K,(nodes.reshape(-1,3)-t)@R,edges,e['appearance_seed'])
    count=u.colour_counts(im)
    if any(count.values()):raise drv.Contamination(str(count))
    receipt=dict(R=R.tolist(),t=t.tolist(),K=K.tolist(),tick=w.ticks,rgbd_seed=e['rgbd_seed_base']+serial,
        ecm=w.target_of(w.view),palette=count,hidden=hidden,no_staged_markers=True)
    im,noisy,_=make_stream_rgbd(im,z,K,e['sigma_m'],receipt['rgbd_seed'])
    sensor_ready=time.perf_counter_ns()
    return (im,noisy),receipt,dict(nodes=nodes,edges=edges,rest=w.cutline_rest_m.copy(),strain=strain),z,start,sensor_ready


class Station:
    """World/score-bearing side. Optical policy gets callable signatures, not this object or the episode."""
    def __init__(self,w,p,job,r,pipe,ready):
        self.w,self.p,self.e,self.r,self.pipe=w,p,job,r,pipe
        self.epoch=0;self.ready=ready.copy();self.saved=[];self.side={};self.last_tick=-1;self.mover=0
        self.hold_pose=None;self.entrance_set=False;self.actually_injected=False;self.travel=[0.,0.]
        self.last=None;self.corr=0;self.events=r['events'];self.arm_permit=[];self.update_count=0
        self.review_prior=None;self.review_prior_cut=None;self.accepted_staging=None;self.accepted_staging_tick=None
        self.review_work=None;self.closed_work_count=0
    def event(self,kind,**v):
        if kind=='review':
            row=self.fresh('READ')
            entrance_q=self.p.report.get('entrance_q')
            _ensure(v.get('tick')==row.get('tick') and row.get('closed') is True and self.p.closed() and
                row.get('wall_ms',201)<=200 and row.get('observer_wall_ms',201)<=200 and entrance_q is not None and
                np.allclose(self.joints(),entrance_q,rtol=0,atol=1e-6),'review is not a fresh closed entrance observation')
            primary=0. if row['action']=='UNCUT' else row.get('s_hat_mm')
            _ensure(finite_scalar(primary),'nonfinite READ primary scalar')
            work=self.review_work
            _ensure(work is not None and work['index']==self.closed_work_count and work['closures']==self.p.closures and
                work['tag'] in ('closed_secondary','entrance_work_ref','view_recheck') and
                np.allclose(self.joints(),work['joints'],rtol=0,atol=1e-7),'review lacks immediately preceding bound closed WORK')
            secondary=work['mm']
            conflict=primary is not None and secondary is not None and abs(primary-secondary)>.80
            status='UNKNOWN' if conflict else row['action']
            _ensure(v.get('primary_mm')==primary and v.get('work_mm')==secondary and v.get('status')==status and
                v.get('conflict')==conflict,'spoofed review scalar/status')
            v=dict(v,primary_mm=primary,work_mm=secondary,status=status,conflict=conflict,
                bound_work_tick=work['tick'],bound_work_tag=work['tag'])
            if not conflict and status in ('UNCUT','BELOW_CERT') and primary is not None:
                self.review_prior=0. if status=='UNCUT' else float(primary)
                self.review_prior_cut=self.p.closures
            else:
                self.review_prior=None;self.review_prior_cut=None
        if kind=='support' and v['transition']=='RECOVER_TENSION':
            row=self.fresh('HOLD')
            _ensure(not self.arm_permit and self.update_count<4 and row['action']=='would_pull' and
                row['e_out_mm']>.12 and 0<=row['MAD_out_mm']<=.15 and row['wall_ms']<=200,'no fresh positive support permit')
            target=min(.0015*row['e_out_mm'],.0006,.0015-max(self.travel))
            _ensure(v['micro_m'] and all(0<m<=.00015+1e-15 for m in v['micro_m']) and
                abs(sum(v['micro_m'])-target)<1e-12,'support budget mismatch')
            self.arm_permit=[(i,m) for m in v['micro_m'] for i in (0,1)];self.update_count+=1
        self.events.append(dict(kind=kind,epoch=self.epoch,world_tick=self.w.ticks,**v))
    def token(self):return self.epoch,self.w.ticks
    def joints(self):return self.w._tool_q(self.w.cutter)[0].copy()
    def capture(self,state,ref,closed,rec,tag,prior_mm=None):
        w,p=self.w,self.p
        use_prior=None
        if state=='WORK':
            _ensure(self.entrance_set,'WORK before latched entrance')
            if not ref and not closed and tag=='open_closure_gate':
                _ensure(type(prior_mm) is float and self.review_prior is not None and self.review_prior_cut==p.closures and
                    abs(prior_mm-self.review_prior)<=1e-12,'unbound open-gate prior')
                use_prior=float(self.review_prior)
            else:
                _ensure(prior_mm is None,'prior outside open closure gate')
        for attempt in range(2):
            p.guard(recovering=rec);_ensure(p.closed()==closed,'unexpected jaws at shutter')
            if state=='READ':_ensure(p.stationary() and np.allclose(w.target_of(w.view),[0.,4.5,.088],rtol=0,atol=1e-7),'review pose veto')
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
            pkt,meta,side,z,start,t0=raw(w,self.e,seq)
            self.pipe.image[:]=pkt[0];self.pipe.depth[:]=pkt[1]
            request=dict(state=state,reference=ref,epoch=stamp[0],tick=stamp[1],K=meta['K'],R=meta['R'],t=meta['t'])
            if state=='WORK':request['prior_mm']=use_prior
            out=self.pipe.request(request)
            _ensure((out['epoch'],out['tick'])==stamp==self.token() and out['state']==state and
                p.closed()==closed and np.allclose(q0,self.joints(),rtol=0,atol=1e-7),'stale/mismatched optical reply')
            wall=(time.perf_counter_ns()-t0)*1e-6
            action=out['action'];original=out.get('raw_action',action)
            if wall>200:action='timeout'
            out=dict(out,action=action,raw_action=original,observer_wall_ms=out['wall_ms'],wall_ms=wall)
            if ref:
                ok=action=={'HOLD':'in_band','READ':'UNCUT','WORK':'work'}[state]
                if state=='WORK':ok=ok and out.get('chart') is not None and out.get('tool') is not None and out.get('view') is not None
                if state=='HOLD' and not self.entrance_set:ok=ok and out.get('staging') is not None
                ack=self.pipe.request(dict(commit=ok,tick=stamp[1],state=state))
                _ensure(ack['committed'] is ok,'reference commit mismatch')
                if ok and state=='HOLD' and not self.entrance_set:
                    self.accepted_staging=copy.deepcopy(out['staging']);self.accepted_staging_tick=stamp[1]
                if ok and state=='HOLD' and self.entrance_set:self.hold_pose=w.camera()
            receipt=dict(meta,epoch=self.epoch,serial=seq,state=state,reference=ref,closed=closed,tag=tag,
                attempt_at_pause=attempt+1,shutter_to_reply_ms=(time.perf_counter_ns()-start)*1e-6,decision=out)
            self.saved.append((dict(rgb=pkt[0],depth=pkt[1],native_depth=z,K=meta['K']),side))
            self.r['frames'].append(receipt)
            if action=='timeout' and closed and attempt==0:
                self.event('timeout_reshoot',source_serial=seq,state=state)
                continue
            if state=='WORK' and closed:
                self.closed_work_count+=1
                if action=='work' and tag in ('closed_secondary','entrance_work_ref','view_recheck'):
                    secondary=0. if out.get('uncut') else out.get('mm')
                    _ensure(finite_scalar(secondary),'nonfinite closed WORK review scalar')
                    self.review_work=dict(index=self.closed_work_count,tick=stamp[1],closures=p.closures,tag=tag,
                        mm=None if secondary is None else float(secondary),joints=self.joints())
            result=dict(out,ecm=meta['ecm'],R=meta['R'],t=meta['t'],focal=meta['K'][2],tag=tag,reference=ref,closed=closed)
            self.last=result;return result
        raise AssertionError('unreachable exposure loop')
    def fresh(self,state):
        out=self.last
        _ensure(out is not None and (out['epoch'],out['tick'])==self.token() and out['state']==state and out['action']!='timeout','expired action credential')
        return out
    def solve(self,xyz,d,op):
        s=self.fresh('WORK');_ensure(s['tool'] is not None and s['chart'] is not None,'IK without complete work')
        w=self.w;q,ws=w._tool_q(w.cutter)
        a=drv.ik.solve(w.args.model.pose,q,w._tool_limits(w.cutter,ws),xyz,d,op,axis_col=2,yaw_col=0)
        if not a['converged'] or np.min(4.5-np.abs(a['q'][:2]))<1.5:raise Stop('bounded optical IK/reserve refused')
        return a['q']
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
            entrance=np.asarray(staging['entrance'],dtype=float);d=np.asarray(staging['direction'],dtype=float);op=np.asarray(staging['opening'],dtype=float)
            _ensure(entrance.shape==(3,) and d.shape==(3,) and op.shape==(3,) and np.isfinite(entrance).all() and
                np.isfinite(d).all() and np.isfinite(op).all() and abs(np.linalg.norm(d)-1)<1e-5 and
                abs(np.linalg.norm(op)-1)<1e-5 and abs(d@op)<1e-5,'invalid staging vectors')
        except (TypeError,ValueError,KeyError):
            raise Stop('invalid staging vectors')
        w=self.w;q,ws=w._tool_q(w.cutter)
        a=drv.ik.solve(w.args.model.pose,q,w._tool_limits(w.cutter,ws),entrance,d,op,axis_col=2,yaw_col=0)
        if not a['converged'] or np.min(4.5-np.abs(a['q'][:2]))<1.5:raise Stop('bounded staging IK/reserve refused')
        if np.allclose(a['q'],self.ready,rtol=0,atol=1e-6):raise Stop('staging entrance equals ready')
        return a['q']
    def moved(self):self.epoch+=1;self.last=None
    def move(self,q,closed):
        self.review_work=None
        self.p.tool(q,closed);self.event('tool_move',closed=closed,q=list(map(float,q)));self.moved()
    def grip(self,opened):
        row=self.fresh('WORK');_ensure(row['tool'] is not None and row['chart'] is not None and self.p.closures<5,'jaw credential/budget')
        self.p.jaw(opened)
        self.review_work=None
        if opened is False:self.review_prior=None;self.review_prior_cut=None
        self.event('grip',opened=opened,source_tick=row['tick']);self.moved()
    def camera(self,q,mode,rec):
        w,p=self.w,self.p;q=np.asarray(q,float);pre=np.asarray(w.target_of(w.view));before=self.joints();p.guard(recovering=rec)
        _ensure(p.stationary() and q.shape==(3,) and -2.-1e-9<=q[0]<=4.5+1e-9 and -1.5-1e-9<=q[1]<=4.5+1e-9,'guarded camera envelope')
        if mode=='feedback':
            self.fresh('WORK')
            _ensure(self.corr<3 and np.linalg.norm(q[:2]-pre[:2])<=1.25+1e-9 and abs(pre[2]-q[2])<1e-10,'camera correction budget')
            self.corr+=1
        if not np.allclose(pre,q,rtol=0,atol=1e-7):
            _ensure(w.command(w.view,*q,25),'ECM motion refused');p.guard(recovering=rec)
            _ensure(p.stationary() and np.allclose(self.joints(),before,rtol=0,atol=1e-6) and np.allclose(w.target_of(w.view),q,rtol=0,atol=1e-7),'ECM readback')
            self.event('camera',mode=mode,original=pre.tolist(),actual=list(w.target_of(w.view)));self.moved()
    def arm(self,i,step):
        p=self.p;_ensure(self.arm_permit and self.arm_permit.pop(0)==(i,step) and p.stationary() and
            0<step<=.00015+1e-15 and self.travel[i]+step<=.0015+1e-15,'unbound or over-budget actuator request')
        arm=(self.w.primary,self.w.assist)[i];ok=old.arm_step(p,arm,step,self.r['support_steps'])
        if ok:self.travel[i]+=step
        self.moved();return bool(ok)
    def entrance(self,q):
        _ensure(not self.entrance_set and np.allclose(self.joints(),q,rtol=0,atol=1e-6),'bad entrance latch')
        self.p.report['entrance_q']=np.asarray(q).tolist();self.entrance_set=True
    def fixture_hook(self):
        p,w=self.p,self.w
        _ensure(p.stationary(),'disturbance outside entrance')
        if p.closures!=2 or self.actually_injected:return
        case=self.e['scenario'];self.actually_injected=True
        if case=='relax_large':
            for _ in range(5):
                for a in (w.primary,w.assist):_ensure(old.arm_step(p,a,-.0003,self.r['injection_steps']),'ramped disturbance veto')
            self.moved()
        elif case=='view_bias':
            self.camera(np.asarray(w.target_of(w.view))+[-2.5,-1.,0.],'fixture_bias',False)
        elif case.startswith('occlusion_'):
            p.guard();p.occlude();p.guard();self.moved()
        self.event('fixture_checkpoint',case=case,closures=p.closures)
    def withdrawal(self,q):
        row=self.fresh('READ');p=self.p;w=self.w
        _ensure(p.stationary() and row['action']=='TARGET_CERT' and np.array_equal(q,self.ready) and p.closures<=5,'withdrawal permit')
        p.guard()
        def edges():
            with w.truth.purpose('safety_monitor'):return np.asarray(w.call('tissueConstraints'),dtype='<i8').reshape(-1,3)
        self.side['before']=edges();self.move(q,True);self.side['after']=edges()
        _ensure(np.array_equal(self.side['before'],self.side['after']) and np.allclose(q,self.joints(),rtol=0,atol=1e-6) and p.closed(),'withdrawal structural/readback veto')
        p.guard();self.r['ready_closed']=True;self.event('withdrawal',source_tick=row['tick'],edges_unchanged=True)
    def capabilities(self):
        rig={k:self.w.arm_cfg[self.w.view][k] for k in ('transverse_x','transverse_y','axis_home','rcm_world','limits')}
        return IO(self.capture,self.token,self.joints,self.solve,self.solve_staging,self.move,self.camera,self.grip,self.arm,
            lambda:self.p.guard(),self.entrance,self.fixture_hook,self.withdrawal,tuple(self.w.args.model.blade_local()),rig,self.event)


def initialize(w):
    geo=c.read(drv.cfg.PROTO)['fixture'];_ensure(w.truth.strict and not w.markers and w.check_roles()[0] and w.call('homeRCM') is True,'role/home')
    w.steps(20)
    for q in w.task['planning']['command_sequence_checked'][:2]:_ensure(w.call('setRCMTarget',w.index[w.cutter],*q) is True,'ready approach')
    w.steps(30);_ensure(w.jaws_closed() and w.command(w.view,*WORK,25),'initial camera')
    ready=w._tool_q(w.cutter)[0].copy();_ensure(np.array_equal(ready,geo['ready_q']),'ready drift')
    base=w.fixture(geo)
    for a in (w.primary,w.assist):
        ok,msg=w.grasp(a,w.grasp_points[a]);_ensure(ok,msg)
    for a in (w.primary,w.assist):_ensure(w.retract(a,.0002),'preload veto')
    w.steps(30);p=drv.OfflinePort(w,base,{'terminal_target_mm':9});p.native_guard=drv.FrozenPort._guard;p.guard()
    return p,ready


def episode(j,binding):
    c.require_live()
    registered=c.read(c.OUT/'live_started.json')
    expected_sources={c.key(p):c.sha(p) for p in c.SOURCES}
    _ensure(j in c.matrix() and binding==registered and set(registered)=={'protocol','deployment','sources'} and
        registered.get('protocol')==c.sha(c.PROTO) and registered.get('deployment')==c.sha(c.DEPLOY) and
        registered.get('sources')==expected_sources,'unregistered live job/binding')
    folder=c.STORE/j['id'];folder.mkdir(exist_ok=False);p=station=pipe=proc=client=w=None
    r=dict(job=j,binding=binding,attempt=1,frames=[],events=[],support_steps=[],injection_steps=[],outcome='infrastructure_error',
        ready_closed=False,simulator_exited=False,observer_exited=False,strict=False)
    task=c.read(c.ROOT/'config/task/cut_task.json');task['sheet']=u.staging.sheet(j['guide_band_m'])
    task['perception'].update(markers=False,mode='off',exclude_tcp_marker=True,material_pattern=False)
    model=u.CutterFK(**{k:np.array(v) if isinstance(v,list) else v for k,v in c.read(c.ROOT/u.spec.FK)['calibration'].items()})
    with TemporaryDirectory(prefix='s2c_world_') as tmp,(folder/'sim.log').open('xb') as log:
        try:
            pipe=Pipe(0);r['observer_start']=pipe.start()
            assert not old.pid_list() and not any(u.port_open(n) for n in (c.PORT,c.PORT+20))
            proc=subprocess.Popen([str(u.SIM_EXE),'-h',f'-GzmqRemoteApi.rpcPort={c.PORT}',f'-GwsRemoteApi.port={c.PORT+20}'],
                stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,COPPELIASIM_USER_SETTINGS_FOLDER_SUFFIX='_s2c_25310'))
            r['pid']=proc.pid;deadline=time.monotonic()+100
            while not u.port_open(c.PORT):
                if proc.poll() is not None or time.monotonic()>deadline:raise TimeoutError('simulation startup')
                time.sleep(.25)
            args=SimpleNamespace(host='127.0.0.1',port=c.PORT,timeout=90.,stage_dir=Path(tmp),scene=c.ROOT/u.spec.SCENE,trace=False,
                printed=False,model=model,scenario='nominal',occlusion_probe=None)
            client,sim=u.connect(args);w=u.Stage(client,sim,args,task,mode='full')
            _ensure(w.truth.strict and not w.markers and w.perc_mode=='off' and w.controller_sha256==c.v1.STAGE,'unexpected staged world')
            p,ready=initialize(w);station=Station(w,p,j,r,pipe,ready);r['ready_q']=ready.tolist()
            run_optical(station.capabilities());_ensure(r['ready_closed'],'missing guarded withdrawal');r['outcome']='DONE'
        except Exception as exc:
            r.update(outcome='optical_hold' if isinstance(exc,Stop) else 'mechanical_veto' if isinstance(exc,drv.MotionVeto) else
                'contamination' if isinstance(exc,drv.Contamination) else 'infrastructure_error',error=str(exc),traceback=traceback.format_exc())
        finally:
            try:
                if w is not None:
                    w.hold();r.update(strict=w.truth.strict,stage_sha256=w.controller_sha256,rcm=w.call('getRCMStats'),actuator_log=w.event_log,
                        commands=w.commands,end_tick=w.ticks)
                    if p is not None:
                        r.update(closures=p.closures,guard_calls=p.guard_calls,mechanical_veto=p.report.get('mechanical_veto'),
                            closed=p.closed(),end_q=w._tool_q(w.cutter)[0].tolist(),obstacle_position_count=len(p.positions))
                    if w.sheet_origin is not None:
                        with w.truth.purpose('scoring'):
                            z=dict(nodes=w.truth.nodes(),edges=np.asarray(w.call('tissueConstraints'),dtype='<i8').reshape(-1,3),
                                rest=w.cutline_rest_m.copy(),model_strain=w.cut_line_tension())
                            r['final_tissue']=w.truth.tissue_stats()
                        with (folder/'final_scoring.npz').open('xb') as f:np.savez(f,**z,**(station.side if station else {}))
                    tagged=w.truth.reads_by_purpose;r.update(truth=tagged,unauthorized=sum(w.truth.reads.values())-
                        sum(sum(v.values()) for k,v in tagged.items() if k in ALLOWED))
                if client:u.stop_simulation(client,sim)
            except Exception:r.update(outcome='cleanup_error',cleanup_error=traceback.format_exc())
            finally:
                try:
                    if client:client.socket.close(linger=0);client.context.term()
                finally:
                    if proc:
                        if proc.poll() is None:proc.terminate()
                        try:proc.wait(12)
                        except subprocess.TimeoutExpired:proc.kill();proc.wait()
                        proc.stdin.close();r['simulator_exited']=proc.poll() is not None
                    if pipe:
                        pipe.close();r['observer_exited']=pipe.proc is not None and pipe.proc.poll() is not None
    r['ports_free']=not any(u.port_open(n) for n in (c.PORT,c.PORT+20))
    if station:
        for i,(im,side) in enumerate(station.saved):
            for name,data in (('sensor',im),('scoring',side)):
                f=folder/f'{name}_{i:03}.npz'
                with f.open('xb') as stream:np.savez(stream,**data)
                r['frames'][i][name+'_sha256']=c.sha(f)
    c.put(folder/'episode.json',r);return r


def main():
    c.require_live();c.start('live');protocol=c.read(c.PROTO);assert protocol['jobs']==c.matrix()
    prereq=c.read(c.PARENT);assert prereq['head']==c.HEAD
    for folder in (c.D,c.D.with_name('s2u3a_v1'),c.A1.parent,c.B1.parent,c.PARENT.parent):
        for path,h in c.read(folder/'delivery_manifest.json')['sha256'].items():
            if path.startswith(('scripts/','config/')):c.checked(c.ROOT/path,h)
    assert not old.pid_list() and not any(u.port_open(i) for i in (c.PORT,c.PORT+20))
    c.historical()
    b=dict(protocol=c.sha(c.PROTO),deployment=c.sha(c.DEPLOY),sources={c.key(p):c.sha(p) for p in c.SOURCES})
    c.put(c.OUT/'live_started.json',b)
    for j in protocol['jobs']:
        r=episode(j,b);print(j['id'],r['outcome'],r.get('error',''),len(r['frames']),'exposures',flush=True)
        if (r['outcome'] in ('contamination','cleanup_error') or not r['strict'] or r.get('unauthorized',1)!=0 or
            not r['ports_free'] or not r['simulator_exited'] or not r['observer_exited'] or old.pid_list()):break


if __name__=='__main__':main()
