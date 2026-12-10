"""Eight independent World B simulations. Only the protected support arms are visually driven."""
import json
import os
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from queue import Queue,Empty
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
import traceback
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'learn'))
import s2b_protocol_v2 as c
from s2b_m6a_policy import Policy
import stage2_world_b_driver_v3 as drv
from diag_stage2_world_b_bounds_v1 import pid_list
from render_twin_unprinted import make_stream_rgbd

u1=drv.u1
def _ensure(ok,msg): return drv.require(ok,msg)
WORK=[3.,0.,.080]
PURPOSES={'dataset_label','safety_monitor','retractor_planning','sensor_render','scoring'}


class Refused(RuntimeError):pass


class PolicyGate:
    """Even a rejected I/O attempt inside the scalar decision path invalidates isolation."""
    def __init__(self):
        self.active=False;self.denied=0
        sys.addaudithook(self.audit)
    def audit(self,event,args):
        if self.active and (event in ('open','os.listdir','os.scandir','sys._getframe','sys._current_frames','import')
                            or event.startswith(('socket.','subprocess.','ctypes.'))):
            self.denied+=1;raise PermissionError('no external capability during support decision')
    def consume(self,policy,row,epoch,tick):
        self.active=True
        try:return policy.consume(row,epoch,tick)
        finally:self.active=False


class Bridge:
    """Single-slot optical mailbox. No simulator handle, pickle, filenames or job metadata on the wire."""
    def __init__(self,epoch):
        self.epoch=epoch;self.proc=None;self.mem=SharedMemory(create=True,size=1280*960*7)
        self.image=np.ndarray((960,1280,3),'u1',self.mem.buf)
        self.depth=np.ndarray((960,1280),'<f4',self.mem.buf,1280*960*3);self.q=Queue()
    def start(self):
        self.proc=subprocess.Popen([str(c.ROOT/'.venv-learn/Scripts/python.exe'),'-B',str(c.HERE/'s2b_m6a_worker_v2.py'),
            self.mem.name,str(self.epoch)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='ascii',bufsize=1)
        def pipe():
            try:
                for line in self.proc.stdout:self.q.put(line)
            finally:self.q.put(None)
        Thread(target=pipe,daemon=True).start()
        ack=self.receive(100)
        assert ack['ready'] is True and ack['sha256']==c.PINS[c.WEIGHT] and ack['epoch']==self.epoch and ack['synthetic_warmups']==5
        return ack
    def receive(self,timeout):
        try:s=self.q.get(timeout=timeout)
        except Empty:raise TimeoutError('optical worker unavailable')
        if s is None:raise RuntimeError('optical worker closed its channel')
        return json.loads(s)
    def measure(self,op,tick,im,z,K,t0):
        self.image[:]=im;self.depth[:]=z
        msg=dict(op=op,epoch=self.epoch,tick=tick,K=K.tolist())
        self.proc.stdin.write(json.dumps(msg)+'\n');self.proc.stdin.flush()
        try:row=self.receive(5)
        except TimeoutError:
            return dict(epoch=self.epoch,tick=tick,action='timeout',raw_action=None,wall_ms=(time.perf_counter_ns()-t0)*1e-6,
                observer_wall_ms=None,cuda_ms=None,e_out_mm=None,MAD_out_mm=None,pair=None,rows=[])
        wall=(time.perf_counter_ns()-t0)*1e-6
        assert set(row)=={'epoch','tick','action','e_out_mm','MAD_out_mm','pair','rows','wall_ms','cuda_ms','raw_action'}
        assert row['epoch']==self.epoch and row['tick']==tick
        row.update(observer_wall_ms=row['wall_ms'],wall_ms=wall)
        if wall>200:row['action']='timeout'
        return row
    def close(self):
        if self.proc:
            self.proc.stdin.close()
            try:self.proc.wait(timeout=12)
            except subprocess.TimeoutExpired:self.proc.terminate();self.proc.wait(12)
            self.proc.stdout.close()
        del self.image,self.depth
        self.mem.close();self.mem.unlink()


def same_pose(port,pose):
    w=port.w;R,t=w.camera()
    return (port.stationary() and np.allclose(w.target_of(w.view),WORK,rtol=0,atol=1e-7) and
        np.allclose(R,pose[0],rtol=0,atol=1e-7) and np.allclose(t,pose[1],rtol=0,atol=1e-7))


def shutter(port,job,serial,loaded_pose):
    w=port.w;s=w.sim;begin=time.perf_counter_ns();tick=w.ticks
    _ensure(same_pose(port,loaded_pose),'not on reference work pose')
    assert w.truth.strict and not w.markers and abs(s.getObjectFloatParam(w.cam,s.visionfloatparam_perspective_angle)-np.deg2rad(70))<1e-6
    green={n:u1.optics(s,w.by[v['alias']]) for n,v in w.green.items()}
    hidden=len(green)==3 and all(x==w.green[n]['after'] and x[1]==0 and not x[0]&w.green[n]['render_bit'] for n,x in green.items())
    _ensure(hidden,'green marker readback veto')
    with w.truth.purpose('sensor_render'):
        nodes=w.truth.nodes();edges=np.asarray(w.call('tissueConstraints'),dtype=np.int64).reshape(-1,3)
    R,t=w.camera();s.setIntArray2Property(w.cam,'resolution',[1280,960])
    try:
        s.handleVisionSensor(w.cam);raw,rs=s.getVisionSensorImg(w.cam);buf,ds=s.getVisionSensorDepth(w.cam,1)
        assert list(rs)==list(ds)==[1280,960]
    finally:s.setIntArray2Property(w.cam,'resolution',[640,480])
    raw=np.frombuffer(raw,np.uint8).reshape(960,1280,3)[::-1];native=np.frombuffer(buf,'<f4').reshape(960,1280)[::-1].copy()
    intr=np.array([1280,960,640/np.tan(np.deg2rad(35)),w.far])
    im=u1.render_unprinted_twin(raw,native,intr,(nodes.reshape(-1,3)-t)@R,edges,job['appearance_seed'])
    counts=u1.colour_counts(im)
    if any(counts.values()):raise drv.Contamination(str(counts))
    # A write-only scoring sidecar; caller never indexes this payload while choosing actions.
    with w.truth.purpose('scoring'):
        score=dict(nodes=nodes,edges=edges,model_strain=float(w.cut_line_tension()),rest=w.cutline_rest_m.copy())
    assert w.ticks==tick and same_pose(port,loaded_pose)
    log=dict(serial=serial,tick=tick,palette=counts,hidden=hidden,green_readback=green,no_staged_markers=not w.markers,
        ecm_work=w.target_of(w.view),camera_R=R.tolist(),camera_t=t.tolist(),closed_entrance=True,rgbd_seed=job['rgbd_seeds'][serial])
    im,z,_=make_stream_rgbd(im,native,intr,job['sigma_m'],log['rgbd_seed'])
    t0=time.perf_counter_ns()
    return (im,z,intr),dict(rgb=im,depth=z,native_depth=native,intrinsics=intr),score,log,t0,begin


def setup(w):
    geo=c.read(drv.cfg.PROTO)['fixture']
    _ensure(w.truth.strict and not w.markers and w.check_roles()[0] and w.call('homeRCM') is True,'home/role veto')
    w.steps(20)
    for q in w.task['planning']['command_sequence_checked'][:2]:_ensure(w.call('setRCMTarget',w.index[w.cutter],*q) is True,'ready refused')
    w.steps(30);_ensure(w.jaws_closed() and w.command(w.view,*WORK,25),'work pose refused')
    ready=w._tool_q(w.cutter)[0].copy();_ensure(np.array_equal(ready,geo['ready_q']),'preload ready mismatch')
    baseline=w.fixture(geo)
    for arm in (w.primary,w.assist):
        ok,why=w.grasp(arm,w.grasp_points[arm]);_ensure(ok,why)
    for arm in (w.primary,w.assist):_ensure(w.retract(arm,.0002),'preload refused')
    w.steps(30);p=drv.OfflinePort(w,baseline,{'terminal_target_mm':9});p.native_guard=drv.FrozenPort._guard
    p.guard();centres,k=p.geometry();_ensure(k==0,'damaged before reference')
    entrance=p.solve(centres[0]-.005*w.v);p.tool(entrance,True);p.report['entrance_q']=entrance.tolist()
    return p,entrance,ready


def advance(p,entrance):
    """Identical frozen v3 two-bite tool waypoints. No M5 estimator and no post-checkpoint cutter action."""
    w=p.w
    for expected,target in ((0,3),(3,5)):
        # Same bilateral settling time as v3's review round trip, at fixed work ECM.
        p.guard();w.steps(50);p.guard();centres,k=p.geometry();_ensure(k==expected,'initial bite checkpoint mismatch')
        end=centres[target]-.0004*w.v;advance=.003 if not p.closures else .002
        approach=p.solve(end-advance*w.v);p.tool(approach,True);q=p.solve(end)
        p.jaw(True);p.tool(q,False);p.jaw(False);p.tool(approach,True);p.tool(entrance,True)
    p.guard();w.steps(50);p.guard()
    _ensure(p.stationary() and p.closures==2 and p.geometry()[1]==5,'two-bite checkpoint refused')


def arm_step(p,arm,step,events):
    """Only a bounded scalar enters the native protected actuator. No signed truth is returned to the policy."""
    p.guard(recovering=True);row=dict(arm=arm,step_m=step,tick=p.w.ticks,accepted=False);events.append(row)
    row['accepted']=bool(p.w.retract(arm,step));row['end_tick']=p.w.ticks
    if not row['accepted']:return False
    p.guard(recovering=True);return True


def exercise(w,e,r,bridge,saved):
    p,entrance,ready=setup(w);pose=tuple(a.copy() for a in w.camera())
    r.update(entrance_q=entrance.tolist(),ready_q=ready.tolist(),graspers=[w.primary,w.assist])
    fsm=Policy(bridge.epoch);gate=PolicyGate()
    def sample(role,recovering):
        p.guard(recovering=recovering)
        pkt,opt,side,log,t0,begin=shutter(p,e,len(r['frames']),pose)
        saved.append((opt,side));r['frames'].append(log);log['role']=role
        row=bridge.measure('ref' if role=='loaded_ref' else 'read',w.ticks,*pkt,t0)
        # In stepping mode the scene cannot move during inference. Check again before
        # authorizing the receipt, and count the pose readback against the deadline.
        _ensure(same_pose(p,pose) and row['tick']==w.ticks,'stale optical receipt')
        row['wall_ms']=(time.perf_counter_ns()-t0)*1e-6
        if row['wall_ms']>200:row['action']='timeout'
        log.update(optical=row,shutter_to_reply_ms=(time.perf_counter_ns()-begin)*1e-6)
        return row,log
    def demand(ok,s):
        if not ok:raise Refused(s)
    try:
        row,_=sample('loaded_ref',False)
        demand(row['action']=='in_band','no valid on-time optical reference')
        advance(p,entrance);r['checkpoint']=dict(prefix_mm=5,closures=p.closures,tick=w.ticks,closed=p.stationary())
        if e['scenario']=='relax_large':
            for _ in range(5):
                for a in (w.primary,w.assist):_ensure(arm_step(p,a,-.0003,r['injection']),'injection refused')
        # Recovering mode is allowed ONLY here, stationary at the closed entrance. Normal guard before any return.
        while True:
            row,log=sample('checkpoint' if len(r['frames'])==1 else 'confirmation' if fsm.consecutive else 'post_update',True)
            log['state'],micro=gate.consume(fsm,row,bridge.epoch,w.ticks)
            if log['state']=='HOLD':raise Refused('policy hold: '+row['action'])
            if log['state']=='COMPLETE':break
            if log['state']=='CONFIRM_SECOND_READ':
                p.guard(recovering=True);w.steps(1);continue
            assert log['state']=='RECOVER_TENSION' and micro and 0<sum(micro)<=.0006+1e-15
            _ensure(row['tick']==w.ticks,'stale at actuator')
            events=[];rec=dict(source_serial=log['serial'],requested_m=sum(micro),micro_m=list(micro),events=events,completed=False)
            r['updates'].append(rec)
            for step in micro:
                for a in (w.primary,w.assist):
                    _ensure(0<step<=.00015+1e-15,'microstep bound')
                    travel=sum(z['step_m'] for u in r['updates'] for z in u['events'] if z['arm']==a and z['accepted'])
                    _ensure(travel+step<=.0015+1e-15,'actuator travel veto')
                    if not arm_step(p,a,step,events):
                        fsm.refuse();raise Refused('actuator refused')
            rec['completed']=True
        r['normal_guard']=bool(p.guard());p.tool(ready,True);p.guard()
        r['ready_closed']=bool(p.closed() and np.allclose(w._tool_q(w.cutter)[0],ready,rtol=0,atol=1e-6))
        w.hold();r['outcome']='complete' if r['ready_closed'] else 'ready_refused'
    finally:
        r.update(closures=p.closures,guard_calls=p.guard_calls,mechanical_veto=p.report.get('mechanical_veto'),policy_io_attempts=gate.denied)


def episode(e,binding):
    folder=c.STORE/e['id'];folder.mkdir();epoch=e['index']+1;saved=[]
    r=dict(job=e,binding=binding,attempt=1,frames=[],injection=[],updates=[],outcome='infrastructure_error',
           strict=False,ready_closed=False,normal_guard=False,simulator_exited=False,observer_exited=False)
    proc=client=sim=w=bridge=None
    task=c.read(c.ROOT/'config/task/cut_task.json');task['sheet']=u1.staging.sheet(e['guide_band_m'])
    task['perception'].update(markers=False,mode='off',exclude_tcp_marker=True,material_pattern=False)
    model=u1.CutterFK(**{k:np.array(v) if isinstance(v,list) else v for k,v in c.read(c.ROOT/u1.spec.FK)['calibration'].items()})
    with TemporaryDirectory(prefix='s2b_m6a_') as tmp,(folder/'sim.log').open('xb') as log:
        try:
            bridge=Bridge(epoch);r['observer_start']=bridge.start()
            assert not pid_list() and not any(u1.port_open(n) for n in (c.PORT,c.PORT+20))
            proc=subprocess.Popen([str(u1.SIM_EXE),'-h',f'-GzmqRemoteApi.rpcPort={c.PORT}',f'-GwsRemoteApi.port={c.PORT+20}'],
                stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,COPPELIASIM_USER_SETTINGS_FOLDER_SUFFIX='_s2b_m6a_25210'))
            r['pid']=proc.pid;deadline=time.monotonic()+100
            while not u1.port_open(c.PORT):
                if proc.poll() is not None or time.monotonic()>deadline:raise TimeoutError('sim startup')
                time.sleep(.25)
            args=SimpleNamespace(host='127.0.0.1',port=c.PORT,timeout=90.,stage_dir=Path(tmp),scene=c.ROOT/u1.spec.SCENE,
                trace=False,printed=False,model=model,scenario='nominal',occlusion_probe=None)
            client,sim=u1.connect(args);w=u1.Stage(client,sim,args,task,mode='full')
            _ensure(w.truth.strict and not w.markers and w.perc_mode=='off' and w.controller_sha256==c.STAGE,'world or isolation mismatch')
            exercise(w,e,r,bridge,saved)
        except Exception as exc:
            r.update(outcome='optical_or_actuator_hold' if isinstance(exc,Refused) else 'mechanical_veto' if isinstance(exc,drv.MotionVeto)
                else 'contamination' if isinstance(exc,drv.Contamination) else 'infrastructure_error',error=traceback.format_exc())
        finally:
            try:
                if w is not None:
                    w.hold();r.update(rcm=w.call('getRCMStats'),stage_sha256=w.controller_sha256,commands=w.commands,actuator_log=w.event_log)
                    if w.sheet_origin is not None:
                        with w.truth.purpose('scoring'):
                            r['final_tissue']=w.truth.tissue_stats();r['final_strain']=float(w.cut_line_tension())
                            final=dict(nodes=w.truth.nodes(),edges=np.asarray(w.call('tissueConstraints')).reshape(-1,3))
                        with (folder/'final_scoring.npz').open('xb') as out:np.savez(out,**final)
                    tagged=w.truth.reads_by_purpose;actual=sum(w.truth.reads.values())
                    r.update(strict=w.truth.strict,truth=tagged,truth_total=actual,
                        unauthorized=actual-sum(sum(x.values()) for k,x in tagged.items() if k in PURPOSES))
                if client:u1.stop_simulation(client,sim)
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
                    if bridge:
                        bridge.close();r['observer_exited']=bridge.proc is not None and bridge.proc.poll() is not None
    r['ports_free']=not any(u1.port_open(n) for n in (c.PORT,c.PORT+20))
    for j,(opt,side) in enumerate(saved):
        for name,arr in (('optical',opt),('scoring',side)):
            dest=folder/f'{name}_{j:02}.npz'
            with dest.open('xb') as out:np.savez(out,**arr)
            r['frames'][j][name+'_file']=dict(name=dest.name,sha256=c.sha(dest))
    c.put(folder/'episode.json',r)
    return r


def main():
    c.start('live');pr=c.read(c.PROTO);assert pr['jobs']==c.matrix()
    # Authenticate the frozen optical and World B implementations, not just their manifest filenames.
    for folder in (c.D,c.D.with_name('s2u3a_v1'),c.A1.parent):
        m=c.read(folder/'delivery_manifest.json')
        for n,h in m['sha256'].items():
            if n.startswith(('scripts/','config/')):c.checked(c.ROOT/n,h)
    _ensure(c.sha(c.ROOT/'config/learn/markerless_stage2_d2_v3_registered.json')==
        c.read(c.D/'delivery_manifest.json')['protocol_sha256'],'World B protocol hash mismatch')
    assets={c.key(p):c.sha(p) for p in c.SOURCES}
    assert not pid_list() and not any(u1.port_open(n) for n in (c.PORT,c.PORT+20))
    b=dict(protocol=c.sha(c.PROTO),sources=assets);c.put(c.OUT/'live_started.json',b)
    for job in pr['jobs']:
        r=episode(job,b);print(job['id'],r['outcome'],'frames',len(r['frames']),'updates',len(r['updates']),flush=True)
        if (not r['ports_free'] or pid_list() or not r['observer_exited'] or
            not r['strict'] or r.get('unauthorized',1)!=0):break


if __name__=='__main__':main()
