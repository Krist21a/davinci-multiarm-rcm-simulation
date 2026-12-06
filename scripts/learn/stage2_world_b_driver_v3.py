"""Generative World B simulation-only label acquisition. No image may select a command."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
from types import FunctionType, SimpleNamespace
import traceback

import numpy as np

import stage2_d2_protocol_v3 as cfg
import stage2_world_b_capture as u1
import tool_pose_active_set as ik
import seam_damage_v2 as damage
from collect import atomic_npz
from run_m6_hinge_dev import Port as FrozenPort


class MotionVeto(RuntimeError):
    pass


class Contamination(RuntimeError):
    pass


def require(ok,msg):
    if not ok: raise MotionVeto(msg)


class OfflinePort(u1.TapePort):
    def __init__(self,w,baseline,ep):
        super().__init__(w,baseline,{'entrance_q':w._tool_q(w.cutter)[0].tolist()})
        self.ep=ep;self.guard_calls=0
        goal=cfg.envelope_goal(ep['terminal_target_mm'])
        def envelope(state,original_goal):
            assert original_goal==9
            return damage.within_envelope(state,goal)
        original=FrozenPort._guard
        self.native_guard=FunctionType(original.__code__,dict(original.__globals__,
            base=SimpleNamespace(within_envelope=envelope)),original.__name__)

    def _guard(self,recovering=False):
        self.guard_calls+=1
        try:
            return self.native_guard(self,recovering)
        except (RuntimeError,ValueError) as exc:
            raise MotionVeto(str(exc)) from exc

    def geometry(self):
        w=self.w
        with w.truth.purpose('dataset_label'):
            nodes=w.truth.nodes()
            score=self.baseline.score(w.call('tissueConstraints'))
        return nodes[:,11:13].mean(1),score['prefix_rows']

    def solve(self,xyz):
        w=self.w;q,ws=w._tool_q(w.cutter)
        d=ik.solve(w.args.model.pose,q,w._tool_limits(w.cutter,ws),xyz,w.v,-w.u,axis_col=2,yaw_col=0)
        require(d['converged'] and np.all(4.5-np.abs(d['q'][:2])>=1.5),'bounded truth/FK solve or dual-axis reserve refused')
        return d['q']

    def tool(self,q,closed):
        w=self.w;self.guard()
        require(self.closed()==closed and w.tool_command(w.cutter,q),'guarded tool pose refused')
        self.guard();require(self.closed()==closed and np.allclose(w._tool_q(w.cutter)[0],q,atol=1e-6,rtol=0),'tool readback')

    def protected_ecm(self,q):
        w=self.w;before=w._tool_q(w.cutter)[0].copy()
        require(self.stationary(),'camera not at closed entrance')
        try: self.ecm(q)
        except ValueError as exc: raise MotionVeto(str(exc)) from exc
        require(self.stationary() and np.allclose(before,w._tool_q(w.cutter)[0],rtol=0,atol=1e-6),'camera changed cutter state')

    def jaw(self,opened):
        try: return super().jaw(opened)
        except ValueError as exc: raise MotionVeto(str(exc)) from exc

    def pull(self,step,n):
        try: return super().pull(step,n)
        except ValueError as exc: raise MotionVeto(str(exc)) from exc


def row_labels(edges,baseline):
    s=baseline.score(edges);alive=damage._alive(edges)
    dead={tuple(k) for k in damage.KEYS[~alive]}
    full=[]
    for j,faces in enumerate(s['faces']):
        full_dead=not any(faces)
        for i in (8,9,10,12,13,14):
            k=j*24+i
            full_dead|=all(edge in dead for edge in ((k,k+1),(k,k+25),(k+1,k+24)))
        if full_dead: full.append(j)
    touched=set((damage.ROW_ENDS[~alive]-1).tolist())
    assert max(full,default=-1)+1==s['farthest_row_end'] and max(touched,default=-1)+1==s['farthest_partial_row_end']
    return dict(label_full_rows=np.asarray(full,dtype=np.int64),
        label_partial_rows=np.asarray(sorted(touched-set(full)),dtype=np.int64),
        label_farthest_full_row_end=s['farthest_row_end'],label_farthest_partial_row_end=s['farthest_partial_row_end'],
        label_damage_within_9=damage.within_envelope(s,9),label_damage_within_10=damage.within_envelope(s,10),
        label_prefix_mm=s['prefix_rows'])


def shutter(port,folder,rec,role,recovering=False):
    w=port.w;s=w.sim;e=port.ep;port.guard(recovering=recovering)
    j=len(rec['frames']);seeds=cfg.frame_seeds(e['seed'],j);p=folder/f'frame_{j:03d}.npz'
    assert not p.exists()
    if role!='work_open': require(port.stationary(),'closed shutter outside entrance')
    # The harness never puts obstacle coordinates into the sensor packet.
    if port.obstacle is not None and e['scenario']=='occlusion_moving' and role not in ('review_closed','review_closed_ref'):
        port.offset(len(port.positions)-1)
    stamp=s.getSimulationTime();q,ws=w._tool_q(w.cutter);R,t=w.camera();ecm=w.target_of(w.view);grip=port.grip()
    with w.truth.purpose('dataset_label'):
        nodes=w.truth.nodes();edges=np.asarray(w.call('tissueConstraints'),dtype=np.int64).reshape(-1,3)
        mat=lambda alias:np.vstack((np.asarray(s.getObjectMatrix(w.by[alias],-1)).reshape(3,4),[0.,0.,0.,1.]))
        labels=row_labels(edges,port.baseline);k=labels['label_prefix_mm']
        labels.update(label_nodes=nodes,label_tissue_alive=edges,label_tcp_M=mat('psm2_tcp'),label_yaw_M=mat('psm2_dvrk_yaw_frame'),
            label_grip=w.call('getRCMStats')[w.index[w.cutter]-1]['grip'],label_jaw_rad=w.call('getWristState',w.index[w.cutter])['jaw'],
            label_cut_front=nodes[k,11:13].mean(0),label_cut_length_m=k*.001)
    assert list(s.getVisionSensorRes(w.cam))==[640,480] and abs(s.getObjectFloatParam(w.cam,s.visionfloatparam_perspective_angle)-np.deg2rad(70))<1e-6
    packet={};pal={}
    for pre,width,height in (('',640,480),('hd_',1280,960)):
        s.setIntArray2Property(w.cam,'resolution',[width,height]);s.handleVisionSensor(w.cam)
        rgb,rs=s.getVisionSensorImg(w.cam);z,ds=s.getVisionSensorDepth(w.cam,1)
        assert list(rs)==list(ds)==[width,height]
        rgb=np.frombuffer(rgb,np.uint8).reshape(height,width,3)[::-1];z=np.frombuffer(z,'<f4').reshape(height,width)[::-1].copy()
        intr=np.array([width,height,width*.5/np.tan(np.deg2rad(35)),w.far])
        rgb=u1.render_unprinted_twin(rgb,z,intr,(nodes.reshape(-1,3)-t)@R,edges,e['appearance_seed'])
        pal[pre or 'main']=u1.colour_counts(rgb)
        packet.update({pre+'rgb':rgb,pre+'depth':z,pre+'intrinsics':intr,pre+'cam_R':R,pre+'cam_t':t})
    s.setIntArray2Property(w.cam,'resolution',[640,480])
    assert s.getSimulationTime()==stamp and np.array_equal(w._tool_q(w.cutter)[0],q) and ecm==w.target_of(w.view) and np.array_equal(grip,port.grip())
    assert all(np.array_equal(a,b) for a,b in zip((R,t),w.camera()))
    green={key:u1.optics(s,w.by[v['alias']]) for key,v in w.green.items()}
    hidden=len(green)==3 and all(x==w.green[key]['after'] and x[1]==0 and not x[0]&w.green[key]['render_bit'] for key,x in green.items())
    fk=np.eye(4);fk[:3]=w.args.model.pose(q)
    prior=u1.make_stream_rgb_fk(packet['rgb'],packet['intrinsics'],fk,ws['jaw'],seeds['fk_seed'])
    atomic_npz(p.with_suffix(''),dict(**packet,**labels,sensor_fk_tcp_M=prior['corrupted_tcp_M'],sensor_fk_jaw_rad=prior['corrupted_jaw_rad']))
    rec['frames'].append(dict(name=p.name,sha256=cfg.sha(p),bytes=p.stat().st_size,role=role,ecm_q=ecm,closures=port.closures,
        stamp=stamp,closed=port.closed(),at_entrance=port.stationary(),encoder_q=q.tolist(),encoder_jaw_rad=ws['jaw'],prefix_mm=k,
        palette=pal,three_green_hidden=hidden,green_readback=green,travel_m={a:v.copy() for a,v in port.travel.items()},
        obstacle_step=len(port.positions)-1 if port.obstacle is not None else None,**seeds))
    if not hidden or any(any(x.values()) for x in pal.values()): raise Contamination('nonzero palette or green marker readback')


def collect(w,e,folder,r):
    work=e['ecm_work_ep'];geo=cfg.read(cfg.PROTO)['fixture']
    require(w.truth.strict and not w.markers and w.check_roles()[0] and w.call('homeRCM') is True,'initial home/role veto')
    w.steps(20)
    for q in w.task['planning']['command_sequence_checked'][:2]:
        require(w.call('setRCMTarget',w.index[w.cutter],*q) is True,'ready refused')
    w.steps(30);require(w.jaws_closed() and w.command(w.view,*work,25),'initial work pose refused')
    ready=w._tool_q(w.cutter)[0].copy();require(np.array_equal(ready,geo['ready_q']),'ready pose mismatch')
    baseline=w.fixture(geo)
    for a in (w.primary,w.assist):
        ok,why=w.grasp(a,w.grasp_points[a]);require(ok,why)
    for a in (w.primary,w.assist): require(w.retract(a,.0002),'preload refused')
    w.steps(30);port=OfflinePort(w,baseline,e);r.update(green=w.green,stage_sha256=w.controller_sha256,obstacle_positions=port.positions)
    def snap(role,recovering=False): shutter(port,folder,r,role,recovering)
    def paired():
        port.protected_ecm(work);snap('work_closed_entrance' if port.closures else 'loaded_ref')
        port.protected_ecm(u1.REVIEW);snap('review_closed' if port.closures else 'review_closed_ref');port.protected_ecm(work)
    try:
        port.guard();centres,k=port.geometry();require(k==0,'damaged loading')
        entrance=port.solve(centres[0]-.005*w.v);port.tool(entrance,True)
        port.report['entrance_q']=entrance.tolist();r['entrance_q']=entrance.tolist();paired()
        for i,target in enumerate(e['planned_prefixes']):
            centres,current=port.geometry()
            if current>=target: continue
            # Aim the physical tip just proximal to the intended row end. This is
            # a planning offset, never substituted for the actual post-bite label.
            offset=.40-e['advance_jitter_mm'][i]
            end=centres[target]-.001*offset*w.v
            advance=.003 if not port.closures else .0015 if target==8 and current==7 else .002
            start=end-advance*w.v
            approach=port.solve(start);port.tool(approach,True);q=port.solve(end)
            port.jaw(True);port.tool(q,False);snap('work_open');port.jaw(False)
            port.tool(approach,True);port.tool(entrance,True);paired()
            if port.closures==2:
                if e['relax_stages_mm']:
                    last=0.
                    for stage in e['relax_stages_mm']:
                        delta=(stage-last)*.001
                        n=cfg.pull_steps(delta,initial=(last==0.))
                        trace=dict(delta_m=delta,n=n,events=[]);r.setdefault('relax_commands',[]).append(trace)
                        start=len(w.event_log)
                        try:
                            port.pull(delta,n)
                        finally:
                            trace['events']=[dict(arm=x['arm'],step_m=x['step'],accepted=x['accepted']) for x in w.event_log[start:] if x.get('event')=='retract']
                        snap('relax_hold',True);last=stage
                    port.guard()
                if e['scenario'].startswith('occlusion_'):
                    port.occlude();snap('occlusion_closed')
                for ix,view in enumerate(e['bias_views']):
                    port.protected_ecm(view);snap('bias_closed' if ix==0 else 'bias_correction_closed')
                if e['parallax_q'] is not None:
                    port.protected_ecm(e['parallax_q']);snap('parallax_closed');port.protected_ecm(work)
        r['last_prefix_mm']=port.geometry()[1];port.tool(ready,True);w.hold()
        port.guard();r['outcome']='complete' if r['last_prefix_mm']==e['terminal_target_mm'] else 'finished_off_target'
    finally:
        r.update(closures=port.closures,guard_calls=port.guard_calls,mechanical_veto=port.report.get('mechanical_veto'))


def worker(e,port_id,protocol_pin):
    cfg.lock();k=cfg.split_ok(e['split'])
    assert port_id in cfg.PORTS and cfg.registered_pin()==protocol_pin and cfg.read(cfg.PROTO)['d2']['plan'][k][e['index']]==e
    if k!='D2_preflight':
        cfg.positive_receipt(protocol_pin)
    root=cfg.PFSTORE if k=='D2_preflight' else cfg.STORE/k;folder=root/f"ep{e['index']:05d}"
    folder.mkdir(exist_ok=False)
    task=cfg.read(cfg.ROOT/'config/task/cut_task.json');task['sheet']=u1.staging.sheet(e['guide_band_m'])
    task['perception'].update(markers=False,mode='off',exclude_tcp_marker=True,material_pattern=False)
    model=u1.CutterFK(**{k:np.array(v) if isinstance(v,list) else v for k,v in cfg.read(cfg.ROOT/u1.spec.FK)['calibration'].items()})
    start=time.perf_counter();r=dict(episode=e,protocol_sha256=protocol_pin,frames=[],port=port_id,ws_port=port_id+20,
        outcome='infrastructure_error',error=None,attempt=1,start_epoch_s=time.time());proc=client=s=w=None
    with TemporaryDirectory(prefix=f'd2v3_{port_id}_') as tmp:
        a=SimpleNamespace(host='127.0.0.1',port=port_id,timeout=120.,stage_dir=Path(tmp),scene=cfg.ROOT/u1.spec.SCENE,
                          trace=False,printed=False,model=model,scenario='nominal',occlusion_probe=None)
        with (Path(tmp)/'sim.log').open('xb') as log:
            try:
                assert not u1.port_open(port_id) and not u1.port_open(port_id+20)
                proc=subprocess.Popen([str(u1.SIM_EXE),'-h',f'-GzmqRemoteApi.rpcPort={port_id}',f'-GwsRemoteApi.port={port_id+20}'],
                    stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,COPPELIASIM_USER_SETTINGS_FOLDER_SUFFIX=f'_s2u2_v3_{port_id}'))
                r['pid']=proc.pid
                while not u1.port_open(port_id):
                    if proc.poll() is not None or time.perf_counter()-start>120: raise TimeoutError('sim startup')
                    time.sleep(.4)
                client,s=u1.connect(a);w=u1.Stage(client,s,a,task,mode='full');collect(w,e,folder,r)
            except Exception as exc:
                r['outcome']='physical_veto' if isinstance(exc,MotionVeto) else 'contamination' if isinstance(exc,Contamination) else 'infrastructure_error'
                r['error']=traceback.format_exc()
            finally:
                try:
                    if w:
                        w.hold();r['truth']=w.truth.reads_by_purpose;r['rcm']=w.call('getRCMStats')
                        with w.truth.purpose('safety_monitor'): r['tissue']=w.truth.tissue_stats()
                        r['truth_count']=sum(w.truth.reads.values());r['truth_strict']=w.truth.strict
                        if not w.truth.strict or cfg.unauthorized(r): r['outcome']='truth_isolation_error'
                    if client: u1.stop_simulation(client,s)
                except Exception:
                    r.update(outcome='infrastructure_error',cleanup_error=traceback.format_exc())
                finally:
                    try:
                        if client: client.socket.close(linger=0);client.context.term()
                    finally:
                        if proc:
                            if proc.poll() is None: proc.terminate()
                            try: proc.wait(12)
                            except subprocess.TimeoutExpired: proc.kill();proc.wait()
                            proc.stdin.close()
        if r['outcome']=='infrastructure_error': r['log_tail']=(Path(tmp)/'sim.log').read_bytes()[-3500:].decode('utf-8',errors='replace')
    r.update(wall_s=time.perf_counter()-start,end_epoch_s=time.time(),simulator_exited=proc is not None and proc.poll() is not None,
             ports_free=not u1.port_open(port_id) and not u1.port_open(port_id+20))
    dest=cfg.OUT/k/(folder.name+'.json');cfg.publish_manifest(dest,r)
    return dict(split=k,index=e['index'],outcome=r['outcome'],frames=len(r['frames']),manifest_sha256=cfg.sha(dest),
                ports_free=r['ports_free'],simulator_exited=r['simulator_exited'],wall_s=r['wall_s'])
