"""World B offline action-tape replay. No fitting or vision-to-action surface."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback
from types import SimpleNamespace

import numpy as np

import stage2_world_b_protocol_v1 as spec
import stage2_world_b_staging as staging

sys.path[:0]=[str(spec.ROOT/'scripts'/p) for p in ('task','vision','build','analysis')]
from capture_m5_v3_readonly_v4 import Acquisition, BANKS, CERT, NATIVE
from m5_v3_rigid_fk_v2 import CutterFK
from m5_v4_bend_staging import stage as original_stage
from render_twin_unprinted import make_stream_rgb_fk, render_unprinted_twin
from run_m6_hinge_dev import Port
from s2a2_outer import colour_counts
from seam_damage_v2 import DamageBaseline
from sim_world import GRASP_RADIUS_M, SimWorld, cut_perception
from simtools import connect, stop_simulation
from throughput_probe import SIM_EXE, port_open
from workspace import H, NU, NV

OBSERVER="""
function u1ReadOnly(jh)
    local q={}
    for i,h in ipairs(jh) do q[i]=sim.getJointPosition(h) end
    return {nodes=tissueNodes(),edges=tissueConstraints(),q=q,rcm=getRCMStats(),t=sim.getSimulationTime()}
end
"""
PRINTED_SHA='b0f9667f7190849ed30249ad1a52920841090d09e7d144770c8ff88c698a2609'
WORK=[3.,0.,.080]
REVIEW=[0.,4.5,.088]


def check(ok,why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tablehash(x):
    return digest(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii'))


def optics(s,h):
    return [s.getObjectSpecialProperty(h),s.getObjectInt32Param(h,s.objintparam_visibility_layer),
            s.getObjectInt32Param(h,s.shapeintparam_static),s.getObjectInt32Param(h,s.shapeintparam_respondable)]


class Stage(Acquisition):
    def _exclude_tcp_marker(self):
        s=self.sim;self.green={}
        for name in (('psm2',) if self.args.printed else ('psm2','psm1','psm3')):
            h=self.by[name+'_tool_tip_visual']
            check(s.getObjectType(h)==s.object_shape_type,'marker not a shape')
            before=optics(s,h);bit=s.objectspecialproperty_renderable
            s.setObjectInt32Param(h,s.objintparam_visibility_layer,0)
            s.setObjectSpecialProperty(h,before[0]&~bit)
            after=optics(s,h);check(after==[before[0]&~bit,0,*before[2:]],'marker non-optical drift')
            self.green[name]=dict(alias=name+'_tool_tip_visual',before=before,after=after,layer_after=after[1],render_bit=bit)
        return self.green['psm2']

    def start(self):
        s=self.sim;self.truth.strict=True
        check(self.controller_sha256==NATIVE,'unregistered stock controller')
        src=s.getStringProperty(self.ctrl,'code').replace('\r\n','\n')
        if self.args.printed:
            src=original_stage(src)+'\nlocal drawPrinted=render\n'+CERT.read_text(encoding='utf8')+BANKS.replace('not T.seamMode','T.seamMode')
            check(digest(src.encode())==PRINTED_SHA,'historical stage hash')
        else:
            src=staging.stage(src)
            check('drawTemporalMaterial' not in src and 'setCellCertificatePrint' not in src,'optical print present')
        self.controller_sha256=digest(src.encode())
        self.jnames=sorted(n for n,h in self.by.items() if n.startswith(('psm1_','psm2_','psm3_','ecm_')) and s.getObjectType(h)==s.object_joint_type)
        check(all(any(n.startswith(a+'_') for n in self.jnames) for a in ('ecm','psm1','psm2','psm3')),'missing arm joints')
        self.joints=[self.by[n] for n in self.jnames]
        if self.args.trace:
            src+='\n'+OBSERVER
        s.setStringProperty(self.ctrl,'code',src)
        check(s.getStringProperty(self.ctrl,'code').replace('\r\n','\n')==src,'controller staging readback')
        self.trace=[];self.commands=[];self.watch='initial';self.ticks=0
        SimWorld.start(self)

    def steps(self,n):
        for _ in range(n):
            self.sim.step();self.ticks+=1
            if self.args.trace:
                with self.truth.purpose('dataset_label'):
                    d=self.call('u1ReadOnly',self.joints)
                nodes=d['nodes'];edges=d['edges']
                if self.sheet_origin is None:
                    check(not nodes and not edges,'unexpected mesh before placement')
                    nodes,edges=[],[]
                else:
                    check(len(nodes)==3*NU*NV and len(edges)==3*1219,'incomplete live mesh')
                self.trace.append(dict(step=self.ticks,t=d['t'],phase=self.watch,
                    nodes_sha256=digest(np.asarray(nodes,dtype='<f8').tobytes()),
                    edges_sha256=digest(np.asarray(edges,dtype='<i8').tobytes()),
                    joints_sha256=digest(np.asarray(d['q'],dtype='<f8').tobytes()),rcm_sha256=tablehash(d['rcm'])))

    def call(self,name,*args):
        if name in ('homeRCM','setRCMTarget','tissueCreate','setToolPose','setGrip','tissueGrasp','tissueRelease','hold'):
            self.commands.append([self.ticks,name,*args])
        return super().call(name,*args)

    def fixture(self,geo):
        self.sheet_origin,self.u,self.v=[np.array(geo[k]) for k in ('sheet_origin','u','v')]
        self.grasp_points={k:np.array(v) for k,v in geo['grasp_points'].items()}
        kwargs=dict(nu=NU,nv=NV,spacing=H,pretension=self.pretension,anchor_sides=False,anchor_from_row=3,
                    grasp_radius=GRASP_RADIUS_M,seam_mode='surface',origin=self.sheet_origin.tolist(),u=self.u.tolist(),v=self.v.tolist())
        if 'guide_band_m' in self.sheet_cfg:
            kwargs['guide_band_m']=self.sheet_cfg['guide_band_m']
        self.call('tissueCreate',kwargs);self.steps(30)
        with self.truth.purpose('dataset_label'):
            self.cutline_rest_m=np.asarray(self.call('tissueTransverseRestLengths'))
            return DamageBaseline(self.call('tissueConstraints'))


class TapePort:
    guard=Port.guard
    _guard=Port._guard
    grip=Port.grip
    closed=Port.closed

    def __init__(self,w,baseline,tape):
        self.w,self.baseline=w,baseline
        self.report=dict(entrance_q=tape['entrance_q']);self.closures=0
        self.travel={a:[.0002,.0002] for a in (w.primary,w.assist)}
        self.obstacle=None;self.positions=[]

    def stationary(self):
        return self.closed() and np.allclose(self.w._tool_q(self.w.cutter)[0],self.report['entrance_q'],rtol=0,atol=1e-6)

    def pull(self,step,n):
        check(self.stationary(),'bilateral pull outside closed entrance')
        for _ in range(n):
            for a in self.travel:
                self.guard(recovering=True)
                check(self.w.retract(a,step/n),'retraction refused')
                self.travel[a][0]+=step/n;self.travel[a][1]+=abs(step/n)
        self.guard(recovering=True)

    def jaw(self,opened):
        w=self.w;self.guard()
        check(self.closed()==opened and self.closures<5,'jaw sequence')
        check(w.call('setGrip',w.index[w.cutter],.5 if opened else 0.) is True,'grip refused')
        w.steps(3 if opened else 8);self.closures+=int(not opened)
        check(self.closed()!=opened,'jaw readback');self.guard()

    def move(self,d):
        check(d['accepted'] is True,'invalid tape move')
        if d['closed']!=self.closed():
            self.jaw(not d['closed'])
        self.guard();w=self.w
        check(w.tool_command(w.cutter,d['q']) and np.allclose(w._tool_q(w.cutter)[0],d['q'],rtol=0,atol=1e-6),'tool pose readback')
        self.guard()

    def ecm(self,q):
        w=self.w
        if not np.allclose(w.target_of(w.view),q,atol=1e-6,rtol=0):
            self.guard();check(self.closed() and w.command(w.view,*q,25),'ECM refused')
            self.guard()
        check(np.allclose(w.target_of(w.view),q,atol=1e-6,rtol=0),'ECM readback')

    def occlude(self):
        w=self.w;s=w.sim;check(self.stationary(),'obstacle outside entrance')
        with w.truth.purpose('scenario_injection'):
            Y=np.asarray(s.getObjectMatrix(w.by['psm2_dvrk_yaw_frame'],-1)).reshape(3,4)
            target=Y@np.r_[cut_perception.MARKER_DISTAL_OFF,1.]
            R,t=w.camera()
        ray=target-t;self.origin=t+.035*ray/np.linalg.norm(ray);self.axis=R[:,0].copy()
        h=self.obstacle=s.createPrimitiveShape(s.primitiveshape_spheroid,[.004]*3,0)
        s.setObjectInt32Param(h,s.shapeintparam_static,1);s.setObjectInt32Param(h,s.shapeintparam_respondable,0)
        s.setObjectSpecialProperty(h,s.getObjectSpecialProperty(h)&~s.objectspecialproperty_collidable)
        check(not s.getObjectInt32Param(h,s.shapeintparam_respondable) and not s.getObjectSpecialProperty(h)&s.objectspecialproperty_collidable,'obstacle collision')
        self.offset(0)

    def offset(self,i):
        s=self.w.sim;d=.0004*(3-abs((i+3)%12-6))
        goal=self.origin+self.axis*d;s.setObjectPosition(self.obstacle,-1,goal.tolist())
        p=s.getObjectPosition(self.obstacle,-1);check(np.allclose(p,goal,rtol=0,atol=1e-7),'obstacle readback')
        self.positions.append(dict(offset_m=d,position=p))


def capture(port,folder,name,role,ecm_class,seed):
    w=port.w;s=w.sim;stamp=s.getSimulationTime();R,t=w.camera()
    q,ws=w._tool_q(w.cutter);grip=port.grip();ecm=w.target_of(w.view)
    with w.truth.purpose('dataset_label'):
        nodes=w.truth.nodes();edges=np.asarray(w.call('tissueConstraints'),dtype=np.int64).reshape(-1,3)
        mat=lambda h: np.vstack((np.asarray(s.getObjectMatrix(w.by[h],-1)).reshape(3,4),[0.,0.,0.,1.]))
        labels=dict(label_nodes=nodes,label_tissue_alive=edges,label_tcp_M=mat(w.cutter+'_tcp'),label_yaw_M=mat(w.cutter+'_dvrk_yaw_frame'),
                    label_grip=w.call('getRCMStats')[w.index[w.cutter]-1]['grip'],label_jaw_rad=w.call('getWristState',w.index[w.cutter])['jaw'],
                    label_prefix_mm=port.baseline.score(edges)['prefix_rows'])
    packet={};counts={};param=s.visionfloatparam_perspective_angle
    check(list(s.getVisionSensorRes(w.cam))==[640,480] and abs(s.getObjectFloatParam(w.cam,param)-np.deg2rad(70))<1e-6,'not native camera')
    for key,width,height in (('',640,480),('hd_',1280,960)):
        s.setIntArray2Property(w.cam,'resolution',[width,height])
        s.handleVisionSensor(w.cam)
        raw,shape=s.getVisionSensorImg(w.cam);dep,shape2=s.getVisionSensorDepth(w.cam,1)
        check(list(shape)==list(shape2)==[width,height],'sensor dimensions')
        rgb=np.frombuffer(raw,np.uint8).reshape(height,width,3)[::-1]
        depth=np.frombuffer(dep,'<f4').reshape(height,width)[::-1].copy()
        intr=np.array([width,height,width*.5/np.tan(np.deg2rad(35)),w.far])
        rgb=render_unprinted_twin(rgb,depth,intr,(nodes.reshape(-1,3)-t)@R,edges,seed)
        counts[key or 'main']=colour_counts(rgb)
        packet.update({key+'rgb':rgb,key+'depth':depth,key+'intrinsics':intr,key+'cam_R':R,key+'cam_t':t})
    s.setIntArray2Property(w.cam,'resolution',[640,480])
    check(stamp==s.getSimulationTime() and all(np.array_equal(a,b) for a,b in zip((R,t),w.camera())) and
          np.array_equal(q,w._tool_q(w.cutter)[0]) and np.array_equal(grip,port.grip()) and ecm==w.target_of(w.view),'motion during exposure')
    for a,entry in w.green.items():
        check(optics(s,w.by[entry['alias']])==entry['after'],'green marker changed')
    fk=np.eye(4);fk[:3]=w.args.model.pose(q)
    noise_seed=int(np.random.SeedSequence([seed,int(name[:3])]).generate_state(1)[0])
    prior=make_stream_rgb_fk(packet['rgb'],packet['intrinsics'],fk,ws['jaw'],noise_seed)
    row=dict(name=name+'.npz',role=role,view_class=ecm_class,closed=port.closed(),at_entrance=port.stationary(),ecm_q=ecm,
             closures=port.closures,travel_m={a:v.copy() for a,v in port.travel.items()},stamp=stamp,
             green_layers={a:d['layer_after'] for a,d in w.green.items()},palette=counts,fk_seed=noise_seed,
             prefix_mm=int(labels['label_prefix_mm']))
    if folder:
        p=folder/row['name']
        with p.open('xb') as f:
            np.savez_compressed(f,**packet,**labels,sensor_fk_tcp_M=prior['corrupted_tcp_M'],sensor_fk_jaw_rad=prior['corrupted_jaw_rad'])
        row.update(sha256=spec.sha(p),bytes=p.stat().st_size)
    return row


def episode(w,case,record,folder,seed,protocol):
    sourcecase=case if case in spec.ARCH else 'nominal';path=spec.ROOT/spec.ARCH[sourcecase];tape=spec.read(path)
    check(tape['state']=='DONE' and tape['error'] is None and tape['port_free'],'archive incomplete')
    check(len(w.markers)==(3 if w.args.printed else 0) and w.truth.strict,'wrong stage')
    w.watch='load';check(w.check_roles()[0] and w.call('homeRCM') is True,'roles/home')
    w.steps(20)
    for q in w.task['planning']['command_sequence_checked'][:2]:
        check(w.call('setRCMTarget',w.index[w.cutter],*q) is True,'ready approach')
    w.steps(30);check(w.command(w.view,*WORK,25) and w.jaws_closed(),'initial view')
    check(np.array_equal(w._tool_q(w.cutter)[0],protocol['fixture']['ready_q']),'ready mismatch')
    baseline=w.fixture(protocol['fixture'])
    for arm in (w.primary,w.assist):
        ok,why=w.grasp(arm,w.grasp_points[arm]);check(ok,why)
    for arm in (w.primary,w.assist):
        check(w.retract(arm,.0002),'preload refused')
    w.steps(30);port=TapePort(w,baseline,tape);i=0;port.guard()
    record.update(frames=[],green=w.green,joint_names=w.jnames,stage_sha256=w.controller_sha256,tape_sha256=spec.sha(path),milestones=[],
                  entrance_q=tape['entrance_q'],obstacle_positions=port.positions)
    for name,m in tape['captures'].items():
        w.watch=name;tick=m['tick']
        while i<m['moves']:
            port.move(tape['moves'][i]);i+=1
        check(port.closed()==m['closed'] and port.closures==m['closures'],'archive jaw or closure drift')
        if tick==11 and case=='relax_large':
            port.pull(-.0015,1)
        if case=='relax_large':
            for b in tape['traction']:
                if b['tick']+1==tick:
                    port.pull(b['step_m'],b['microsteps'])
        if tick==11 and case.startswith('occlusion_'):
            port.occlude()
        port.ecm(m['ecm'])
        narrow=name.endswith('review')
        if narrow:
            check(port.stationary(),'review not at closed entrance')
        if port.obstacle is not None and not narrow and case=='occlusion_moving':
            port.offset(len(port.positions)-1)
        if w.args.printed:
            check(w.call('drawTemporalMaterial') is True,'original print')
            w.sim.handleVisionSensor(w.cam)
            check(w.call('setCellCertificatePrint',False) is True,'print restore')
        else:
            role=('loaded_ref' if tick==1 else 'review_closed' if narrow else 'relax_hold' if case=='relax_large' and 11<=tick<=14 else
                  'work_open' if not port.closed() else 'work_closed_entrance' if port.stationary() else 'work_closed_approach')
            group='ecm_review' if narrow else 'ecm_work' if np.allclose(m['ecm'],WORK,rtol=0,atol=1e-6) else 'view_bias'
            row=capture(port,folder,name,role,group,seed)
            record['frames'].append(row)
        if w.args.trace:
            sc=(tape['review_sidecars'] if narrow else tape['scoring_sidecars'])[name]
            af=path.parent/sc['file'];check(spec.sha(af)==sc['sha256'],'archive sidecar drift')
            with np.load(af,allow_pickle=False) as d,w.truth.purpose('dataset_label'):
                key='edges' if narrow else 'nodes_world'
                cur=w.call('tissueConstraints') if narrow else w.truth.nodes()
                eq=np.array_equal(np.asarray(cur).reshape(-1),d[key].reshape(-1))
                record['milestones'].append(dict(name=name,field=key,archive_equal=bool(eq)))
    for d in tape['moves'][i:]:
        port.move(d)
    w.hold();port.guard()
    check(port.closures==tape['closures'] and port.closed() and np.allclose(w._tool_q(w.cutter)[0],tape['ready_q'],atol=1e-6,rtol=0),'terminal tape incomplete')
    record.update(closures=port.closures,completed=True,truth=w.truth.reads_by_purpose)


def run(case,band,printed,trace,port_id,folder=None,seed=241000):
    cfg=spec.read(spec.ROOT/'config/task/cut_task.json');cfg['sheet']=staging.sheet(band)
    cfg['perception'].update(markers=printed,mode='off',exclude_tcp_marker=True,material_pattern=False)
    model=CutterFK(**{k:np.array(v) if isinstance(v,list) else v for k,v in spec.read(spec.ROOT/spec.FK)['calibration'].items()})
    p=spec.read(spec.PROTO);start=time.perf_counter();rec=dict(case=case,guide_band_m=band,printed=printed,port=port_id,completed=False,error=None)
    proc=client=s=w=None
    check(not port_open(port_id),'port already in use')
    with TemporaryDirectory(prefix='s2u1_') as tmp:
        a=SimpleNamespace(host='127.0.0.1',port=port_id,timeout=75.,stage_dir=Path(tmp),scene=spec.ROOT/spec.SCENE,
                          trace=trace,printed=printed,model=model,scenario='nominal',occlusion_probe=None)
        with (Path(tmp)/'sim.log').open('xb') as log:
            try:
                env=dict(os.environ,COPPELIASIM_USER_SETTINGS_FOLDER_SUFFIX=f'_s2u1_{port_id}')
                proc=subprocess.Popen([str(SIM_EXE),'-h',f'-GzmqRemoteApi.rpcPort={port_id}'],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,env=env)
                rec['pid']=proc.pid
                while not port_open(port_id):
                    check(proc.poll() is None and time.perf_counter()-start<75,'dedicated startup');time.sleep(.25)
                client,s=connect(a);w=Stage(client,s,a,cfg,mode='full')
                episode(w,case,rec,folder,seed,p)
            except Exception as e:
                rec['error']=repr(e);rec['traceback']=traceback.format_exc()
            finally:
                if w:
                    rec.update(steps=w.ticks,commands=w.commands,step_trace=w.trace)
                try:
                    if client:
                        stop_simulation(client,s)
                finally:
                    if client:
                        client.socket.close(linger=0);client.context.term()
                    if proc:
                        if proc.poll() is None: proc.terminate()
                        try: proc.wait(10)
                        except subprocess.TimeoutExpired: proc.kill();proc.wait()
                        proc.stdin.close()
        rec.update(port_free=not port_open(port_id),simulator_exited=proc is not None and proc.poll() is not None,wall_s=time.perf_counter()-start)
        if rec['error']:
            rec['sim_log_tail']=(Path(tmp)/'sim.log').read_bytes()[-2000:].decode('utf8',errors='replace')
    return rec
