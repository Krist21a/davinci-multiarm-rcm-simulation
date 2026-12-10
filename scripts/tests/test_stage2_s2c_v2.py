"""Directed synthetic tests for the second-generation S2-C optical stack."""
import ast
import copy
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/vision'))
sys.path.insert(0,str(ROOT/'scripts/learn'))
sys.path.insert(0,str(ROOT/'scripts/task'))

import s2c_markerless_view_v2 as view
import s2c_online_perception_v2 as worker
import s2c_optical_fsm_v2 as fsm
import run_stage2_s2c_closed_loop_v2 as runner


def rotation_z(deg):
    a=math.radians(deg)
    return np.array([[math.cos(a),-math.sin(a),0.],[math.sin(a),math.cos(a),0.],[0.,0.,1.]])


def staging_fixture(rows=4,fallback=False,oppose=False,zero_direction=False,aligned_opening=False):
    xyz=np.full((4,4,3),np.nan)
    slope=np.array([0.,0.,.002]) if not zero_direction else np.zeros(3)
    intercept=np.array([.01,.02,.10])
    chord=np.array([0.,.010,0.])
    if aligned_opening:chord=np.array([0.,0.,.010])
    for i in range(rows):
        row=4+i;mid=intercept+slope*row
        c=chord/2
        if oppose and i==1:c=-c
        a,b=(0,3) if fallback else (1,2)
        xyz[i,a]=mid-c;xyz[i,b]=mid+c
    return xyz,intercept,slope,chord


def valid_request():
    f=1280/2/math.tan(math.radians(35))
    return dict(state='WORK',reference=False,epoch=0,tick=1,K=[1280,960,f,10.],R=np.eye(3).tolist(),t=[0.,0.,0.])


class StagingAndSchemaTests(unittest.TestCase):
    def test_staging_exact_fit_rotation_and_translation(self):
        xyz,intercept,slope,chord= staging_fixture()
        R=rotation_z(35);t=np.array([.2,-.1,.3])
        ans=worker.staging_from_xyz(xyz,R,t)
        self.assertIsNotNone(ans)
        d=slope/np.linalg.norm(slope);op=chord/np.linalg.norm(chord)
        np.testing.assert_allclose(ans['entrance'],R@(intercept-.005*d)+t,atol=1e-12)
        np.testing.assert_allclose(ans['direction'],R@d,atol=1e-12)
        np.testing.assert_allclose(ans['opening'],R@op,atol=1e-12)

    def test_staging_column_fallback_and_missing_rows(self):
        xyz,intercept,slope,chord= staging_fixture(fallback=True)
        ans=worker.staging_from_xyz(xyz,np.eye(3),np.zeros(3))
        self.assertIsNotNone(ans)
        xyz,_,_,_= staging_fixture(rows=2)
        self.assertIsNone(worker.staging_from_xyz(xyz,np.eye(3),np.zeros(3)))

    def test_staging_rejects_opposing_or_degenerate_geometry(self):
        xyz,_,_,_= staging_fixture(oppose=True)
        self.assertIsNone(worker.staging_from_xyz(xyz,np.eye(3),np.zeros(3)))
        xyz,_,_,_= staging_fixture(zero_direction=True)
        self.assertIsNone(worker.staging_from_xyz(xyz,np.eye(3),np.zeros(3)))
        xyz,_,_,_= staging_fixture(aligned_opening=True)
        self.assertIsNone(worker.staging_from_xyz(xyz,np.eye(3),np.zeros(3)))

    def test_prior_schema_is_work_only_exact_float_or_null(self):
        req=valid_request()
        self.assertTrue(worker.validate_request(req))
        self.assertTrue(worker.validate_request(dict(req,prior_mm=None)))
        self.assertTrue(worker.validate_request(dict(req,prior_mm=2.0)))
        for bad in (2,True,False,-0.1,10.6,float('nan'),'2.0'):
            self.assertFalse(worker.validate_request(dict(req,prior_mm=bad)),bad)
        hold=dict(req,state='HOLD')
        self.assertFalse(worker.validate_request(dict(hold,prior_mm=None)))
        self.assertFalse(worker.validate_request(dict(hold,prior_mm=2.0)))
        bad=dict(req,prior_mm=2.0,extra=True)
        self.assertFalse(worker.validate_request(bad))


class HoldStagingWorkerTests(unittest.TestCase):
    def make_worker(self,xyz,action='in_band'):
        w=object.__new__(worker.OpticalWorker)
        w.np=np;w.clock=lambda:0;w.refs={'WORK':None,'HOLD':[],'READ':None};w.pending=None
        w.hold_frozen=types.SimpleNamespace(native_packet=lambda rgb,z,K:('x','zc','k'))
        w.hold_infer=lambda x,k,token:('out',1.,object())
        w.reference_fn=lambda out,zc,k:(None,None,xyz)
        w.decide_fn=lambda ref,cur:dict(action=action,e_out_mm=.05,MAD_out_mm=.05,pair=[1,22],rows=[4,6,8])
        return w

    def obj(self,tick=1):
        return dict(state='HOLD',reference=True,epoch=0,tick=tick,K=valid_request()['K'],R=np.eye(3).tolist(),t=[0.,0.,0.])

    def test_first_hold_reference_returns_staging_and_commits(self):
        xyz,_,_,_= staging_fixture()
        w=self.make_worker(xyz)
        ans=worker.OpticalWorker.observe_hold(w,self.obj(),None,None,0)
        self.assertEqual(ans['action'],'in_band')
        self.assertIn('staging',ans)
        self.assertTrue(w.pending['eligible'])
        ack=w.commit(json.dumps({'commit':True,'tick':1,'state':'HOLD'}))
        self.assertEqual(ack,{'committed':True})
        self.assertEqual(len(w.refs['HOLD']),1)

    def test_invalid_or_replayed_staging_cannot_commit(self):
        w=self.make_worker(np.full((4,4,3),np.nan))
        ans=worker.OpticalWorker.observe_hold(w,self.obj(),None,None,0)
        self.assertNotIn('staging',ans)
        self.assertFalse(w.pending['eligible'])
        self.assertEqual(w.commit(json.dumps({'commit':True,'tick':1,'state':'HOLD'})),{'committed':False})
        xyz,_,_,_= staging_fixture()
        w=self.make_worker(xyz)
        worker.OpticalWorker.observe_hold(w,self.obj(),None,None,0)
        self.assertEqual(w.commit(json.dumps({'commit':True,'tick':1,'state':'HOLD'})),{'committed':True})
        replay=worker.OpticalWorker.observe_hold(w,self.obj(),None,None,0)
        self.assertEqual(replay['action'],'stale')
        self.assertIsNone(w.pending)

    def test_second_entrance_reference_is_frozen_hold_without_staging(self):
        xyz,_,_,_= staging_fixture()
        w=self.make_worker(xyz)
        worker.OpticalWorker.observe_hold(w,self.obj(),None,None,0)
        w.commit(json.dumps({'commit':True,'tick':1,'state':'HOLD'}))
        ans=worker.OpticalWorker.observe_hold(w,self.obj(2),None,None,0)
        self.assertEqual(ans['action'],'in_band')
        self.assertNotIn('staging',ans)
        self.assertTrue(w.pending['eligible'])


def scene():
    depth=np.full((200,200),.2,np.float32)
    mask=np.zeros((20,20),np.uint8)
    mask[2:6,2:18]=2
    mask[14:18,2:18]=3
    origin=np.array([50,50])
    return depth,mask,origin


class WorkPostprocessTests(unittest.TestCase):
    def make_worker(self,reference):
        w=object.__new__(worker.OpticalWorker)
        w.np=np;w.clock=lambda:0;w.pending=None
        w.refs={'WORK':None if reference else dict(tick=1,value=dict(token=object())),'HOLD':[],'READ':None}
        w.packet=lambda rgb,z,K:('x','rc','zc',np.array([100.,100.,255.5,255.5],np.float32))
        class Origin:
            def cpu(self):return self
            def tolist(self):return [208,208]
        det_out=[None,None,None,None,[Origin()]]
        w._detector_forward=lambda x,k:(det_out,1.)
        w._slit_forward_only=lambda rc,zc,k,obj,state:('x','p',2.,'token')
        w.detector=types.SimpleNamespace(size=128)
        visible=np.zeros((512,512),bool)
        detector_mod=types.SimpleNamespace(observations=lambda out:((visible,None),None,None))
        decoded=[None,None,None,None,np.array([0,0]),np.zeros((8,8),np.uint8)]
        calls=[]
        class SlitReader:
            def decode(self,p):return iter([decoded])
            def read_geometry(self,decoded,z,k,work=False,prior=None):
                calls.append(prior);return dict(chart=None,reason='synthetic',mm=None,uncut=False)
        w.optics=types.SimpleNamespace(detector_mod=detector_mod,slit_reader=SlitReader())
        w.reader=types.SimpleNamespace(estimate_roi=lambda *args,**kw:dict(accepted=False,reason='inner_timeout',tcp_m=[.1,.2,.3],roi_fallback=True))
        w.tool_result=lambda tool,R,t,K:(dict(tip=[0,0,0],jaw=[0,0,1],hinge=[1,0,0]),np.zeros((4,2)))
        w.chart_result=lambda chart,R,t:None
        return w,calls

    def test_work_prior_is_forwarded_and_pose_diagnostics_exposed(self):
        w,calls=self.make_worker(False)
        obj=dict(valid_request(),reference=False,prior_mm=3.5)
        ans=worker.OpticalWorker.observe_work(w,obj,None,None,0)
        self.assertEqual(calls,[3.5])
        self.assertEqual(ans['pose_reason'],'inner_timeout')
        self.assertFalse(ans['pose_accepted'])
        self.assertEqual(ans['pose_tcp_m'],[.1,.2,.3])
        self.assertTrue(ans['roi_fallback'])
        self.assertIn('view_reason',ans)

    def test_incomplete_work_reference_is_not_eligible(self):
        w,calls=self.make_worker(True)
        obj=dict(valid_request(),reference=True,prior_mm=None)
        ans=worker.OpticalWorker.observe_work(w,obj,None,None,0)
        self.assertIsNotNone(w.pending)
        self.assertFalse(w.pending['eligible'])
        self.assertIsNone(ans['chart'])
        self.assertIsNone(ans['view'])


class ViewExtractionTests(unittest.TestCase):
    def test_complete_component_discovered_by_small_roi(self):
        depth,mask,origin=scene()
        depth[80:85,128:161]=.05
        ans=view.extract(depth,mask,origin,None)
        self.assertIsNotNone(ans)
        self.assertEqual(len(ans['objects']),1)
        lo,hi,z=ans['objects'][0]
        self.assertEqual(lo,[128.,80.])
        self.assertEqual(hi,[160.,84.])
        self.assertAlmostEqual(z,.05)

    def test_class4_class5_and_detector_pixels_are_excluded(self):
        for cls in (4,5):
            depth,mask,origin=scene()
            mask[8:11,8:12]=cls
            depth[58:61,58:62]=.05
            ans=view.extract(depth,mask,origin,None)
            self.assertEqual(ans['objects'],[],cls)
        depth,mask,origin=scene()
        depth[80:85,128:161]=.05
        detector=(np.zeros((200,200),bool),np.array([0,0]))
        detector[0][80:85,128:161]=True
        ans=view.extract(depth,mask,origin,None,detector=detector)
        self.assertEqual(ans['objects'],[])

    def test_missing_bilateral_support_abstains(self):
        depth,mask,origin=scene();mask[:]=0
        self.assertIsNone(view.extract(depth,mask,origin,None))

    def test_truncated_edge_contour_threats_fail_closed(self):
        depth,mask,origin=scene()
        depth[80:91,0:11]=.05
        near=np.array([[20.,80.],[22.,80.],[20.,90.],[22.,90.]])
        far=np.array([[150.,150.],[152.,150.],[150.,152.],[152.,152.]])
        with self.assertRaisesRegex(ValueError,'without protected tool'):
            view.extract(depth,mask,origin,None)
        with self.assertRaisesRegex(ValueError,'threatens protected'):
            view.extract(depth,mask,origin,near)
        ans=view.extract(depth,mask,origin,far)
        self.assertEqual(ans['objects'],[])
        self.assertEqual(len(ans['truncated']),1)

    def test_threshold_uses_55_percent_bank_depth(self):
        for zvalue,count in ((.109,1),(.111,0)):
            depth,mask,origin=scene()
            depth[80:85,128:161]=zvalue
            ans=view.extract(depth,mask,origin,None)
            self.assertEqual(len(ans['objects']),count)


def rig():
    return dict(transverse_x=[1.,0.,0.],transverse_y=[0.,1.,0.],axis_home=[0.,0.,1.],rcm_world=[0.,0.,0.],
                limits=dict(yaw_deg=4.5,pitch_deg=4.5))


def optical_view():
    return dict(center=[100.,100.],bounds=[[90.,90.],[110.,110.]],bank_bounds=[[85.,85.],[115.,115.]],
                depth=.1,objects=[],shape=[200,200],tool_uv=[[96.,96.],[104.,96.],[96.,104.],[104.,104.]])


def work_result(epoch,tick,ecm):
    return dict(state='WORK',epoch=epoch,tick=tick,action='work',reason=None,wall_ms=10.,
        chart=dict(prefix_mm=0,front=[0.,0.,.1],direction=[0.,0.,-1.],opening=[0.,1.,0.],aim=[0.,0.,.09],limit=[0.,0.,.08]),
        tool=dict(tip=[0.,0.,.101],jaw=[0.,0.,-1.],hinge=[1.,0.,0.]),view=optical_view(),mm=None,uncut=True,
        ecm=list(ecm),R=np.eye(3),t=np.zeros(3),focal=100.,tag='',reference=False)


class Halt(Exception):pass


class FakeIO:
    def __init__(self,staging):
        self.calls=[];self.tick=0;self.epoch=0;self.ecm=np.asarray(fsm.WORK,dtype=float);self.staging=staging
    def sample(self,state,ref,closed,recovery,tag,prior_mm=None):
        self.calls.append(('sample',state,ref,tag,prior_mm))
        if tag=='work_entrance':raise Halt()
        self.tick+=1;epoch,tick=self.epoch,self.tick
        if state=='HOLD':
            return dict(state=state,epoch=epoch,tick=tick,action='in_band',e_out_mm=.05,MAD_out_mm=.05,wall_ms=20.,
                        staging=copy.deepcopy(self.staging),tag=tag,reference=ref)
        if state=='READ':
            return dict(state=state,epoch=epoch,tick=tick,action='UNCUT',s_hat_mm=None,interval_mm=None,tag=tag,reference=ref)
        ans=work_result(epoch,tick,self.ecm);ans.update(tag=tag,reference=ref)
        return ans
    def token(self):return self.epoch,self.tick
    def joints(self):return np.zeros(3)
    def solve(self,*args):return np.array([.2,.3,.4])
    def solve_staging(self,staging):
        self.calls.append(('solve_staging',staging,self.staging,staging is self.staging))
        return np.array([1.,2.,3.])
    def move(self,q,closed):self.calls.append(('move',tuple(q),closed));self.epoch+=1
    def camera(self,q,mode,rec):self.calls.append(('camera',tuple(np.asarray(q)),mode));self.ecm=np.asarray(q,dtype=float)
    def grip(self,q):pass
    def arm(self,i,step):return True
    def normal(self):pass
    def entrance(self,q):self.calls.append(('entrance',tuple(q)))
    def checkpoint_hook(self):pass
    def withdrawal(self,q):pass
    @property
    def blade_local(self):return ()
    @property
    def rig(self):return rig()
    def event(self,*args,**kw):pass


class FsmPhaseTests(unittest.TestCase):
    def test_no_ready_work_staging_phase_canonical_hold_and_work_cam_update(self):
        staging=dict(entrance=[0.,0.,.09],direction=[0.,0.,1.],opening=[0.,1.,0.])
        io=FakeIO(staging)
        offsets=np.zeros((4,2))
        steps=[(dict(mode='tracking',desired=[1.,0.],delta_deg=[.1,0.],clearance_px=None),offsets),(None,offsets)]
        def fake_steer(*args):
            return steps.pop(0)
        with patch.object(fsm,'steer',fake_steer),self.assertRaises(Halt):
            fsm.main(io)
        samples=[x for x in io.calls if x[0]=='sample']
        first_move=next(i for i,x in enumerate(io.calls) if x[0]=='move')
        self.assertFalse(any(x[0]=='sample' and x[1]=='WORK' for x in io.calls[:first_move]))
        self.assertEqual(samples[0][1:],('HOLD',True,'loaded_ready',None))
        names=[x[3] for x in samples]
        self.assertLess(names.index('loaded_entrance'),names.index('entrance_work_ref'))
        self.assertIn('view_recheck',names)
        solve=[x for x in io.calls if x[0]=='solve_staging'][0]
        self.assertEqual(solve[1],staging)
        self.assertFalse(solve[3])
        cams=[x for x in io.calls if x[0]=='camera']
        self.assertIn((fsm.WORK,'scheduled_hold'),[(x[1],x[2]) for x in cams])
        self.assertIn('feedback',[x[2] for x in cams])
        scheduled=[x for x in cams if x[2]=='scheduled_work']
        self.assertTrue(scheduled)
        self.assertAlmostEqual(scheduled[-1][1][0],fsm.WORK[0]+.1)

    def test_direct_length_boundary_and_contradiction_before_feedback(self):
        row=work_result(0,1,fsm.WORK)
        for mm in (-.8,.8,None):
            row['mm']=mm;fsm.consistent(row,0.)
        row['mm']=.8000001
        with self.assertRaisesRegex(fsm.Stop,'direct length conflict'):
            fsm.consistent(row,0.)
        row['mm']=float('nan')
        with self.assertRaisesRegex(fsm.Stop,'direct length conflict'):
            fsm.consistent(row,0.)

        staging=dict(entrance=[0.,0.,.09],direction=[0.,0.,1.],opening=[0.,1.,0.])
        class ContradictIO(FakeIO):
            def sample(self,state,ref,closed,recovery,tag,prior_mm=None):
                if tag!='work_entrance':return super().sample(state,ref,closed,recovery,tag,prior_mm=prior_mm)
                self.calls.append(('sample',state,ref,tag,prior_mm));self.tick+=1
                ans=work_result(self.epoch,self.tick,self.ecm);ans.update(tag=tag,reference=ref,mm=.9,uncut=False)
                return ans
        io=ContradictIO(staging);offsets=np.zeros((4,2))
        def fake_steer(*args):
            if any(x[0]=='sample' and x[3]=='work_entrance' for x in io.calls):raise AssertionError('entered feedback before consistency')
            return None,offsets
        with patch.object(fsm,'steer',fake_steer),self.assertRaisesRegex(fsm.Stop,'direct length conflict'):
            fsm.main(io)
        self.assertFalse(any(x[0]=='camera' and x[2]=='feedback' for x in io.calls))


def make_pipe(staging,work_mm=None,work_uncut=True,read_action='UNCUT',read_s_hat=None):
    class Pipe:
        def __init__(self):
            self.image=np.zeros((960,1280,3),np.uint8);self.depth=np.zeros((960,1280),np.float32);self.requests=[]
        def request(self,d):
            self.requests.append(dict(d))
            if 'commit' in d:return {'committed':bool(d['commit'])}
            base=dict(state=d['state'],epoch=d['epoch'],tick=d['tick'],wall_ms=5.,cuda_ms=1.)
            if d['state']=='HOLD':
                return dict(base,action='in_band',raw_action='in_band',e_out_mm=.05,MAD_out_mm=.05,pair=[1,22],rows=[4,6,8],staging=copy.deepcopy(staging))
            if d['state']=='READ':
                return dict(base,action=read_action,raw_action=read_action,s_hat_mm=read_s_hat,interval_mm=None,u_mm=None)
            chart=dict(prefix_mm=0,front=[0.,0.,.1],direction=[0.,0.,-1.],opening=[0.,1.,0.],aim=[0.,0.,.09],limit=[0.,0.,.08])
            tool=dict(tip=[0.,0.,.101],jaw=[0.,0.,-1.],hinge=[1.,0.,0.])
            return dict(base,action='work',raw_action='work',chart=chart,tool=tool,view=optical_view(),mm=work_mm,uncut=work_uncut)
    return Pipe()


class FakePort:
    def __init__(self):
        self.closures=0;self.obstacle=None;self.is_closed=True;self.report={};self.positions=[]
    def closed(self):return self.is_closed
    def stationary(self):return True
    def guard(self,**kw):pass
    def jaw(self,opened):self.is_closed=not opened;self.closures+=int(not opened)
    def offset(self,n):pass


def make_station(staging,camera_target=None,work_mm=None,work_uncut=True,read_action='UNCUT',read_s_hat=None):
    ready=np.zeros(7);r=dict(events=[],frames=[])
    w=types.SimpleNamespace(ticks=1,cutter='psm2',view='ecm',view_target=np.asarray(fsm.WORK if camera_target is None else camera_target,dtype=float))
    w.target_of=lambda view:w.view_target.copy()
    w.camera=lambda:(np.eye(3),np.zeros(3))
    w._tool_q=lambda cutter:(ready.copy(),None)
    w._tool_limits=lambda cutter,ws:[]
    w.args=types.SimpleNamespace(model=types.SimpleNamespace(pose=np.eye(4)))
    w.steps=lambda n:setattr(w,'ticks',w.ticks+n)
    p=FakePort();pipe=make_pipe(staging,work_mm=work_mm,work_uncut=work_uncut,read_action=read_action,read_s_hat=read_s_hat)
    st=runner.Station(w,p,dict(scenario='nominal'),r,pipe,ready)
    return st,w,p,pipe


def fake_raw(w,e,seq):
    f=1280/2/math.tan(math.radians(35));K=[1280.,960.,f,5.]
    rgb=np.zeros((960,1280,3),np.uint8);z=np.zeros((960,1280),np.float32)
    meta=dict(K=K,R=np.eye(3).tolist(),t=[0.,0.,0.],ecm=list(fsm.WORK),rgbd_seed=0)
    now=runner.time.perf_counter_ns()
    return (rgb,z),meta,{},z.copy(),now,now


def bound_review_station(read_action='BELOW_CERT',read_s_hat=2.5,work_mm=2.5):
    staging=dict(entrance=[0.,0.,.09],direction=[0.,0.,1.],opening=[0.,1.,0.])
    st,w,p,pipe=make_station(staging,work_mm=work_mm,work_uncut=False,read_action=read_action,read_s_hat=read_s_hat)
    p.closures=1;st.entrance_set=True;p.report['entrance_q']=np.zeros(7).tolist()
    with patch.object(runner,'raw',fake_raw):
        work=st.capture('WORK',False,True,False,'closed_secondary')
    row=dict(state='READ',epoch=st.epoch,tick=w.ticks,action=read_action,s_hat_mm=read_s_hat,closed=True,
        wall_ms=5.,observer_wall_ms=5.)
    st.last=row
    return st,w,p,pipe,work,row


class StationPriorAndStagingTests(unittest.TestCase):
    def test_canonical_hold_reference_and_exact_staging_binding(self):
        staging=dict(entrance=[0.,0.,.09],direction=[0.,0.,1.],opening=[0.,1.,0.])
        st,w,p,pipe=make_station(staging,camera_target=[0.,0.,0.])
        with patch.object(runner,'raw',fake_raw),self.assertRaises(runner.drv.MotionVeto):
            st.capture('HOLD',True,True,False,'loaded_ready')
        self.assertEqual(pipe.requests,[])
        w.view_target=np.asarray(fsm.WORK)
        with patch.object(runner,'raw',fake_raw):
            row=st.capture('HOLD',True,True,False,'loaded_ready')
        with self.assertRaises(runner.drv.MotionVeto):
            st.capture('WORK',True,True,False,'ready_work_ref')
        self.assertEqual(len(pipe.requests),2)
        self.assertEqual(row['tag'],'loaded_ready')
        self.assertEqual(st.accepted_staging,staging)
        self.assertIsNot(st.accepted_staging,row['staging'])
        q=np.linspace(.1,.7,7)
        with patch.object(runner.drv.ik,'solve',return_value=dict(converged=True,q=q)):
            got=st.solve_staging(row['staging'])
        np.testing.assert_array_equal(got,q)
        bad=copy.deepcopy(staging);bad['entrance'][0]=1.
        with patch.object(runner.drv.ik,'solve',return_value=dict(converged=True,q=q)),self.assertRaises(runner.drv.MotionVeto):
            st.solve_staging(bad)
        st.entrance_set=True
        with patch.object(runner.drv.ik,'solve',return_value=dict(converged=True,q=q)),self.assertRaises(runner.drv.MotionVeto):
            st.solve_staging(copy.deepcopy(staging))
        st.entrance_set=False
        for field,value in (('e_out_mm',.121),('MAD_out_mm',.151)):
            st.last=dict(row,**{field:value})
            with patch.object(runner.drv.ik,'solve',return_value=dict(converged=True,q=q)),self.assertRaises(runner.drv.MotionVeto):
                st.solve_staging(copy.deepcopy(staging))
        st.last=dict(row,state='WORK')
        with self.assertRaises(runner.drv.MotionVeto):
            st.solve_staging(copy.deepcopy(staging))

    def test_review_prior_binding_open_only_invalidation_and_closure_clear(self):
        st,w,p,pipe,work,row=bound_review_station()
        st.event('review',tick=row['tick'],status='BELOW_CERT',primary_mm=2.5,work_mm=2.5,conflict=False,interval_mm=None)
        self.assertEqual(st.review_prior,2.5)
        self.assertEqual(st.review_prior_cut,1)
        self.assertEqual(st.events[-1]['bound_work_tag'],'closed_secondary')
        p.is_closed=False
        with patch.object(runner,'raw',fake_raw):
            st.capture('WORK',False,False,False,'open_closure_gate',prior_mm=2.5)
        self.assertEqual(pipe.requests[-1]['prior_mm'],2.5)
        st.last=dict(state='WORK',epoch=st.epoch,tick=w.ticks,action='work',tool={},chart={})
        st.grip(False)
        self.assertIsNone(st.review_prior)
        self.assertIsNone(st.review_prior_cut)
        self.assertIsNone(st.review_work)

    def test_review_rejects_spoofed_primary_secondary_tick_and_status(self):
        for field,value in (('primary_mm',2.4),('work_mm',2.4),('status','TARGET_CERT'),('tick',2)):
            st,w,p,pipe,work,row=bound_review_station()
            event=dict(tick=row['tick'],status='BELOW_CERT',primary_mm=2.5,work_mm=2.5,conflict=False,interval_mm=None)
            event[field]=value
            with self.assertRaises(runner.drv.MotionVeto):
                st.event('review',**event)
            self.assertIsNone(st.review_prior)

    def test_unknown_or_conflicted_review_never_arms_prior(self):
        st,w,p,pipe,work,row=bound_review_station(read_action='UNKNOWN',read_s_hat=3.1)
        st.event('review',tick=row['tick'],status='UNKNOWN',primary_mm=3.1,work_mm=2.5,conflict=False,interval_mm=None)
        self.assertIsNone(st.review_prior)
        with self.assertRaises(runner.drv.MotionVeto):
            st.event('review',tick=row['tick'],status='BELOW_CERT',primary_mm=3.1,work_mm=2.5,conflict=False,interval_mm=None)
        self.assertIsNone(st.review_prior)
        st,w,p,pipe,work,row=bound_review_station(read_action='BELOW_CERT',read_s_hat=3.4)
        st.event('review',tick=row['tick'],status='UNKNOWN',primary_mm=3.4,work_mm=2.5,conflict=True,interval_mm=None)
        self.assertIsNone(st.review_prior)
        with self.assertRaises(runner.drv.MotionVeto):
            st.event('review',tick=row['tick'],status='BELOW_CERT',primary_mm=3.4,work_mm=2.5,conflict=False,interval_mm=None)

    def test_prior_type_open_only_and_cut_count_invalidation(self):
        staging=dict(entrance=[0.,0.,.09],direction=[0.,0.,1.],opening=[0.,1.,0.])
        st2,w2,p2,pipe2=make_station(staging)
        p2.closures=1;p2.is_closed=False;st2.entrance_set=True;st2.review_prior=2.5;st2.review_prior_cut=1
        for bad in (2,True,2.4):
            with patch.object(runner,'raw',fake_raw),self.assertRaises(runner.drv.MotionVeto):
                st2.capture('WORK',False,False,False,'open_closure_gate',prior_mm=bad)
        p2.is_closed=True
        with patch.object(runner,'raw',fake_raw),self.assertRaises(runner.drv.MotionVeto):
            st2.capture('WORK',False,True,False,'work_entrance',prior_mm=2.5)
        st2.review_prior_cut=0
        p2.is_closed=False
        with patch.object(runner,'raw',fake_raw),self.assertRaises(runner.drv.MotionVeto):
            st2.capture('WORK',False,False,False,'open_closure_gate',prior_mm=2.5)


class BoundaryAndSourceTests(unittest.TestCase):
    def registration_fixture(self,root):
        out=root/'out';store=root/'store';out.mkdir();store.mkdir()
        def fake_sha(path):return 'sha:'+Path(path).name
        sources={runner.c.key(p):fake_sha(p) for p in runner.c.SOURCES}
        binding=dict(protocol=fake_sha(runner.c.PROTO),deployment=fake_sha(runner.c.DEPLOY),sources=sources)
        (out/'live_started.json').write_text(json.dumps(binding),encoding='ascii')
        return out,store,binding,fake_sha

    def test_episode_accepts_only_exact_registered_binding(self):
        job=copy.deepcopy(runner.c.matrix()[0])
        class ExplodingPipe:
            def __init__(self,*args):raise RuntimeError('stop before worker')
        with TemporaryDirectory() as td:
            out,store,binding,fake_sha=self.registration_fixture(Path(td))
            with patch.object(runner.c,'require_live',lambda:{'receipt':'test'}),patch.object(runner.c,'OUT',out),patch.object(runner.c,'STORE',store),patch.object(runner.c,'sha',fake_sha),patch.object(runner.c,'matrix',lambda:[job]),patch.object(runner,'Pipe',ExplodingPipe):
                result=runner.episode(job,copy.deepcopy(binding))
            self.assertEqual(result['outcome'],'infrastructure_error')
            self.assertIn('stop before worker',result['error'])
            self.assertTrue((store/job['id']).is_dir())

    def test_episode_rejects_unregistered_job_or_binding_before_output(self):
        job=copy.deepcopy(runner.c.matrix()[0])
        with TemporaryDirectory() as td:
            out,store,binding,fake_sha=self.registration_fixture(Path(td))
            with patch.object(runner.c,'require_live',lambda:{'receipt':'test'}),patch.object(runner.c,'OUT',out),patch.object(runner.c,'STORE',store),patch.object(runner.c,'sha',fake_sha),patch.object(runner.c,'matrix',lambda:[job]):
                altered=copy.deepcopy(binding);altered['sources']=dict(altered['sources']);altered['sources']['scripts/task/run_stage2_s2c_closed_loop_v2.py']='forged'
                with self.assertRaisesRegex(runner.drv.MotionVeto,'unregistered'):
                    runner.episode(job,altered)
                foreign=copy.deepcopy(job);foreign['id']='foreign_job'
                with self.assertRaisesRegex(runner.drv.MotionVeto,'unregistered'):
                    runner.episode(foreign,binding)
            self.assertFalse((store/job['id']).exists())
            self.assertFalse((store/'foreign_job').exists())

    def test_episode_calls_live_gate_before_any_output_or_process(self):
        with patch.object(runner.c,'require_live',side_effect=PermissionError('hard denied')) as gate:
            with self.assertRaises(PermissionError):
                runner.episode(dict(id='forbidden'),{})
        gate.assert_called_once_with()

    def test_h1_h2_offline_boundary_denials(self):
        import s2c_protocol_v2 as protocol
        boundary=protocol.Boundary('offline')
        for name in ('H1_holdout','H2_confirm'):
            path=str(Path('F:/davinci_m5_learn')/name/'episode.npz')
            with self.assertRaises(PermissionError):
                boundary('open',(path,'rb',os.O_RDONLY))
            with self.assertRaises(PermissionError):
                boundary('os.listdir',(str(Path('F:/davinci_m5_learn')/name),))

    def test_runner_uses_protocol_v2_exported_stage_pin(self):
        text=(ROOT/'scripts/task/run_stage2_s2c_closed_loop_v2.py').read_text(encoding='ascii')
        self.assertIn('w.controller_sha256==c.v1.STAGE',text)
        self.assertNotIn('w.controller_sha256==c.STAGE',text)

    def test_new_worker_view_fsm_sources_have_no_truth_scoring_or_simulator_imports(self):
        denied=('sim_world','truth','scor','dataset','eval_stage2','markerless_stage1_supervision')
        for path in (ROOT/'scripts/learn/s2c_online_perception_v2.py',ROOT/'scripts/vision/s2c_markerless_view_v2.py',ROOT/'scripts/task/s2c_optical_fsm_v2.py'):
            tree=ast.parse(path.read_text(encoding='ascii'))
            names=[]
            for n in ast.walk(tree):
                if isinstance(n,ast.Import):names += [a.name for a in n.names]
                elif isinstance(n,ast.ImportFrom) and n.module:names.append(n.module)
            self.assertFalse(any(any(d in name for d in denied) for name in names),(path,names))


if '.venv-learn' in Path(sys.executable).parts:
    class LearningFastReaderTests(unittest.TestCase):
        def test_pad_domains_kwdefaults_rgbd_accept_refusal_and_warm_binding(self):
            import subprocess
            script=r'''
import json,math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()/'scripts/learn'))
import s2c_online_perception_v2 as v2
w=v2.OpticalWorker()
dep=w.deployment;optics=w.optics
import s2c_fast_pose_reader_v2 as fv2
fast=optics.fast
assert fv2.roi_window((208,208),128,512)==(144,144,400,400)
assert fv2.roi_window((208,208),128,384)==(192,192,352,352)
assert fv2.Reader.estimate_roi.__kwdefaults__=={'rgbd':None,'prior':None,'sigma':None}
assert fv2.Reader.estimate_roi.__globals__['roi_window'] is fv2.roi_window
reader=fv2.Reader(dep['cad'],dep['features'],512)
f=640/math.tan(math.radians(35));k=np.array([f,f,255.5,255.5],np.float32);intr=np.array([1280.,960.,f,5.])
A=np.eye(3);jaw=.4;b=np.array([0.,-.0065,.1])
local=fast.articulated(reader.points,reader.sides,dep['cad']['hinge_Y'],jaw);xyz=local@A.T+b
uv=fast.project(xyz,k);rz=reader.mesh.render(A,b,jaw,k)
visible=amodal=np.isfinite(rz);mask=np.stack((visible,amodal));seen=(np.isfinite(uv).all(1)&(uv>=0).all(1)&(uv<512).all(1));obs=(mask,uv,seen)
rgb=np.zeros((960,1280,3),np.uint8);depth=np.full((960,1280),.2,np.float32)
zcrop=depth[224:736,384:896].copy();zcrop[visible]=rz[visible].astype(np.float32);depth[224:736,384:896]=zcrop
accepted=reader.estimate_roi(obs,k,5.,(208,208),128,rgbd=(rgb,depth,intr))
blank=np.full((960,1280),.2,np.float32)
refusal=reader.estimate_roi(obs,k,5.,(208,208),128,rgbd=(rgb,blank,intr))
roi=fv2.roi_window((208,208),128,512);rzroi=fv2.render_roi(reader.mesh,A,b,jaw,k,roi,512)
warm=dict(reader_type=type(w.reader).__name__,kernel=fast.kernel is optics.raster.kernel,refs=(w.refs['WORK'] is None and not w.refs['HOLD'] and w.refs['READ'] is None),pending=w.pending is None)
w.close()
summary=dict(accepted=accepted['accepted'],accepted_reason=accepted['reason'],accepted_fallback=accepted['roi_fallback'],
    refusal=refusal['accepted'],refusal_reason=refusal['reason'],raster_count=int(np.isfinite(rzroi).sum()),warm=warm)
print(json.dumps(summary,sort_keys=True))
assert accepted['accepted'] and accepted['reason']=='ok' and not accepted['roi_fallback']
assert not refusal['accepted'] and refusal['reason']=='silhouette_iou'
assert summary['raster_count']>1000 and warm['kernel'] and warm['refs'] and warm['pending'] and warm['reader_type']=='Reader'
'''
            run=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,text=True,capture_output=True,timeout=240)
            self.assertEqual(run.returncode,0,run.stderr+run.stdout)
            self.assertEqual(run.stderr,'')
            summary=json.loads(run.stdout.strip().splitlines()[-1])
            self.assertTrue(summary['accepted'])
            self.assertFalse(summary['refusal'])
            self.assertEqual(summary['refusal_reason'],'silhouette_iou')
            self.assertGreater(summary['raster_count'],1000)
            self.assertEqual(summary['warm']['reader_type'],'Reader')
            self.assertTrue(summary['warm']['kernel'])


if __name__=='__main__':
    unittest.main()
