import copy
import inspect
import io as text_io
from multiprocessing import shared_memory
from unittest import mock
import math
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
for part in ('scripts/learn','scripts/task','scripts/vision'):
    sys.path.insert(0,str(ROOT/part))

import run_stage2_s2c_closed_loop_v3_6 as runner
import s2c_online_perception_v2 as worker_v2
import s2c_online_perception_v3_6 as worker
import s2c_optical_fsm_v3_6 as fsm


def unit(x):
    return np.asarray(x,dtype=float)/np.linalg.norm(x)


def staging_fixture(noise=False):
    rng=np.random.default_rng(4)
    op=unit(np.array([1.,.03,.02]))
    step=np.array([.018,.001,.00035])
    step=step-op*(op@step)+np.array([0.,.0002,0.])
    row0=np.array([-.01,.006,.11])
    xyz=np.zeros((4,4,3))
    for r in range(4):
        centre=row0+(4+r)*step
        for col in range(4):
            xyz[r,col]=centre+(col-1.5)*.0022*op
    if noise:
        xyz[3,3]+=np.array([.00015,-.0001,.00005])
    R=Rotation.from_rotvec([.11,-.07,.05]).as_matrix()
    t=np.array([.2,-.1,.3])
    return xyz,R,t,row0,step,op


class StagingGeometryTests(unittest.TestCase):
    def test_robust_widest_chord_median_geometry_and_world_lists(self):
        xyz,R,t,row0,step,op=staging_fixture()
        got=worker.staging_from_xyz(xyz,R,t)
        self.assertIsInstance(got,dict)
        self.assertEqual(set(got),{'row0','entrance','direction','opening'})
        for key in got:
            self.assertIsInstance(got[key],list)
            self.assertEqual(len(got[key]),3)
            self.assertTrue(np.isfinite(got[key]).all())
        expected_row0=R@row0+t
        np.testing.assert_allclose(got['row0'],expected_row0,atol=2e-8)
        d=np.asarray(got['direction']);opening=np.asarray(got['opening'])
        self.assertAlmostEqual(np.linalg.norm(d),1.,places=10)
        self.assertAlmostEqual(np.linalg.norm(opening),1.,places=10)
        self.assertAlmostEqual(float(d@opening),0.,places=10)
        np.testing.assert_allclose(got['entrance'],np.asarray(got['row0'])-.005*d,atol=1e-10,rtol=0)
        noisy=worker.staging_from_xyz(staging_fixture(noise=True)[0],R,t)
        self.assertIsNotNone(noisy)
        np.testing.assert_allclose(noisy['row0'],expected_row0,atol=2e-4)
        self.assertGreater(float(np.asarray(noisy['opening'])@(R@op)),.999)

    def test_malformed_insufficient_nonfinite_nonrotation_and_inconsistent_invalids(self):
        xyz,R,t,row0,step,op=staging_fixture()
        self.assertIsNone(worker.staging_from_xyz(xyz[:3],R,t))
        bad=xyz.copy();bad[0,0,0]=np.nan
        self.assertIsNotNone(worker.staging_from_xyz(bad,R,t))
        bad=xyz.copy();bad[:,:,2]=0
        self.assertIsNone(worker.staging_from_xyz(bad,R,t))
        self.assertIsNone(worker.staging_from_xyz(xyz,np.ones((3,3)),t))
        self.assertIsNone(worker.staging_from_xyz(xyz,R,np.array([0.,0.,np.nan])))
        insufficient=xyz.copy();insufficient[2]=np.nan;insufficient[3]=np.nan
        self.assertIsNone(worker.staging_from_xyz(insufficient,R,t))
        no_bilateral=xyz.copy();no_bilateral[:,1]=np.nan;no_bilateral[:,3]=np.nan
        self.assertIsNone(worker.staging_from_xyz(no_bilateral,R,t))
        degenerate=xyz.copy();degenerate[0,3]=degenerate[0,0];degenerate[0,2]=degenerate[0,0];degenerate[0,1]=degenerate[0,0]
        degenerate[1]=np.nan;degenerate[2]=np.nan
        self.assertIsNone(worker.staging_from_xyz(degenerate,R,t))

    def test_observe_hold_is_cloned_with_v35_staging_and_no_protocol_import(self):
        method=worker.OpticalWorker.observe_hold
        self.assertIsNot(method,worker_v2.OpticalWorker.observe_hold)
        self.assertIs(method.__globals__['staging_from_xyz'],worker.staging_from_xyz)
        self.assertIsNot(method.__globals__['staging_from_xyz'],worker_v2.staging_from_xyz)
        self.assertTrue(issubclass(worker.OpticalWorker,worker_v2.OpticalWorker))
        source=(ROOT/'scripts/learn/s2c_online_perception_v3_6.py').read_text(encoding='ascii')
        self.assertNotIn('s2c_protocol_v3_6',source)
        self.assertIn('serve(worker,argv[1])',source)


class InplaneSolveTests(unittest.TestCase):
    def setUp(self):
        self.q=np.array([0.,0.,.08,0.,0.,0.])
        self.limits=(np.array([-4.5,-4.5,0.,-4.5,-4.5,-4.5]),np.array([4.5,4.5,.2,4.5,4.5,4.5]))
        self.xyz=np.array([.1,.2,.3])
        self.d=unit(np.array([0.,0.,1.]))
        self.op=unit(np.array([1.,0.,0.]))
        self.original=runner.drv.ik.solve

    def tearDown(self):
        runner.drv.ik.solve=self.original

    def install(self,fn):
        calls=[]
        def solve(fk,q,limits,target,axis,op,axis_col,yaw_col):
            calls.append((fk,q.copy(),copy.deepcopy(limits),target.copy(),axis.copy(),op.copy(),axis_col,yaw_col))
            return fn(target,axis,op)
        runner.drv.ik.solve=solve
        return calls

    def test_exact_solver_targets_angle_order_and_first_preferred_reserve(self):
        def fn(target,axis,op):
            ncalls=len(self.calls)-1
            if ncalls==0:
                return dict(converged=False,q=self.q)
            return dict(converged=True,q=np.array([2.6,0.,.08,0.,0.,0.]))
        self.calls=self.install(fn)
        got=runner.solve_inplane(lambda q:np.eye(3),self.q,self.limits,self.xyz,self.d,self.op,staging=True)
        self.assertEqual(got['elevation_deg'],.5)
        self.assertAlmostEqual(got['reserve_deg'],1.9)
        self.assertEqual(len(self.calls),2)
        for call in self.calls:
            self.assertEqual(call[6:],(2,0))
            np.testing.assert_array_equal(call[1],self.q)
            np.testing.assert_allclose(call[4]@call[5],0.,atol=1e-12)
        first_axis=self.d.copy()
        np.testing.assert_allclose(self.calls[0][3],self.xyz-.005*first_axis,atol=1e-12)
        alpha=math.radians(.5);plane_n=unit(np.cross(self.op,self.d));second_axis=self.d*math.cos(alpha)+plane_n*math.sin(alpha)
        np.testing.assert_allclose(self.calls[1][4],second_axis,atol=1e-12)
        np.testing.assert_allclose(self.calls[1][3],self.xyz-.005*second_axis,atol=1e-12)

    def test_fallback_best_reserve_deterministic_tie_and_nonstaging_target(self):
        def fn(target,axis,op):
            plane_n=unit(np.cross(self.op,self.d))
            alpha=round(math.degrees(math.atan2(float(axis@plane_n),float(axis@self.d))),8)
            if alpha==0.:
                return dict(converged=False,q=self.q)
            return dict(converged=True,q=np.array([2.9,0.,.08,0.,0.,0.]))
        calls=self.install(fn)
        got=runner.solve_inplane(lambda q:np.eye(3),self.q,self.limits,self.xyz,self.d,self.op,staging=False)
        self.assertEqual(got['elevation_deg'],.5)
        self.assertAlmostEqual(got['reserve_deg'],1.6)
        np.testing.assert_allclose(calls[1][3],self.xyz,atol=0.,rtol=0)
        self.assertTrue(all(np.array_equal(call[3],self.xyz) for call in calls))

    def test_hard_limits_invalid_vectors_and_exhaustion_raise_stop(self):
        runner.drv.ik.solve=lambda *args,**kwargs:dict(converged=True,q=np.array([9.,0.,.08,0.,0.,0.]))
        with self.assertRaises(runner.Stop):
            runner.solve_inplane(lambda q:np.eye(3),self.q,self.limits,self.xyz,self.d,self.op)
        with self.assertRaises(runner.Stop):
            runner.solve_inplane(lambda q:np.eye(3),self.q,self.limits,self.xyz,self.d,self.d)
        with self.assertRaises(runner.Stop):
            runner.solve_inplane(lambda q:np.eye(3),self.q,self.limits,self.xyz,self.d*2,self.op)
        with self.assertRaises(runner.Stop):
            runner.solve_inplane(np.array([np.nan]),self.q,self.limits,self.xyz,self.d,self.op)
        with self.assertRaises(runner.Stop):
            runner.solve_inplane(lambda q:np.eye(3),self.q[:5],tuple(a[:5] for a in self.limits),self.xyz,self.d,self.op)
        runner.drv.ik.solve=lambda *args,**kwargs:dict(converged=False,q=self.q)
        with self.assertRaises(runner.Stop):
            runner.solve_inplane(lambda q:np.eye(3),self.q,self.limits,self.xyz,self.d,self.op)
        def broken(*args,**kwargs):
            raise RuntimeError('solver infrastructure defect')
        runner.drv.ik.solve=broken
        with self.assertRaises(RuntimeError):
            runner.solve_inplane(lambda q:np.eye(3),self.q,self.limits,self.xyz,self.d,self.op)


class FsmSourceAndStagingTests(unittest.TestCase):
    def valid(self):
        d=unit(np.array([0.,0.,1.]));op=unit(np.array([1.,0.,0.]));row0=np.array([.1,.2,.3])
        return dict(row0=row0.copy(),entrance=row0-.005*d,direction=d,opening=op)

    def test_valid_staging_exact_four_keys_and_exact_row0_relation(self):
        got=fsm.valid_staging(self.valid())
        self.assertEqual(set(got),{'row0','entrance','direction','opening'})
        np.testing.assert_allclose(got['entrance'],got['row0']-.005*got['direction'],atol=1e-8,rtol=0)
        bad=self.valid();bad.pop('row0')
        with self.assertRaises(fsm.Stop):fsm.valid_staging(bad)
        bad=self.valid();bad['entrance']=bad['entrance']+1e-7
        with self.assertRaises(fsm.Stop):fsm.valid_staging(bad)
        bad=self.valid();bad['extra']=[0.,0.,0.]
        with self.assertRaises(fsm.Stop):fsm.valid_staging(bad)

    def test_alignment_prior_and_advance_source_gates(self):
        source=(ROOT/'scripts/task/s2c_optical_fsm_v3_6.py').read_text(encoding='ascii')
        self.assertIn("tag='closed_alignment',prior_mm=float(review_mm)",source)
        self.assertIn("tag='open_closure_gate',prior_mm=float(review_mm)",source)
        self.assertIn('float((aim-tip)@d),room-.00015)',source)
        self.assertIn('q=io.solve(tip+amount*d,jaw,hinge)',source)
        self.assertIn('abs(jaw@op)<=math.sin(math.radians(5))',source)
        self.assertIn('jaw@d>=math.cos(math.radians(15))',source)
        self.assertIn('np.linalg.norm(np.cross(diff,d))<=.00028',source)
        self.assertIn('np.linalg.norm(np.cross(front-tip,d))<=.0015',source)
        self.assertNotIn('/(jaw@d)',source)


class FakePort:
    def __init__(self,q,closed=True):
        self.is_closed=closed;self.closures=0;self.report={'entrance_q':np.asarray(q).tolist()}
        self.obstacle=None;self.still=True
    def closed(self):return self.is_closed
    def grip(self):return np.zeros(2)
    def stationary(self):return self.still
    def guard(self,recovering=False):pass
    def offset(self,n):pass


class FakeWorld:
    def __init__(self,q):
        self.q=np.asarray(q,dtype=float).copy();self.ticks=20;self.view='view';self.cutter='psm2';self.primary='psm1';self.assist='psm3'
        self.R=np.eye(3);self.t=np.array([.01,.02,.03]);self.support_q={'psm1':self.q.copy(),'psm3':self.q.copy()};self.step_hook=None
    def camera(self):return self.R.copy(),self.t.copy()
    def target_of(self,view):return np.asarray(runner.REVIEW if self.mode=='READ' else runner.WORK,dtype=float)
    def _tool_q(self,cutter):return (self.q if cutter==self.cutter else self.support_q[cutter]).copy(),{'jaw':0.}
    def steps(self,n):
        self.ticks+=n
        if self.step_hook is not None:self.step_hook()


class FakePipe:
    def __init__(self,script):
        self.script=list(script);self.requests=[];self.commits=[];self.wake_reply={'awake':True}
        self.image=np.zeros((960,1280,3),dtype=np.uint8);self.depth=np.zeros((960,1280),dtype=np.float32)
    def request(self,obj):
        if type(obj) is dict and set(obj)=={'wake'} and obj['wake'] is True:
            return copy.deepcopy(self.wake_reply)
        if 'commit' in obj:
            self.commits.append(obj['commit'])
            return dict(committed=obj['commit'])
        self.requests.append(copy.deepcopy(obj))
        spec=self.script.pop(0)
        if spec.get('sleep'):
            time.sleep(spec['sleep'])
        action=spec.get('action','UNKNOWN')
        out=dict(state=obj['state'],epoch=obj['epoch'],tick=obj['tick'],action=action,raw_action=action,
            wall_ms=spec.get('observer_ms',10.),s_hat_mm=spec.get('s_hat_mm'),interval_mm=spec.get('interval_mm'),
            e_out_mm=spec.get('e_out_mm',0.),MAD_out_mm=spec.get('MAD_out_mm',0.05))
        if action=='work':
            out.update(view={'center':[0.,0.]},mm=spec.get('mm'),uncut=spec.get('uncut',False),
                chart_route=spec.get('chart_route'),chart_anchor_mm=spec.get('chart_anchor_mm'),direct_lips_mm=spec.get('direct_lips_mm'),
                valid_rows=spec.get('valid_rows',[0,2,4,6,8,10]))
            if not spec.get('missing_chart'):
                out['chart']={'direction':[0.,0.,1.],'opening':[1.,0.,0.],'front':[0.,0.,0.],'aim':[0.,0.,.01],'limit':[0.,0.,.02]}
            if not spec.get('missing_tool'):
                out['tool']={'tip':[0.,0.,0.],'jaw':[0.,0.,1.],'hinge':[1.,0.,0.]}
        if 'after' in spec:
            spec['after']()
        return out


class CaptureHarness:
    def __init__(self,script,state='READ',closed=True):
        q=np.array([0.,0.,.08,0.,0.,0.])
        self.w=FakeWorld(q);self.w.mode=state
        self.p=FakePort(q,closed=closed);self.pipe=FakePipe(script)
        self.st=object.__new__(runner.Station)
        st=self.st;st.w=self.w;st.p=self.p;st.e={'scenario':'nominal','rgbd_seed_base':7000};st.r={'frames':[]}
        st.pipe=self.pipe;st.epoch=7;st.ready=q.copy();st.saved=[];st.side={};st.last_tick=-1;st.mover=0
        st.hold_pose=None;st.entrance_set=True;st.actually_injected=False;st.travel=[0.,0.]
        st.last=None;st.corr=0;st.events=[];st.arm_permit=[];st.update_count=0
        st.review_prior=None;st.review_prior_cut=None;st.accepted_staging=None;st.accepted_staging_tick=None
        st.post_bite_mm=None;st.post_bite_cut=None;st._passive_ticks=[];st._passive_epoch=None;st._passive_closures=None;st._passive_last_transition=None
        st._active_in_current_hold=False;st._accepted_reviews={}
        st.closed_work_count=1
        st.review_work=dict(index=1,tick=19,closures=0,tag='closed_secondary',mm=None,joints=q.copy())
    def capture(self,*args,**kwargs):
        old_raw=runner.base.raw
        image=np.zeros((960,1280,3),dtype=np.uint8);depth=np.zeros((960,1280),dtype=np.float32)
        def fake_raw(w,e,seq):
            meta=dict(K=[1280.,960.,1108.5128,100.],R=w.R.tolist(),t=w.t.tolist(),tick=w.ticks,
                rgbd_seed=e['rgbd_seed_base']+seq,ecm=w.target_of(w.view).tolist())
            now=time.perf_counter_ns()
            return (image,depth),meta,{},depth.copy(),now,now
        runner.base.raw=fake_raw
        try:
            return self.st.capture(*args,**kwargs)
        finally:
            runner.base.raw=old_raw


def read_harness(script):
    return CaptureHarness(script,state='READ',closed=True)


class CaptureRetryTests(unittest.TestCase):
    def test_stationary_unknown_reshoot_recovers_uncut_with_exact_rows_and_events(self):
        h=read_harness([dict(action='UNKNOWN'),dict(action='UNCUT')])
        got=h.capture('READ',False,True,False,'review')
        self.assertEqual(got['action'],'UNCUT')
        self.assertEqual([x['attempt_at_pause'] for x in h.st.r['frames']],[1,2])
        self.assertEqual([x['retry_cause'] for x in h.st.r['frames']],[None,'read_unknown'])
        self.assertEqual([x['rgbd_seed'] for x in h.st.r['frames']],[7000,7001])
        kinds=[x['kind'] for x in h.st.events]
        self.assertEqual(kinds,['review','read_unknown_reshoot'])
        self.assertEqual(h.st.events[0]['status'],'UNKNOWN')
        self.assertFalse(h.st.events[0]['conflict'])
        self.assertEqual(h.st.events[1]['source_serial'],0)
        self.assertEqual(len(h.pipe.requests),2)
        self.assertEqual(h.pipe.requests[1]['tick'],h.pipe.requests[0]['tick']+1)

    def test_unknown_exhaustion_hard_cap_three(self):
        h=read_harness([dict(action='UNKNOWN'),dict(action='UNKNOWN'),dict(action='UNKNOWN'),dict(action='UNCUT')])
        got=h.capture('READ',False,True,False,'review')
        self.assertEqual(got['action'],'UNKNOWN')
        self.assertEqual(len(h.st.r['frames']),3)
        self.assertEqual([x['retry_cause'] for x in h.st.r['frames']],[None,'read_unknown','read_unknown'])
        kinds=[x['kind'] for x in h.st.events]
        self.assertEqual(kinds,['review','read_unknown_reshoot','review','read_unknown_reshoot'])
        self.assertEqual(len(h.pipe.requests),3)

    def test_no_retry_for_conflicting_unknown_certificate_or_open(self):
        h=read_harness([dict(action='UNKNOWN',s_hat_mm=1.),dict(action='UNCUT')])
        h.st.review_work['mm']=3.
        got=h.capture('READ',False,True,False,'review')
        self.assertEqual(got['action'],'UNKNOWN')
        self.assertEqual(len(h.st.r['frames']),1)
        self.assertEqual(h.st.events,[])
        h=read_harness([dict(action='TARGET_CERT'),dict(action='UNCUT')])
        got=h.capture('READ',False,True,False,'review')
        self.assertEqual(got['action'],'TARGET_CERT')
        self.assertEqual(len(h.st.r['frames']),1)
        h=CaptureHarness([dict(action='UNKNOWN'),dict(action='UNCUT')],state='READ',closed=False)
        got=h.capture('READ',False,False,False,'review')
        self.assertEqual(got['action'],'UNKNOWN')
        self.assertEqual(len(h.st.r['frames']),1)

    def test_reference_commit_denied_for_conflict_unknown_and_timeout(self):
        h=read_harness([dict(action='UNCUT')])
        h.st.review_work['mm']=3.
        got=h.capture('READ',True,True,False,'review_ref')
        self.assertEqual(got['action'],'UNCUT')
        self.assertEqual(h.pipe.commits,[False])
        h=read_harness([dict(action='UNKNOWN'),dict(action='UNKNOWN'),dict(action='UNKNOWN')])
        h.capture('READ',True,True,False,'review_ref')
        self.assertEqual(h.pipe.commits,[False,False,False])
        h=read_harness([dict(action='UNCUT',sleep=.21),dict(action='UNCUT')])
        h.capture('READ',True,True,False,'review_ref')
        self.assertEqual(h.pipe.commits,[False,True])
        h=read_harness([dict(action='UNCUT')])
        h.st.review_work=None
        h.capture('READ',True,True,False,'review_ref')
        self.assertEqual(h.pipe.commits,[False])

    def test_late_certificate_or_conflicting_read_never_permits_timeout_reshoot(self):
        cases=[
            (dict(action='TARGET_CERT',sleep=.21,s_hat_mm=9.),None),
            (dict(action='BELOW_CERT',sleep=.21,s_hat_mm=4.),None),
            (dict(action='UNKNOWN',sleep=.21,s_hat_mm=1.),3.),
            (dict(action='UNCUT',sleep=.21),3.),
        ]
        for spec,work_mm in cases:
            h=read_harness([spec,dict(action='UNCUT')])
            h.st.review_work['mm']=work_mm
            got=h.capture('READ',False,True,False,'review')
            self.assertEqual(got['action'],'timeout')
            self.assertEqual(got['raw_action'],spec['action'])
            self.assertEqual(len(h.st.r['frames']),1)
            self.assertEqual(h.st.r['frames'][0]['attempt_at_pause'],1)
            self.assertIsNone(h.st.r['frames'][0]['retry_cause'])
            self.assertNotIn('timeout_reshoot',[x['kind'] for x in h.st.events])

    def test_observer_timeout_uses_same_bounded_nonconflicting_timeout_replacement(self):
        h=read_harness([dict(action='UNCUT',observer_ms=201.),dict(action='UNCUT')])
        got=h.capture('READ',False,True,False,'review')
        self.assertEqual(got['action'],'UNCUT')
        self.assertEqual(len(h.st.r['frames']),2)
        self.assertEqual(h.st.r['frames'][0]['decision']['action'],'timeout')
        self.assertEqual(h.st.r['frames'][0]['decision']['raw_action'],'UNCUT')
        self.assertEqual([x['retry_cause'] for x in h.st.r['frames']],[None,'timeout'])
        self.assertEqual([x['kind'] for x in h.st.events],['timeout_reshoot'])

    def test_late_near_target_unknown_timeout_never_triggers_second_look(self):
        h=read_harness([dict(action='UNKNOWN',sleep=.21,s_hat_mm=8.5),dict(action='UNCUT')])
        h.st.review_work['mm']=8.5
        got=h.capture('READ',False,True,False,'review')
        self.assertEqual(got['action'],'timeout')
        self.assertEqual(len(h.st.r['frames']),1)
        self.assertEqual(len(h.pipe.requests),1)
        self.assertEqual(h.st.events,[])
        h=read_harness([dict(action='UNKNOWN',sleep=.21,s_hat_mm=8.49),dict(action='UNCUT')])
        h.st.review_work['mm']=8.49
        got=h.capture('READ',False,True,False,'review')
        self.assertEqual(got['action'],'UNCUT')
        self.assertEqual([x['retry_cause'] for x in h.st.r['frames']],[None,'timeout'])
        self.assertEqual([x['kind'] for x in h.st.events],['timeout_reshoot'])

    def test_timeout_and_unknown_share_max3_and_timeout_after_unknown_stops(self):
        h=read_harness([dict(action='UNCUT',sleep=.21),dict(action='UNKNOWN'),dict(action='UNKNOWN')])
        got=h.capture('READ',False,True,False,'review')
        self.assertEqual(got['action'],'UNKNOWN')
        self.assertEqual(len(h.st.r['frames']),3)
        self.assertEqual([x['retry_cause'] for x in h.st.r['frames']],[None,'timeout','read_unknown'])
        kinds=[x['kind'] for x in h.st.events]
        self.assertEqual(kinds,['timeout_reshoot','review','read_unknown_reshoot'])
        h=read_harness([dict(action='UNKNOWN'),dict(action='UNCUT',sleep=.21),dict(action='UNCUT')])
        got=h.capture('READ',False,True,False,'review')
        self.assertEqual(got['action'],'timeout')
        self.assertEqual(len(h.st.r['frames']),2)
        self.assertEqual([x['retry_cause'] for x in h.st.r['frames']],[None,'read_unknown'])

    def test_motion_or_elapsed_removes_unknown_reshoot_permit(self):
        def move():
            h.w.q[0]+=1e-5
        h=read_harness([dict(action='UNKNOWN',after=move),dict(action='UNCUT')])
        with self.assertRaises(base_error()):
            h.capture('READ',False,True,False,'review')
        h=read_harness([dict(action='UNKNOWN',observer_ms=201.),dict(action='UNCUT')])
        got=h.capture('READ',False,True,False,'review')
        self.assertEqual(got['action'],'UNCUT')
        self.assertEqual(len(h.st.r['frames']),2)
        self.assertEqual(h.st.r['frames'][0]['decision']['raw_action'],'UNKNOWN')
        self.assertEqual(h.st.r['frames'][0]['retry_cause'],None)
        self.assertEqual(h.st.r['frames'][1]['retry_cause'],'timeout')
        self.assertEqual([x['kind'] for x in h.st.events],['timeout_reshoot'])

    def test_alignment_prior_exact_same_cut_and_stale_prior_rejected(self):
        script=[dict(action='work',mm=2.5,chart_route='certified_prior_state',chart_anchor_mm=2.5)]
        h=CaptureHarness(script,state='WORK',closed=True)
        h.st.review_prior=2.5;h.st.review_prior_cut=0
        got=h.capture('WORK',False,True,False,'closed_alignment',prior_mm=2.5)
        self.assertEqual(got['action'],'work')
        self.assertEqual(h.pipe.requests[0]['prior_mm'],2.5)
        for prior,cut,given in ((2.5,1,2.5),(None,0,2.5),(2.5,0,2.5000001),(2.5,0,None)):
            h=CaptureHarness([dict(action='work')],state='WORK',closed=True)
            h.st.review_prior=prior;h.st.review_prior_cut=cut
            with self.assertRaises(base_error()):
                h.capture('WORK',False,True,False,'closed_alignment',prior_mm=given)
            self.assertEqual(h.st.r['frames'],[])
        h=CaptureHarness([dict(action='work')],state='WORK',closed=True)
        h.st.review_prior=2.5;h.st.review_prior_cut=0
        with self.assertRaises(base_error()):
            h.capture('WORK',False,True,False,'work_entrance',prior_mm=2.5)


def base_error():
    return runner.base.drv.MotionVeto


class StationSolveCredentialTests(unittest.TestCase):
    def install_fake_ik(self,result):
        original=runner.solve_inplane
        calls=[]
        def fake(*args,**kwargs):
            calls.append((args,kwargs))
            return result
        runner.solve_inplane=fake
        self.addCleanup(lambda:setattr(runner,'solve_inplane',original))
        return calls

    def test_work_solve_requires_fresh_complete_credential_and_logs_choice(self):
        h=CaptureHarness([dict(action='work')],state='WORK',closed=True)
        st=h.st;q=st.ready
        h.w.args=SimpleNamespace(model=SimpleNamespace(pose=lambda x:np.eye(4)))
        h.w._tool_limits=lambda cutter,ws:(np.full(6,-5.),np.full(6,5.))
        st.last=None
        with self.assertRaises(base_error()):st.solve([0.,0.,0.],[0.,0.,1.],[1.,0.,0.])
        st.last=dict(epoch=st.epoch,tick=h.w.ticks,state='WORK',action='work',tool={},chart={})
        result=dict(q=np.array([.1,0.,.08,0.,0.,0.]),elevation_deg=-.5,reserve_deg=2.2)
        calls=self.install_fake_ik(result)
        got=st.solve([0.,0.,0.],[0.,0.,1.],[1.,0.,0.])
        np.testing.assert_array_equal(got,result['q'])
        self.assertEqual(calls[0][1],dict(staging=False))
        self.assertEqual(st.events[-1]['kind'],'inplane_solve')
        self.assertEqual(st.events[-1]['elevation_deg'],-.5)
        self.assertEqual(st.events[-1]['reserve_deg'],2.2)

    def test_staging_solve_binds_exact_row0_fresh_reference_and_logs_choice(self):
        h=CaptureHarness([dict(action='work')],state='WORK',closed=True)
        st=h.st;q=st.ready
        h.w.args=SimpleNamespace(model=SimpleNamespace(pose=lambda x:np.eye(4)))
        h.w._tool_limits=lambda cutter,ws:(np.full(6,-5.),np.full(6,5.))
        st.entrance_set=False;st.closed_work_count=0
        d=unit(np.array([0.,0.,1.]));op=unit(np.array([1.,0.,0.]));row0=np.array([.1,.2,.3])
        staging=dict(row0=row0.tolist(),entrance=(row0-.005*d).tolist(),direction=d.tolist(),opening=op.tolist())
        st.accepted_staging=copy.deepcopy(staging);st.accepted_staging_tick=h.w.ticks
        st.last=dict(epoch=st.epoch,tick=h.w.ticks,state='HOLD',action='in_band',reference=True,tag='loaded_ready',
            wall_ms=10.,observer_wall_ms=10.,e_out_mm=0.,MAD_out_mm=0.)
        result=dict(q=np.array([.2,0.,.08,0.,0.,0.]),elevation_deg=1.,reserve_deg=2.4)
        calls=self.install_fake_ik(result)
        got=st.solve_staging(copy.deepcopy(staging))
        np.testing.assert_array_equal(got,result['q'])
        args,kwargs=calls[0]
        np.testing.assert_array_equal(args[3],row0)
        np.testing.assert_array_equal(args[4],d)
        np.testing.assert_array_equal(args[5],op)
        self.assertIs(kwargs['staging'],True)
        self.assertEqual(st.events[-1]['kind'],'inplane_solve')
        self.assertIs(st.events[-1]['staging'],True)
        self.assertIsNot(runner.Station.grip,runner.base.Station.grip)


class RunnerBindingSourceTests(unittest.TestCase):
    def test_runtime_binding_pipe_and_inplane_events(self):
        source=(ROOT/'scripts/task/run_stage2_s2c_closed_loop_v3_6.py').read_text(encoding='ascii')
        self.assertIn('s2c_online_perception_v3_6.py',source)
        self.assertIn('episode=c.monitored(c.bind(base.episode,c=c,Station=Station,Pipe=Pipe,run_optical=optical_fsm.main,Stop=optical_fsm.Stop))',source)
        self.assertIn("self.event('inplane_solve',staging=False,elevation_deg=ans['elevation_deg'],reserve_deg=ans['reserve_deg'])",source)
        self.assertIn("self.event('inplane_solve',staging=True,elevation_deg=ans['elevation_deg'],reserve_deg=ans['reserve_deg'])",source)
        self.assertIn('axis_col=2,yaw_col=0',source)
        self.assertIs(runner.Stop,fsm.Stop)


class WorkGeometryAndWakeTests(unittest.TestCase):
    def frozen_inputs(self):
        size=8
        xy=np.zeros((15,2),float);vis=np.ones(15,dtype=bool);heat=np.zeros((15,2))
        off0=np.array([0,0],dtype=int);off=np.array([0,0],dtype=int);mask=np.zeros((size,size),dtype=np.uint8)
        fwd=np.zeros((size,size,2));bwd=np.zeros((size,size,2))
        decoded=(xy,vis,heat,off0,off,mask,fwd,bwd)
        z=np.full((size,size),.1,dtype=np.float32)
        k=np.array([457.2,457.2,4.,4.])
        return decoded,z,k

    def test_frozen_reader_geometry_prior_binding_diagnostics_and_raw_route(self):
        decoded,z,k=self.frozen_inputs()
        lifted=np.zeros((6,2,3),float)
        for row in range(6):
            lifted[row,:,0]=row;lifted[row,:,1]=(0,1);lifted[row,:,2]=.1+.001*row
        chart_calls=[];project_calls=[]
        def chart(pairs,valid,mm):
            chart_calls.append((pairs.copy(),valid.copy(),mm))
            return {'anchor_mm':mm,'valid':valid.tolist()} if type(mm) in (int,float) and math.isfinite(mm) else None
        def project(target,ids,uv,centres,supported,scale,apex=None):
            project_calls.append((target.copy(),apex))
            return (.2,7.5)
        source=(ROOT/'scripts/learn/s2u3b1_slit_reader_v5_1.py').read_text(encoding='ascii')
        a=source.index('def read_geometry(decoded,z,k,*,work=False,prior=None,bias=False):')
        b=source.index('\n\ndef paired(net,items,events=None,*,work=False,prior=None,bias=False):',a)
        optical=SimpleNamespace(paired_banks=lambda mask,pts,r:np.ones(6,dtype=bool),offsets=lambda *args:np.array([[0,0]]))
        globs=dict(np=np,ndimage=None,geometry=SimpleNamespace(optical=optical),
            planes_with_quality=lambda *args:(lifted,None),bank_neighborhoods=lambda mask,r:np.ones((2,*mask.shape),dtype=bool),
            Optical=object,_sample=lambda *args:np.zeros((6,2,2)),make_chart=chart,project=project,_aperture=lambda *args:(None,'no_aperture'))
        exec(compile(source[a:b],'<frozen read_geometry>','exec'),globs)
        reader=SimpleNamespace(read_geometry=globs['read_geometry'],make_chart=chart,project=project)
        got=worker.work_geometry(reader,decoded,z,k,3.25,closed=True,tag='closed_alignment')
        self.assertEqual(got['chart_route'],'certified_prior_state')
        self.assertEqual(got['chart_anchor_mm'],3.25)
        self.assertEqual(got['direct_lips_mm'],7.5)
        self.assertEqual(got['raw_chart_route'],'direct_lips')
        self.assertEqual(got['chart'].prefix_mm,3)
        self.assertEqual(got['valid_rows'],[0,2,4,6,8,10])
        self.assertIsNone(got['mm'])
        self.assertEqual(chart_calls,[])
        self.assertIs(project_calls[0][1],None)
        self.assertTrue(np.isfinite(got['chart'].opening).all())

    def test_no_prior_uses_frozen_path_and_invalid_or_unanchored_prior_fails_closed(self):
        sentinel=dict(mm=1.,chart={'x':1},chart_route='verified_frontier')
        calls=[]
        def read_geometry(decoded,z,k,*,work=False,prior=None,bias=False):
            calls.append((work,prior,bias));return sentinel
        reader=SimpleNamespace(read_geometry=read_geometry,make_chart=lambda *a:None,project=lambda *a:None)
        got=worker.work_geometry(reader,None,None,None,None,closed=True,tag='work_entrance')
        self.assertEqual(got['mm'],sentinel['mm']);self.assertIsNone(got['chart'])
        self.assertIsNone(got['chart_route']);self.assertEqual(got['raw_chart_route'],'verified_frontier')
        self.assertEqual(got['valid_rows'],[]);self.assertEqual(calls,[(True,None,False)])
        with self.assertRaises(ValueError):worker.work_geometry(reader,None,None,None,float('nan'),closed=True,tag='closed_alignment')

    def synthetic_reader(self,lifted,project_mm=7.5):
        decoded,z,k=self.frozen_inputs()
        chart_calls=[]
        def chart(pairs,valid,mm):
            chart_calls.append((pairs.copy(),valid.copy(),mm))
            ids=np.flatnonzero(valid);rows=np.asarray(worker.ROWS,dtype=float)[ids]
            if mm is None or not np.isfinite(mm) or not 0<=mm<=10.5 or len(ids)<3 or rows[-1]!=10 or mm<rows[0]:
                return None
            a=pairs[ids];mid=a.mean(1);axis=mid[-1]-mid[0];norm=np.linalg.norm(axis)
            if norm<1e-6:return None
            d=axis/norm
            if np.any(np.diff(mid@d)<=0):return None
            def at(x):
                j=int(np.clip(np.searchsorted(rows,x),1,len(rows)-1));f=(x-rows[j-1])/(rows[j]-rows[j-1])
                if not 0<=f<=(1.08 if rows[j]==10 else 1.):return None
                return a[j-1]+f*(a[j]-a[j-1])
            front=at(mm);aim=at(9.)
            if front is None or aim is None:return None
            opening=front[1]-front[0];opening-=d*(opening@d);norm=np.linalg.norm(opening)
            if norm<1e-6:return None
            return SimpleNamespace(prefix_mm=int(np.floor(mm+.5)),front=front.mean(0),direction=d,
                opening=opening/norm,aim=aim.mean(0),limit=mid[-1])
        def project(target,ids,uv,centres,supported,scale,apex=None):
            return None if project_mm is None else (.2,project_mm)
        source=(ROOT/'scripts/learn/s2u3b1_slit_reader_v5_1.py').read_text(encoding='ascii')
        a=source.index('def read_geometry(decoded,z,k,*,work=False,prior=None,bias=False):')
        b=source.index('\n\ndef paired(net,items,events=None,*,work=False,prior=None,bias=False):',a)
        optical=SimpleNamespace(paired_banks=lambda mask,pts,r:np.ones(6,dtype=bool),offsets=lambda *args:np.array([[0,0]]))
        globs=dict(np=np,ndimage=None,geometry=SimpleNamespace(optical=optical),
            planes_with_quality=lambda *args:(lifted,None),bank_neighborhoods=lambda mask,r:np.ones((2,*mask.shape),dtype=bool),
            Optical=object,_sample=lambda *args:np.zeros((6,2,2)),make_chart=chart,project=project,
            _aperture=lambda *args:(None,'no_aperture'))
        exec(compile(source[a:b],'<frozen read_geometry>','exec'),globs)
        reader=SimpleNamespace(read_geometry=globs['read_geometry'],make_chart=chart,project=project)
        return reader,decoded,z,k,chart_calls

    def banks(self,missing=(),opening_variant=False,flat=False):
        lifted=np.zeros((6,2,3),float)
        for i,row in enumerate(worker.ROWS):
            x=0. if flat else float(row)
            chord=np.array([0.,1.,0.])
            if opening_variant and i==1:chord=np.array([0.,2.,.02])
            if opening_variant and i==2:chord=np.array([0.,1.,-.01])
            zed=.1 if flat else .1+.001*i
            lifted[i,0]=[x,0.,zed]
            lifted[i,1]=[x,chord[1],zed+chord[2]]
        for i in missing:lifted[i]=np.nan
        return lifted

    def test_open_extrapolation_excludes_synthetic_row_from_mean_chord(self):
        lifted=self.banks(missing=(0,),opening_variant=True)
        reader,decoded,z,k,calls=self.synthetic_reader(lifted)
        got=worker.work_geometry(reader,decoded,z,k,0.,closed=False,tag='open_closure_gate')
        self.assertEqual(got['chart_route'],'certified_uncut_open_extrapolated')
        self.assertEqual(got['chart_anchor_mm'],0.)
        self.assertEqual(got['valid_rows'],[2,4,6,8,10])
        expected=np.array([0.,1.2,.002]);d=got['chart'].direction;expected-=d*(expected@d);expected=expected/np.linalg.norm(expected)
        np.testing.assert_allclose(got['chart'].opening,expected,atol=1e-12)
        denied=worker.work_geometry(reader,decoded,z,k,0.,closed=True,tag='closed_alignment')
        self.assertIsNone(denied['chart']);self.assertIsNone(denied['chart_route'])
        self.assertEqual(denied['valid_rows'],[2,4,6,8,10])

    def test_row8_clamped_combined_route_and_distal_prior_fail_closed(self):
        lifted=self.banks(missing=(0,5))
        reader,decoded,z,k,calls=self.synthetic_reader(lifted)
        got=worker.work_geometry(reader,decoded,z,k,0.,closed=False,tag='open_closure_gate')
        self.assertEqual(got['chart_route'],'certified_uncut_open_extrapolated_row8_clamped')
        row8_mid=lifted[4].mean(0)
        np.testing.assert_allclose(got['chart'].aim,row8_mid,atol=1e-12)
        np.testing.assert_allclose(got['chart'].limit,row8_mid,atol=1e-12)
        lifted=self.banks(missing=(5,))
        reader,decoded,z,k,calls=self.synthetic_reader(lifted)
        got=worker.work_geometry(reader,decoded,z,k,5.9,closed=True,tag='closed_alignment')
        self.assertEqual(got['chart_route'],'certified_prior_row8_clamped')
        got=worker.work_geometry(reader,decoded,z,k,6.,closed=True,tag='closed_alignment')
        self.assertIsNone(got['chart']);self.assertIsNone(got['chart_anchor_mm'])
        self.assertEqual(got['valid_rows'],[0,2,4,6,8])

    def test_degenerate_or_nonmonotone_prior_banks_fail_closed(self):
        for lifted in (self.banks(flat=True),self.banks(missing=(1,2,3,4))):
            reader,decoded,z,k,calls=self.synthetic_reader(lifted)
            got=worker.work_geometry(reader,decoded,z,k,3.,closed=True,tag='closed_alignment')
            self.assertIsNone(got['chart']);self.assertIsNone(got['chart_route'])
            self.assertIsNone(got['chart_anchor_mm'])

    def test_ordinary_chart_opening_uses_observed_mean_chord_and_scalar_is_not_upgraded(self):
        lifted=self.banks(opening_variant=True)
        reader,decoded,z,k,calls=self.synthetic_reader(lifted)
        got=worker.work_geometry(reader,decoded,z,k,None,closed=True,tag='work_entrance')
        self.assertEqual(got['chart_route'],'direct_lips')
        expected=np.array([0.,7/6,.01/6]);d=got['chart'].direction;expected-=d*(expected@d);expected=expected/np.linalg.norm(expected)
        np.testing.assert_allclose(got['chart'].opening,expected,atol=1e-12)
        self.assertIsNone(got['mm'])
        self.assertEqual(got['raw_chart_route'],'direct_lips')

    def test_no_prior_zero_front_chord_still_uses_nondegenerate_observed_mean(self):
        lifted=self.banks()
        lifted[3,1]=lifted[3,0].copy()
        reader,decoded,z,k,calls=self.synthetic_reader(lifted,project_mm=6.)
        got=worker.work_geometry(reader,decoded,z,k,None,closed=True,tag='work_entrance')
        self.assertIsNotNone(got['chart'])
        self.assertEqual(got['chart_route'],'direct_lips')
        np.testing.assert_allclose(got['chart'].opening,np.array([0.,1.,0.]),atol=1e-12)
        self.assertIsNone(got['mm'])

    def test_no_prior_degenerate_mean_or_malformed_inputs_produce_no_chart(self):
        lifted=self.banks()
        for i in range(6):lifted[i,1]=lifted[i,0].copy()
        reader,decoded,z,k,calls=self.synthetic_reader(lifted,project_mm=6.)
        got=worker.work_geometry(reader,decoded,z,k,None,closed=True,tag='work_entrance')
        self.assertIsNone(got['chart'])
        self.assertIsNone(got['chart_route'])
        self.assertIsNone(worker._ordinary_chart(None,None,6.,lambda *a:None))
        self.assertIsNone(worker._ordinary_chart(lifted,np.ones(5,dtype=bool),6.,lambda *a:None))
        self.assertIsNone(worker._ordinary_chart(lifted,np.ones(6,dtype=bool),None,lambda *a:None))
        self.assertIsNone(worker._chart_with_opening(object(),np.array([1.,0.,0.])))
        class BadChart:
            def __init__(self,*args):raise TypeError('bad constructor')
        malformed=object.__new__(BadChart)
        for name in ('prefix_mm','front','direction','opening','aim','limit'):setattr(malformed,name,None)
        self.assertIsNone(worker._chart_with_opening(malformed,np.array([1.,0.,0.])))

    def test_wake_exact_malformed_dispatch_and_no_shm_optical_state_mutation(self):
        class Torch:
            class cuda:
                sync=0
                @classmethod
                def synchronize(cls):cls.sync+=1
        class Zero:
            def __init__(self):self.count=0
            def zero_(self):self.count+=1
        obj=object.__new__(worker.OpticalWorker)
        obj._wake_zero=Zero();obj.torch=Torch;obj.pending={'x':1};obj.last_tick=4;obj.epoch=2
        before=(dict(obj.pending),obj.last_tick,obj.epoch)
        self.assertEqual(worker.OpticalWorker.wake(obj),{'awake':True})
        self.assertEqual((obj._wake_zero.count,Torch.cuda.sync),(1,1))
        self.assertEqual((dict(obj.pending),obj.last_tick,obj.epoch),before)
        self.assertTrue(worker.is_wake({'wake':True}))
        for bad in ({'wake':1},{'wake':True,'x':1},{},[],{'wake':False}):self.assertFalse(worker.is_wake(bad))
        size=worker_v2.NATIVE_H*worker_v2.NATIVE_W*3+worker_v2.NATIVE_H*worker_v2.NATIVE_W*4
        shm=shared_memory.SharedMemory(create=True,size=size)
        class Fake:
            def __init__(self):self.wakes=0;self.decides=0
            def wake(self):self.wakes+=1;return {'awake':True}
            def decide(self,*args):self.decides+=1;return {}
            def close(self):self.closed=True
        fake=Fake();stdin=text_io.StringIO('{"wake":true}\n{"wake":true,"x":1}\n');stdout=text_io.StringIO()
        oldin,oldout=sys.stdin,sys.stdout
        try:
            sys.stdin=stdin;sys.stdout=stdout;worker.serve(fake,shm.name)
        finally:
            sys.stdin=oldin;sys.stdout=oldout;shm.close();shm.unlink()
        lines=[__import__('json').loads(x) for x in stdout.getvalue().splitlines()]
        self.assertEqual(lines[0],{'ready':True,'warmups':5})
        self.assertEqual(lines[1],{'awake':True})
        self.assertEqual(fake.wakes,1);self.assertEqual(fake.decides,0)

    def test_worker_source_has_no_top_level_torch_or_protocol_import(self):
        source=(ROOT/'scripts/learn/s2c_online_perception_v3_6.py').read_text(encoding='ascii')
        self.assertNotIn('s2c_protocol_v3_6',source)
        self.assertNotIn('\nimport torch\n',source)
        self.assertNotIn('_observe_work_v35',source)
        self.assertIn('work_geometry(self.optics.slit_reader,decoded,zc,k,prior,closed=obj',source)
        for key in ('chart_route','chart_anchor_mm','direct_lips_mm','raw_chart_route'):
            self.assertIn(key+'=',source)


class SupportPolicyTests(unittest.TestCase):
    def row(self,e=0.,mad=.05,wall=20.,tick=1,epoch=3,action=None):
        return dict(state='HOLD',epoch=epoch,tick=tick,e_out_mm=e,MAD_out_mm=mad,wall_ms=wall,
            action=action or fsm.expected_action(e,mad))

    def test_positive_and_negative_passive_acceptance_two_distinct_reads_no_motion(self):
        for e in (.05,-.2):
            pol=fsm.SupportPolicy(3)
            first=pol.consume(self.row(e=e,tick=1),3,1)
            self.assertEqual(first,('CONFIRM_SECOND_READ',()))
            self.assertTrue(pol.passive_no_pull)
            second=pol.consume(self.row(e=e,tick=2),3,2)
            self.assertEqual(second,('COMPLETE',()))
            self.assertTrue(pol.passive_no_pull)
            self.assertEqual((pol.updates,pol.travel),(0,0.))

    def test_stale_duplicate_dispersion_timeout_epoch_and_stopped_no_revival(self):
        for mutate in (
            lambda r:r.update(tick=1),
            lambda r:r.update(MAD_out_mm=.16),
            lambda r:r.update(wall_ms=201.),
            lambda r:r.update(epoch=4),
            lambda r:r.update(action='would_pull')):
            pol=fsm.SupportPolicy(3);pol.consume(self.row(tick=1),3,1)
            bad=self.row(tick=2);mutate(bad)
            state,steps=pol.consume(bad,3,2)
            self.assertEqual((state,steps),('HOLD',()));self.assertTrue(pol.stopped)
            revived=pol.consume(self.row(tick=3),3,3)
            self.assertEqual(revived,('HOLD',()));self.assertFalse(pol.passive_no_pull)

    def test_active_would_pull_latches_and_passive_never_returns_after_active(self):
        pol=fsm.SupportPolicy(3)
        state,steps=pol.consume(self.row(e=.2,tick=1),3,1)
        self.assertEqual(state,'RECOVER_TENSION')
        self.assertTrue(steps);self.assertFalse(pol.passive_no_pull)
        state,steps=pol.consume(self.row(e=.05,tick=2),3,2)
        self.assertFalse(pol.passive_no_pull)
        self.assertNotEqual(state,'COMPLETE')
        self.assertEqual(pol.passive_count,0)

    def test_active_branch_still_requires_two_true_in_band_reads(self):
        pol=fsm.SupportPolicy(3)
        state,steps=pol.consume(self.row(e=.2,tick=1),3,1)
        self.assertEqual(state,'RECOVER_TENSION')
        first=pol.consume(self.row(e=0.,tick=2),3,2)
        self.assertEqual(first,('CONFIRM_SECOND_READ',()));self.assertFalse(pol.passive_no_pull)
        second=pol.consume(self.row(e=0.,tick=3),3,3)
        self.assertEqual(second,('COMPLETE',()));self.assertFalse(pol.passive_no_pull)
        pol=fsm.SupportPolicy(3);pol.consume(self.row(e=.2,tick=1),3,1)
        state,steps=pol.consume(self.row(e=-.2,tick=2),3,2)
        self.assertEqual((state,steps),('HOLD',()));self.assertTrue(pol.stopped)

    def test_certified_alignment_consistent_bypass_is_exclusive_and_postbite_not_bypassed(self):
        base=dict(tag='closed_alignment',closed=True,valid_rows=[0,2,4,6,8,10],chart_route='certified_prior_state',chart_anchor_mm=3.,mm=8.,chart={'ok':1})
        fsm.consistent(base,3.)
        for row in (dict(base,chart_anchor_mm=3.1),dict(base,chart_route='direct_lips'),dict(base,tag='post_bite_view')):
            with self.assertRaises(fsm.Stop):fsm.consistent(row,3.)
        with self.assertRaises(fsm.Stop):fsm.consistent(dict(tag='post_bite_view',mm=8.),3.)


class PassiveSupportStationValidationTests(unittest.TestCase):
    def passive_capture(self,script):
        h=CaptureHarness(script,state='HOLD',closed=True)
        h.st.hold_pose=(h.w.R.copy(),h.w.t.copy())
        return h

    def test_two_distinct_fresh_passive_reads_validate_without_permit(self):
        h=self.passive_capture([dict(action='in_band'),dict(action='in_band')])
        first=h.capture('HOLD',False,True,True,'support')
        h.st.event('support',tick=first['tick'],transition='CONFIRM_SECOND_READ',micro_m=[],requested_m=0,
            passive_no_pull=True,e_out_mm=first['e_out_mm'])
        second=h.capture('HOLD',False,True,True,'support')
        h.st.event('support',tick=second['tick'],transition='COMPLETE',micro_m=[],requested_m=0,
            passive_no_pull=True,e_out_mm=second['e_out_mm'])
        self.assertEqual([x['transition'] for x in h.st.events],['CONFIRM_SECOND_READ','COMPLETE'])
        self.assertEqual(h.st.arm_permit,[]);self.assertEqual(h.st.update_count,0)
        self.assertNotEqual(first['tick'],second['tick'])

    def test_spoofed_passive_motion_duplicate_or_stopped_evidence_refused(self):
        h=self.passive_capture([dict(action='in_band')])
        row=h.capture('HOLD',False,True,True,'support')
        base=dict(tick=row['tick'],transition='CONFIRM_SECOND_READ',micro_m=[],requested_m=0,
            passive_no_pull=True,e_out_mm=row['e_out_mm'])
        for mutation in (dict(micro_m=[.0001],requested_m=.0001),dict(e_out_mm=.2),dict(tick=row['tick']+1),dict(transition='HOLD')):
            h.st.events=[];h.st._passive_ticks=[];h.st._passive_epoch=None;h.st._passive_closures=None
            with self.assertRaises(base_error()):h.st.event('support',**dict(base,**mutation))
        h.st.events=[];h.st._active_in_current_hold=True
        with self.assertRaises(base_error()):h.st.event('support',**base)


class WorkRetryAndPostBiteTests(unittest.TestCase):
    def test_missing_work_recovers_with_bounded_shared_rows_and_stationary_audit(self):
        h=CaptureHarness([dict(action='work',missing_chart=True,mm=2.5),dict(action='work',mm=2.5)],state='WORK',closed=True)
        got=h.capture('WORK',False,True,False,'work_entrance')
        self.assertEqual(got['action'],'work')
        self.assertEqual([x['attempt_at_pause'] for x in h.st.r['frames']],[1,2])
        self.assertEqual([x['retry_cause'] for x in h.st.r['frames']],[None,'work_missing'])
        self.assertEqual([x['work_retry_conflict'] for x in h.st.r['frames']],[False,False])
        self.assertEqual([x['work_stationary'] for x in h.st.r['frames']],[True,True])
        self.assertEqual([x['kind'] for x in h.st.events],['work_missing_reshoot'])
        self.assertEqual(h.st.events[0]['source_serial'],0)
        self.assertEqual(h.pipe.requests[1]['tick'],h.pipe.requests[0]['tick']+1)
        first=h.st.r['frames'][0]['decision']
        self.assertIn('wake_ms',first);self.assertIn('ready_to_reply_ms',first)
        self.assertGreaterEqual(first['ready_to_reply_ms'],first['wall_ms'])
        self.assertGreaterEqual(first['ready_to_reply_ms']+1e-6,first['wake_ms']+first['wall_ms'])

    def test_missing_work_hard_cap_three_and_open_never_retries(self):
        h=CaptureHarness([dict(action='work',missing_tool=True) for _ in range(4)],state='WORK',closed=True)
        got=h.capture('WORK',False,True,False,'work_entrance')
        self.assertIsNone(got.get('tool'))
        self.assertEqual(len(h.st.r['frames']),3)
        self.assertEqual([x['retry_cause'] for x in h.st.r['frames']],[None,'work_missing','work_missing'])
        h=CaptureHarness([dict(action='work',missing_tool=True,missing_chart=True),dict(action='work')],state='WORK',closed=False)
        h.st.review_prior=0.;h.st.review_prior_cut=0
        got=h.capture('WORK',False,False,False,'open_closure_gate',prior_mm=0.)
        self.assertEqual(len(h.st.r['frames']),1)
        self.assertIsNone(h.st.r['frames'][0]['retry_cause'])

    def test_missing_work_conflict_motion_camera_and_open_never_retry(self):
        h=CaptureHarness([dict(action='work',missing_chart=True,mm=1.),dict(action='work',mm=1.)],state='WORK',closed=True)
        h.st.review_prior=3.;h.st.review_prior_cut=0
        got=h.capture('WORK',False,True,False,'work_entrance')
        self.assertEqual(len(h.st.r['frames']),1)
        self.assertTrue(h.st.r['frames'][0]['work_retry_conflict'])
        self.assertEqual(h.st.events,[])
        def move():h.w.q[0]+=1e-5
        h=CaptureHarness([dict(action='work',missing_chart=True,after=move),dict(action='work')],state='WORK',closed=True)
        with self.assertRaises(base_error()):h.capture('WORK',False,True,False,'work_entrance')
        def camera():h.w.t=h.w.t+1e-5
        h=CaptureHarness([dict(action='work',missing_chart=True,after=camera),dict(action='work')],state='WORK',closed=True)
        got=h.capture('WORK',False,True,False,'work_entrance')
        self.assertEqual(len(h.st.r['frames']),1)
        self.assertFalse(h.st.r['frames'][0]['work_stationary'])

    def test_closed_alignment_retry_does_not_require_entrance_pose(self):
        h=CaptureHarness([dict(action='work',missing_chart=True,mm=2.5),dict(action='work',mm=2.5,chart_route='certified_prior_state',chart_anchor_mm=2.5)],state='WORK',closed=True)
        h.w.q=h.w.q+np.array([.01,0.,0.,0.,0.,0.])
        h.st.review_prior=2.5;h.st.review_prior_cut=0
        got=h.capture('WORK',False,True,False,'closed_alignment',prior_mm=2.5)
        self.assertEqual(got['action'],'work')
        self.assertEqual(len(h.st.r['frames']),2)
        self.assertEqual([x['work_stationary'] for x in h.st.r['frames']],[True,True])
        entrance=np.asarray(h.p.report['entrance_q'],float)
        self.assertGreater(np.linalg.norm(h.w.q-entrance),1e-4)

    def test_certified_prior_chart_diagnostics_do_not_veto_missing_tool_retry(self):
        first=dict(action='work',missing_tool=True,mm=1.,chart_route='certified_prior_state',chart_anchor_mm=2.5)
        h=CaptureHarness([first,dict(action='work',mm=1.,chart_route='certified_prior_state',chart_anchor_mm=2.5)],state='WORK',closed=True)
        h.w.q=h.w.q+np.array([.01,0.,0.,0.,0.,0.])
        h.st.review_prior=2.5;h.st.review_prior_cut=0
        got=h.capture('WORK',False,True,False,'closed_alignment',prior_mm=2.5)
        self.assertEqual(got['action'],'work')
        self.assertEqual([x['retry_cause'] for x in h.st.r['frames']],[None,'work_missing'])
        self.assertFalse(h.st.r['frames'][0]['work_retry_conflict'])

    def test_wrong_certified_anchor_or_rows_veto_missing_work_replacement(self):
        for mutation in (dict(chart_anchor_mm=2.4),dict(valid_rows=[0,2,4,6,8])):
            first=dict(action='work',missing_tool=True,mm=None,chart_route='certified_prior_state',chart_anchor_mm=2.5);first.update(mutation)
            h=CaptureHarness([first,dict(action='work',mm=None)],state='WORK',closed=True)
            h.w.q=h.w.q+np.array([.01,0.,0.,0.,0.,0.])
            h.st.review_prior=2.5;h.st.review_prior_cut=0
            with self.assertRaises(base_error()):
                h.capture('WORK',False,True,False,'closed_alignment',prior_mm=2.5)
            self.assertEqual(len(h.st.r['frames']),1)
            self.assertTrue(h.st.r['frames'][0]['work_retry_conflict'])
            self.assertEqual(h.st.events,[])

    def test_forged_complete_or_claimed_missing_credential_hard_refuses_after_logged_shutter(self):
        forged_ref=dict(action='work',mm=2.5,chart_anchor_mm=2.5)
        h=CaptureHarness([forged_ref],state='WORK',closed=True)
        with self.assertRaises(base_error()):
            h.capture('WORK',True,True,False,'entrance_work_ref')
        self.assertEqual(h.pipe.commits,[False])
        self.assertEqual(len(h.st.r['frames']),1)
        complete=dict(action='work',mm=2.5)
        h=CaptureHarness([complete],state='WORK',closed=True)
        h.st.review_prior=2.5;h.st.review_prior_cut=0
        with self.assertRaises(base_error()):
            h.capture('WORK',False,True,False,'closed_alignment',prior_mm=2.5)
        self.assertEqual(len(h.st.r['frames']),1)
        missing_claim=dict(action='work',missing_chart=True,mm=None,
            chart_route='certified_prior_state',chart_anchor_mm=2.5)
        h=CaptureHarness([missing_claim,dict(action='work',mm=None)],state='WORK',closed=True)
        h.st.review_prior=2.5;h.st.review_prior_cut=0
        with self.assertRaises(base_error()):
            h.capture('WORK',False,True,False,'closed_alignment',prior_mm=2.5)
        self.assertEqual(len(h.st.r['frames']),1)
        self.assertEqual(len(h.pipe.requests),1)
        self.assertEqual(h.st.events,[])

    def test_valid_open_certified_row_still_refuses_locked_open_point8_conflict(self):
        spec=dict(action='work',mm=.81,chart_route='certified_uncut_open_extrapolated',
            chart_anchor_mm=0.,valid_rows=[2,4,6,8,10])
        h=CaptureHarness([spec],state='WORK',closed=False)
        h.st.review_prior=0.;h.st.review_prior_cut=0
        got=h.capture('WORK',False,False,False,'open_closure_gate',prior_mm=0.)
        with self.assertRaises(fsm.Stop):fsm.consistent(got,0.)
        spec['mm']=.79
        h=CaptureHarness([spec],state='WORK',closed=False)
        h.st.review_prior=0.;h.st.review_prior_cut=0
        got=h.capture('WORK',False,False,False,'open_closure_gate',prior_mm=0.)
        fsm.consistent(got,0.)

    def test_capture_requires_exact_bool_closed_and_reference(self):
        h=CaptureHarness([dict(action='work')],state='WORK',closed=True)
        for ref,closed in ((1,True),(False,1),(1,1)):
            with self.assertRaises(base_error()):
                h.capture('WORK',ref,closed,False,'work_entrance')
        self.assertEqual(h.st.r['frames'],[])
        self.assertEqual(h.pipe.requests,[])
        h=read_harness([dict(action='UNCUT')])
        with self.assertRaises(base_error()):
            h.capture('READ',1,True,False,'review')
        self.assertEqual(h.st.r['frames'],[])

    def test_reference_commit_waits_for_complete_work_credentials(self):
        h=CaptureHarness([dict(action='work',missing_chart=True,mm=2.5),dict(action='work',mm=2.5)],state='WORK',closed=True)
        got=h.capture('WORK',True,True,False,'entrance_work_ref')
        self.assertEqual(got['action'],'work')
        self.assertEqual(h.pipe.commits,[False,True])

    def test_malformed_wake_ack_refuses_before_shutter_write_or_retry(self):
        h=CaptureHarness([dict(action='work')],state='WORK',closed=True)
        h.pipe.wake_reply={'awake':True,'extra':1}
        with self.assertRaises(base_error()):h.capture('WORK',False,True,False,'work_entrance')
        self.assertEqual(h.st.r['frames'],[])
        self.assertEqual(h.pipe.requests,[])

    def test_support_timeout_has_no_replacement(self):
        h=CaptureHarness([dict(action='in_band',sleep=.21),dict(action='in_band')],state='HOLD',closed=True)
        h.st.hold_pose=(h.w.R.copy(),h.w.t.copy())
        got=h.capture('HOLD',False,True,True,'support')
        self.assertEqual(got['action'],'timeout')
        self.assertEqual(len(h.st.r['frames']),1)
        self.assertNotIn('timeout_reshoot',[x['kind'] for x in h.st.events])

    def test_post_bite_conflict_blocks_commit_and_retry_stale_cut_ignored(self):
        h=read_harness([dict(action='UNKNOWN',s_hat_mm=3.),dict(action='UNCUT')])
        h.st.review_work['mm']=3.;h.st.post_bite_mm=5.;h.st.post_bite_cut=0
        got=h.capture('READ',True,True,False,'review_ref')
        self.assertEqual(got['action'],'UNKNOWN')
        self.assertEqual(len(h.st.r['frames']),1)
        self.assertEqual(h.pipe.commits,[False])
        self.assertEqual(h.st.events,[])
        self.assertIsNone(h.st.review_prior)
        h=read_harness([dict(action='UNKNOWN',s_hat_mm=3.),dict(action='UNCUT')])
        h.st.review_work['mm']=3.;h.st.post_bite_mm=5.;h.st.post_bite_cut=1
        got=h.capture('READ',False,True,False,'review')
        self.assertEqual(len(h.st.r['frames']),2)
        self.assertEqual([x['retry_cause'] for x in h.st.r['frames']],[None,'read_unknown'])
        self.assertIn('read_unknown_reshoot',[x['kind'] for x in h.st.events])
        self.assertIsNone(h.st.r['frames'][0]['decision']['post_bite_mm'])

    def test_post_bite_capture_stores_finite_same_cut_scalar(self):
        h=CaptureHarness([dict(action='work',mm=4.25)],state='WORK',closed=True)
        got=h.capture('WORK',False,True,False,'post_bite_view')
        self.assertEqual(got['action'],'work')
        self.assertEqual(h.st.post_bite_mm,4.25)
        self.assertEqual(h.st.post_bite_cut,0)


class LockedAdvanceFsmBehaviorTests(unittest.TestCase):
    class Sentinel(Exception):pass

    def view(self):
        c=np.array([640.,480.])
        tool=np.array([[640.,480.],[641.,480.],[640.,481.],[641.,481.]])
        return dict(center=c.tolist(),bank_bounds=[[600.,430.],[680.,530.]],bounds=[[590.,420.],[690.,540.]],
            depth=.1,objects=[],shape=[1280,960],tool_uv=tool.tolist())

    def chart(self,jaw,hinge):
        d=np.array([0.,0.,1.]);op=np.array([1.,0.,0.])
        return dict(direction=d.tolist(),opening=op.tolist(),front=[0.,0.,.001],aim=[0.,0.,.01],limit=[0.,0.,.02]),d,op

    def row(self,state,action,tag,tick,epoch,**extra):
        out=dict(state=state,action=action,raw_action=action,epoch=epoch,tick=tick,wall_ms=5.,observer_wall_ms=5.,
            ready_to_reply_ms=8.,R=np.eye(3).tolist(),t=[0.,0.,0.],focal=1000.,ecm=list(fsm.WORK),tag=tag,
            e_out_mm=0.,MAD_out_mm=.05,attempt_at_pause=1,retry_cause=None)
        out.update(extra);return out

    def work_row(self,tag,tick,epoch,jaw,hinge,certified=False):
        chart,d,op=self.chart(jaw,hinge)
        tool=dict(tip=[0.,0.,0.],jaw=list(map(float,jaw)),hinge=list(map(float,hinge)))
        extra=dict(chart=chart,tool=tool,view=self.view(),mm=0.,uncut=True)
        if certified:extra.update(chart_route='certified_prior_state',chart_anchor_mm=0.,valid_rows=[0,2,4,6,8,10],closed=True)
        return self.row('WORK','work',tag,tick,epoch,**extra)

    def test_locked_pose_advance_uses_verified_jaw_and_hinge_axes(self):
        d=np.array([0.,0.,1.]);y=np.array([0.,1.,0.])
        a=math.radians(20);bad_jaw=np.array([0.,-math.sin(a),math.cos(a)]);bad_hinge=np.array([0.,math.cos(a),math.sin(a)])
        row0=np.array([.1,.2,.3]);staging=dict(row0=row0.tolist(),entrance=(row0-.005*d).tolist(),direction=d.tolist(),opening=[1.,0.,0.])
        calls=[];moves=[];events=[]
        class IO:
            def __init__(self):self.epoch=0;self.tick=0
            def token(self):return self.epoch,self.tick
            def joints(self):return np.zeros(6)
            def solve_staging(self,st):return np.array([.1,0.,.08,0.,0.,0.])
            def move(self,q,closed):moves.append((tuple(q),closed));self.epoch+=1
            def camera(self,q,mode,rec):self.epoch+=1
            def grip(self,opened):self.epoch+=1
            def arm(self,i,step):return True
            def normal(self):pass
            def entrance(self,q):pass
            def checkpoint_hook(self):pass
            def withdrawal(self,q):pass
            def event(self,kind,**v):events.append((kind,v))
            def solve(self,xyz,axis,op):
                calls.append((np.asarray(xyz).copy(),np.asarray(axis).copy(),np.asarray(op).copy()))
                if len(calls)==1:return np.array([.2,0.,.08,0.,0.,0.])
                raise LockedAdvanceFsmBehaviorTests.Sentinel('advance solve reached')
            def sample(self,state,ref=False,closed=True,recovery=False,tag='',prior_mm=None):
                self.tick+=1;tick=self.tick;epoch=self.epoch
                if tag=='loaded_ready':
                    return outer.row('HOLD','in_band',tag,tick,epoch,staging=copy.deepcopy(staging),reference=True)
                if tag=='loaded_entrance':return outer.row('HOLD','in_band',tag,tick,epoch,reference=True)
                if tag=='entrance_work_ref':return outer.work_row(tag,tick,epoch,d,y)
                if tag in ('review_ref','review'):
                    return outer.row('READ','UNCUT',tag,tick,epoch,s_hat_mm=None,interval_mm=None,reference=ref,closed=True,post_bite_mm=None)
                if tag=='work_entrance':return outer.work_row(tag,tick,epoch,bad_jaw,bad_hinge)
                if tag=='closed_alignment':
                    self.assert_prior=prior_mm
                    return outer.work_row(tag,tick,epoch,d,-np.array([1.,0.,0.]),certified=True)
                raise AssertionError('unexpected sample '+tag)
        outer=self;io=IO();io.blade_local=();io.rig=dict(transverse_x=[1.,0.,0.],transverse_y=[0.,1.,0.],axis_home=[0.,0.,1.],rcm_world=[0.,0.,0.])
        with self.assertRaises(LockedAdvanceFsmBehaviorTests.Sentinel):fsm.main(io)
        self.assertEqual(len(calls),2)
        np.testing.assert_allclose(calls[0][1],d,atol=1e-12)
        np.testing.assert_allclose(calls[0][2],[1.,0.,0.],atol=1e-12)
        np.testing.assert_allclose(calls[1][0],[0.,0.,.003],atol=1e-12)
        np.testing.assert_allclose(calls[1][1],d,atol=1e-12)
        np.testing.assert_allclose(calls[1][2],-np.array([1.,0.,0.]),atol=1e-12)
        self.assertEqual(io.assert_prior,0.)


class PrefreezeRegressionTests(unittest.TestCase):
    def test_wake_never_touches_shm_buffer_and_preserves_refs_epoch(self):
        class RaisingShm:
            @property
            def buf(self):raise AssertionError('shared memory buffer read for wake')
            def close(self):self.closed=True
        class Fake:
            def __init__(self):
                self.refs={'WORK':object()};self.last_epoch=9;self.pending={'x':1}
            def wake(self):return {'awake':True}
            def close(self):self.closed=True
        fake=Fake();ref_token=fake.refs['WORK'];shm=RaisingShm();stdin=text_io.StringIO('{"wake":true}\n');stdout=text_io.StringIO()
        oldin,oldout=sys.stdin,sys.stdout
        try:
            sys.stdin=stdin;sys.stdout=stdout
            with mock.patch.object(worker.shared_memory,'SharedMemory',return_value=shm):worker.serve(fake,'sentinel-no-shm')
        finally:sys.stdin=oldin;sys.stdout=oldout
        self.assertIn({'awake':True},[__import__('json').loads(x) for x in stdout.getvalue().splitlines()])
        self.assertIs(fake.refs['WORK'],ref_token);self.assertEqual(fake.last_epoch,9);self.assertEqual(fake.pending,{'x':1})

    def test_complete_postbite_none_is_ignored_and_missing_evidence_can_still_veto(self):
        h=CaptureHarness([dict(action='work',mm=None)],state='WORK',closed=True)
        h.capture('WORK',False,True,False,'post_bite_view')
        self.assertIsNone(h.st.post_bite_mm)
        h=CaptureHarness([dict(action='work',missing_chart=True,mm=4.5)],state='WORK',closed=True)
        h.capture('WORK',False,True,False,'post_bite_view')
        self.assertEqual(h.st.post_bite_mm,4.5)

    def test_direct_lips_conflict_without_anchored_chart_blocks_work_retry(self):
        first=dict(action='work',missing_chart=True,mm=None,direct_lips_mm=1.)
        h=CaptureHarness([first,dict(action='work',mm=1.)],state='WORK',closed=True)
        h.st.review_prior=3.;h.st.review_prior_cut=0
        h.capture('WORK',False,True,False,'work_entrance')
        self.assertEqual(len(h.st.r['frames']),1)
        self.assertTrue(h.st.r['frames'][0]['work_retry_conflict'])
        self.assertEqual(h.st.events,[])

    def test_assist_arm_motion_during_retry_tick_vetoes_before_second_shutter(self):
        h=CaptureHarness([dict(action='work',missing_chart=True,mm=2.5),dict(action='work',mm=2.5)],state='WORK',closed=True)
        def arm_motion():h.w.support_q['psm1']=h.w.support_q['psm1']+1e-5
        def arm_hook():h.w.step_hook=arm_motion
        h.pipe.script[0]['after']=arm_hook
        with self.assertRaises(base_error()):h.capture('WORK',False,True,False,'work_entrance')
        self.assertEqual(len(h.pipe.requests),1)
        self.assertEqual(len(h.st.r['frames']),1)

    def test_certified_claim_without_chart_or_wrong_anchor_rejected_even_when_mm_none(self):
        for row in (dict(tag='closed_alignment',chart_route='certified_prior_state',chart_anchor_mm=3.,mm=None,chart=None),
                    dict(tag='closed_alignment',chart_route='certified_prior_state',chart_anchor_mm=3.1,mm=None,chart={'ok':1})):
            with self.assertRaises(fsm.Stop):fsm.consistent(row,3.)


class V36AdvanceSupportValidationTests(unittest.TestCase):
    def test_advance_amount_nominal_terminal_famine_aim_and_room_caps(self):
        tip=np.array([0.,0.,0.]);d=np.array([0.,0.,1.]);aim=np.array([0.,0.,.01])
        self.assertAlmostEqual(fsm.advance_amount(0.,tip,d,aim,10.),.003)
        self.assertAlmostEqual(fsm.advance_amount(8.,tip,d,aim,10.),.0015)
        self.assertAlmostEqual(fsm.advance_amount(9.4,tip,d,aim,10.),.0001)
        self.assertAlmostEqual(fsm.advance_amount(0.,tip,d,np.array([0.,0.,.001]),10.),.001)
        self.assertAlmostEqual(fsm.advance_amount(0.,tip,d,aim,.002),.00185)
        self.assertLess(fsm.advance_amount(9.4,tip,d,aim,10.),.0002)

    def test_per_bite_zero_delta_passive_but_seeded_active_budgets_enforced(self):
        pol=fsm.SupportPolicy(3);pol.updates=2;pol.travel=.0005
        row=dict(state='HOLD',epoch=3,tick=1,e_out_mm=.05,MAD_out_mm=.05,wall_ms=20.,action='in_band')
        self.assertEqual(pol.consume(row,3,1),('CONFIRM_SECOND_READ',()))
        self.assertTrue(pol.passive_no_pull)
        pol=fsm.SupportPolicy(3);pol.updates=4
        row.update(e_out_mm=.2,action='would_pull')
        self.assertEqual(pol.consume(row,3,1),('HOLD',()))
        pol=fsm.SupportPolicy(3);pol.travel=.00145
        state,steps=pol.consume(dict(row,tick=1),3,1)
        self.assertEqual(state,'RECOVER_TENSION')
        self.assertAlmostEqual(sum(steps),.00005)
        self.assertAlmostEqual(pol.travel,.0015)

    def request(self,state='WORK',tag='work_entrance',closed=True,ref=False,prior=None):
        focal=worker_v2.NATIVE_W/2/math.tan(math.radians(35))
        out=dict(state=state,reference=ref,epoch=0,tick=1,K=[1280.,960.,focal,100.],
            R=np.eye(3).tolist(),t=[0.,0.,0.])
        if state=='WORK':out.update(prior_mm=prior,tag=tag,closed=closed)
        return out

    def test_strict_work_hold_read_request_schema_and_tag_pairs(self):
        self.assertTrue(worker.validate_request(self.request()))
        self.assertTrue(worker.validate_request(self.request(tag='closed_alignment',prior=2.5)))
        self.assertTrue(worker.validate_request(self.request(tag='open_closure_gate',closed=False,prior=0.)))
        self.assertTrue(worker.validate_request(self.request(state='READ')))
        for mutate in (
            lambda r:r.update(tag='missing_raw_work'),
            lambda r:r.update(closed=False),
            lambda r:r.update(reference=True),
            lambda r:r.update(prior_mm=2.5),
            lambda r:r.update(extra=1),
            lambda r:r.pop('tag'),
        ):
            row=self.request();mutate(row);self.assertFalse(worker.validate_request(row))
        row=self.request(tag='closed_alignment');self.assertFalse(worker.validate_request(row))
        row=self.request(tag='closed_alignment',prior=1);self.assertFalse(worker.validate_request(row))
        row=self.request(state='READ');row['tag']='review';self.assertFalse(worker.validate_request(row))
        row=self.request(state='HOLD');row['prior_mm']=None;self.assertFalse(worker.validate_request(row))
        for bad_tag in ([],{},None,1):
            row=self.request(tag=bad_tag)
            self.assertFalse(worker.validate_request(row))

    def test_open_certified_route_never_bypasses_independent_point8_conflict(self):
        row=dict(tag='open_closure_gate',closed=False,valid_rows=[2,4,6,8,10],
            chart_route='certified_uncut_open_extrapolated',chart_anchor_mm=0.,chart={'ok':1},mm=.81)
        with self.assertRaises(fsm.Stop):fsm.consistent(row,0.)
        row['mm']=.79;fsm.consistent(row,0.)
        open_prior=dict(tag='open_closure_gate',closed=False,valid_rows=[0,2,4,6,8,10],
            chart_route='certified_prior_state',chart_anchor_mm=3.,chart={'ok':1},mm=3.79)
        fsm.consistent(open_prior,3.)
        open_prior['mm']=3.81
        with self.assertRaises(fsm.Stop):fsm.consistent(open_prior,3.)
        wrong_context=dict(open_prior,mm=3.,closed=True)
        with self.assertRaises(fsm.Stop):fsm.consistent(wrong_context,3.)
        impossible_rows=dict(open_prior,mm=3.,valid_rows=[4,6,8,10])
        with self.assertRaises(fsm.Stop):fsm.consistent(impossible_rows,3.)


class V36ReviewDowngradeWithdrawalTests(unittest.TestCase):
    def bind(self,h,mm):
        h.st.review_work['mm']=mm

    def emit_review(self,h,got,status,primary,downgraded):
        h.st.event('review',tick=got['tick'],status=status,work_mm=h.st.review_work['mm'],primary_mm=primary,
            post_bite_mm=None,conflict=False,interval_mm=got.get('interval_mm'),reshoot_target_downgraded=downgraded)

    def test_near_target_unknown_no_retry_below_and_none_eligible(self):
        for value,frames in ((8.5,1),(8.49,2),(None,2)):
            h=read_harness([dict(action='UNKNOWN',s_hat_mm=value),dict(action='UNCUT')])
            self.bind(h,value)
            got=h.capture('READ',False,True,False,'review')
            self.assertEqual(len(h.st.r['frames']),frames)
            self.assertEqual(got['attempt_at_pause'],frames)
            self.assertEqual(h.st.r['frames'][0]['decision']['retry_cause'],None)
            if frames==2:self.assertEqual(h.st.r['frames'][1]['decision']['retry_cause'],'read_unknown')
        self.assertFalse(runner.read_retry_band(False,'review',8.5))
        self.assertTrue(runner.read_retry_band(False,'review',8.49))
        self.assertTrue(runner.read_retry_band(False,'review',None))
        self.assertTrue(runner.read_retry_band(True,'review_ref',9.9))

    def test_valid_first_target_is_accepted_and_withdrawal_calls_base(self):
        h=read_harness([dict(action='TARGET_CERT',s_hat_mm=9.,interval_mm=[8.8,9.2])])
        self.bind(h,9.)
        got=h.capture('READ',False,True,False,'review')
        self.assertTrue(fsm.first_shot(got))
        self.emit_review(h,got,'TARGET_CERT',9.,False)
        with mock.patch.object(runner.base.Station,'withdrawal',autospec=True) as withdrawal:
            h.st.withdrawal(h.st.ready)
        withdrawal.assert_called_once_with(h.st,h.st.ready)

    def test_replacement_target_is_downgraded_and_withdrawal_refused(self):
        h=read_harness([dict(action='UNKNOWN',s_hat_mm=None),dict(action='TARGET_CERT',s_hat_mm=9.,interval_mm=[8.8,9.2])])
        self.bind(h,9.)
        got=h.capture('READ',False,True,False,'review')
        self.assertEqual([x['attempt_at_pause'] for x in h.st.r['frames']],[1,2])
        status,downgraded=fsm.review_status(got,False)
        self.assertEqual((status,downgraded),('UNKNOWN',True))
        self.emit_review(h,got,status,9.,downgraded)
        self.assertIsNone(h.st.review_prior)
        with mock.patch.object(runner.base.Station,'withdrawal',autospec=True) as withdrawal:
            with self.assertRaises(base_error()):h.st.withdrawal(h.st.ready)
        withdrawal.assert_not_called()

    def test_timeout_replacement_returning_target_never_permits_withdrawal(self):
        h=read_harness([dict(action='UNCUT',sleep=.21),dict(action='TARGET_CERT',s_hat_mm=9.,interval_mm=[8.8,9.2])])
        got=h.capture('READ',False,True,False,'review')
        self.assertEqual([x['retry_cause'] for x in h.st.r['frames']],[None,'timeout'])
        self.assertEqual(got['raw_action'],'TARGET_CERT')
        status,downgraded=fsm.review_status(got,False)
        self.assertEqual((status,downgraded),('UNKNOWN',True))
        self.emit_review(h,got,status,9.,downgraded)
        with mock.patch.object(runner.base.Station,'withdrawal',autospec=True) as withdrawal:
            with self.assertRaises(base_error()):h.st.withdrawal(h.st.ready)
        withdrawal.assert_not_called()

    def test_missing_or_fake_metadata_cannot_be_first_shot(self):
        row=dict(action='TARGET_CERT')
        self.assertFalse(fsm.first_shot(row))
        self.assertEqual(fsm.review_status(dict(row,attempt_at_pause=1,retry_cause=None),False),('TARGET_CERT',False))
        self.assertEqual(fsm.review_status(dict(row,attempt_at_pause=True,retry_cause=None),False),('UNKNOWN',True))


if __name__=='__main__':
    unittest.main()
