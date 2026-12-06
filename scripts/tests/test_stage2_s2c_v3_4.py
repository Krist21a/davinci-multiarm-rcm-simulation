import copy
import inspect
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

import run_stage2_s2c_closed_loop_v3_4 as runner
import s2c_online_perception_v2 as worker_v2
import s2c_online_perception_v3_4 as worker
import s2c_optical_fsm_v3_4 as fsm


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

    def test_observe_hold_is_cloned_with_v34_staging_and_no_protocol_import(self):
        method=worker.OpticalWorker.observe_hold
        self.assertIsNot(method,worker_v2.OpticalWorker.observe_hold)
        self.assertIs(method.__globals__['staging_from_xyz'],worker.staging_from_xyz)
        self.assertIsNot(method.__globals__['staging_from_xyz'],worker_v2.staging_from_xyz)
        self.assertTrue(issubclass(worker.OpticalWorker,worker_v2.OpticalWorker))
        source=(ROOT/'scripts/learn/s2c_online_perception_v3_4.py').read_text(encoding='ascii')
        self.assertNotIn('s2c_protocol_v3_4',source)
        self.assertIn('v2.serve(worker,argv[1])',source)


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
        source=(ROOT/'scripts/task/s2c_optical_fsm_v3_4.py').read_text(encoding='ascii')
        self.assertIn("tag='closed_alignment',prior_mm=float(review_mm)",source)
        self.assertIn("tag='open_closure_gate',prior_mm=float(review_mm)",source)
        self.assertIn('float((aim-tip)@d),room-.00015)',source)
        self.assertIn('q=io.solve(tip+amount*d,d,op)',source)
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
    def stationary(self):return self.still
    def guard(self,recovering=False):pass
    def offset(self,n):pass


class FakeWorld:
    def __init__(self,q):
        self.q=np.asarray(q,dtype=float).copy();self.ticks=20;self.view='view';self.cutter='psm2'
        self.R=np.eye(3);self.t=np.array([.01,.02,.03])
    def camera(self):return self.R.copy(),self.t.copy()
    def target_of(self,view):return np.asarray(runner.REVIEW if self.mode=='READ' else runner.WORK,dtype=float)
    def _tool_q(self,cutter):return self.q.copy(),{'jaw':0.}
    def steps(self,n):self.ticks+=n


class FakePipe:
    def __init__(self,script):
        self.script=list(script);self.requests=[];self.commits=[]
        self.image=np.zeros((960,1280,3),dtype=np.uint8);self.depth=np.zeros((960,1280),dtype=np.float32)
    def request(self,obj):
        if 'commit' in obj:
            self.commits.append(obj['commit'])
            return dict(committed=obj['commit'])
        self.requests.append(copy.deepcopy(obj))
        spec=self.script.pop(0)
        if spec.get('sleep'):
            time.sleep(spec['sleep'])
        action=spec.get('action','UNKNOWN')
        out=dict(state=obj['state'],epoch=obj['epoch'],tick=obj['tick'],action=action,raw_action=action,
            wall_ms=spec.get('observer_ms',10.),s_hat_mm=spec.get('s_hat_mm'),interval_mm=spec.get('interval_mm'))
        if action=='work':
            out.update(chart={'direction':[0.,0.,1.],'opening':[1.,0.,0.],'front':[0.,0.,0.],'aim':[0.,0.,.01],'limit':[0.,0.,.02]},
                tool={'tip':[0.,0.,0.],'jaw':[0.,0.,1.],'hinge':[1.,0.,0.]},view={'center':[0.,0.]},mm=spec.get('mm'),uncut=spec.get('uncut',False))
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
        script=[dict(action='work',mm=2.5)]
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
        self.assertIs(runner.Station.grip,runner.base.Station.grip)


class RunnerBindingSourceTests(unittest.TestCase):
    def test_runtime_binding_pipe_and_inplane_events(self):
        source=(ROOT/'scripts/task/run_stage2_s2c_closed_loop_v3_4.py').read_text(encoding='ascii')
        self.assertIn('s2c_online_perception_v3_4.py',source)
        self.assertIn('episode=c.monitored(c.bind(base.episode,c=c,Station=Station,Pipe=Pipe,run_optical=optical_fsm.main,Stop=optical_fsm.Stop))',source)
        self.assertIn("self.event('inplane_solve',staging=False,elevation_deg=ans['elevation_deg'],reserve_deg=ans['reserve_deg'])",source)
        self.assertIn("self.event('inplane_solve',staging=True,elevation_deg=ans['elevation_deg'],reserve_deg=ans['reserve_deg'])",source)
        self.assertIn('axis_col=2,yaw_col=0',source)
        self.assertIs(runner.Stop,fsm.Stop)


if __name__=='__main__':
    unittest.main()
