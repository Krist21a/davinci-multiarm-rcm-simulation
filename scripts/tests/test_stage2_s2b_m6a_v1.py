from pathlib import Path
import ast
import importlib
import math
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/learn'))
from s2b_m6a_policy import Policy
import s2b_protocol


KEYS=['epoch','tick','action','e_out_mm','MAD_out_mm','pair','rows','wall_ms','cuda_ms','raw_action']


def optical(action='in_band',e=0.,mad=0.):
    return dict(action=action,e_out_mm=e,MAD_out_mm=mad,pair=[1,22],rows=[4,5,6],ref_mm=[],cur_mm=[])


def native():
    rgb=np.zeros((960,1280,3),np.uint8)
    z=np.full((960,1280),.2,np.float32)
    K=[1280,960,640/math.tan(math.radians(35)),10.]
    return rgb,z,K


class Clock:
    def __init__(self,step_ns):
        self.now=0
        self.step=step_ns
    def __call__(self):
        ans=self.now
        self.now+=self.step
        return ans


def observer_fixture(step_ns=1000000,read_results=None,ref_result=None):
    from s2b_m6a_online_observer import Observer
    calls=[]
    reads=list(read_results if read_results is not None else [optical()])
    def infer(x,k,token):
        calls.append((x.shape,k.copy(),token is None))
        return {'synthetic':True},5.,'token' if token is None else token
    def reference(out,z,k):
        return None,None,out
    def measure(ref,out,z,k):
        return reads.pop(0)
    def decide(ref,cur):
        return ref_result if ref_result is not None else optical()
    return Observer(infer,reference,measure,decide,epoch=3,clock=Clock(step_ns)),calls


class ObserverTests(unittest.TestCase):
    def test_reference_and_read_literal_response_and_native_crop(self):
        obs,calls=observer_fixture()
        rgb,z,K=native()
        ref=obs.set_reference(rgb,z,K,3,1)
        self.assertEqual(list(ref),KEYS)
        self.assertEqual(ref['action'],'in_band')
        self.assertEqual(ref['raw_action'],'in_band')
        self.assertEqual(calls[0][0],(4,512,512))
        np.testing.assert_array_equal(calls[0][1],np.array([K[2],K[2],255.5,255.5],dtype=np.float32))
        ans=obs.read(rgb,z,K,3,2)
        self.assertEqual(list(ans),KEYS)
        self.assertEqual(ans['epoch'],3)
        self.assertEqual(ans['tick'],2)
        self.assertEqual(ans['cuda_ms'],5.)
        self.assertFalse(calls[1][2])

    def test_stale_repeated_tick_and_second_reference_fail_closed(self):
        obs,calls=observer_fixture()
        rgb,z,K=native()
        self.assertEqual(obs.set_reference(rgb,z,K,3,1)['action'],'in_band')
        stale=obs.read(rgb,z,K,3,1)
        self.assertEqual(stale['action'],'stale')
        self.assertIsNone(stale['cuda_ms'])
        again=obs.set_reference(rgb,z,K,3,2)
        self.assertEqual(again['action'],'stale')
        self.assertEqual(len(calls),1)

    def test_wrong_epoch_is_stale_before_any_inference(self):
        obs,calls=observer_fixture()
        rgb,z,K=native()
        ans=obs.set_reference(rgb,z,K,4,1)
        self.assertEqual(ans['action'],'stale')
        self.assertIsNone(ans['cuda_ms'])
        self.assertEqual(calls,[])

    def test_slow_stale_without_network_is_timeout_with_measured_wall_and_no_cuda(self):
        obs,calls=observer_fixture(step_ns=201000000)
        rgb,z,K=native()
        ans=obs.set_reference(rgb,z,K,4,1)
        self.assertEqual(ans['action'],'timeout')
        self.assertEqual(ans['raw_action'],'stale')
        self.assertGreater(ans['wall_ms'],200)
        self.assertIsNone(ans['cuda_ms'])
        self.assertEqual(calls,[])

    def test_timeout_vetoes_reference_and_never_latches_it(self):
        obs,calls=observer_fixture(step_ns=201000000)
        rgb,z,K=native()
        ans=obs.set_reference(rgb,z,K,3,1)
        self.assertEqual(ans['raw_action'],'in_band')
        self.assertEqual(ans['action'],'timeout')
        self.assertGreater(ans['wall_ms'],200)
        retry=obs.set_reference(rgb,z,K,3,2)
        self.assertEqual(retry['action'],'timeout')
        self.assertEqual(retry['raw_action'],'stale')
        later=obs.read(rgb,z,K,3,3)
        self.assertEqual(later['action'],'timeout')
        self.assertEqual(later['raw_action'],'stale')

    def test_bad_native_shape_type_or_optics_is_missing_before_network(self):
        obs,calls=observer_fixture()
        rgb,z,K=native()
        bad=obs.set_reference(rgb.astype(np.float32),z,K,3,1)
        self.assertEqual(bad['action'],'missing')
        obs,calls=observer_fixture()
        bad=obs.set_reference(rgb,z,[1280,960,K[2]+1,10.],3,1)
        self.assertEqual(bad['action'],'missing')
        self.assertIsNone(bad['cuda_ms'])
        self.assertEqual(calls,[])

    def test_unexpected_inference_failure_is_not_optical_missing_or_zero_timed(self):
        from s2b_m6a_online_observer import Observer
        def infer(x,k,token):
            raise RuntimeError('synthetic runtime failure')
        obs=Observer(infer,lambda out,z,k:(None,None,out),lambda *args:optical(),lambda a,b:optical(),epoch=3,clock=Clock(1000000))
        rgb,z,K=native()
        ans=obs.set_reference(rgb,z,K,3,1)
        self.assertEqual(ans['action'],'inference_error')
        self.assertEqual(ans['raw_action'],'inference_error')
        self.assertGreater(ans['wall_ms'],0)
        self.assertIsNone(ans['cuda_ms'])

    def test_import_isolation_from_simulator_truth_training_waist_and_scene(self):
        before=set(sys.modules)
        mod=importlib.import_module('s2b_m6a_online_observer')
        new=set(sys.modules)-before
        denied=('coppeliasim','sim.sim','truth','acquisition','training','waist','zerorpc','zmq','b0remoteapi')
        self.assertEqual([m for m in new if any(s in m for s in denied)],[])
        source=Path(mod.__file__).read_text(encoding='ascii')
        tree=ast.parse(source)
        imports=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):imports += [a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom):imports.append(node.module or '')
        self.assertEqual([m for m in imports if any(s in m for s in denied)],[])
        self.assertNotIn('torch',mod.__dict__)
        self.assertIn('pinned checkpoint is read-only',source)
        self.assertIn('os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT|os.O_APPEND',source)


def row(action,e,mad,wall=50.,epoch=3,tick=1):
    return dict(epoch=epoch,tick=tick,action=action,e_out_mm=e,MAD_out_mm=mad,pair=[1,22],rows=[4,5,6],
                wall_ms=wall,cuda_ms=5.,raw_action=action)


class PolicyTests(unittest.TestCase):
    def test_double_fresh_confirmations_complete_and_stop_further_actions(self):
        p=Policy(3)
        self.assertEqual(p.consume(row('in_band',0.,0.,tick=1),3,1),('CONFIRM_SECOND_READ',()))
        self.assertEqual(p.consume(row('in_band',.01,.01,tick=2),3,2),('COMPLETE',()))
        self.assertEqual(p.consecutive,2)
        self.assertTrue(p.stopped)
        self.assertEqual(p.consume(row('in_band',0.,0.,tick=3),3,3),('HOLD',()))

    def test_observer_flat_rows_integrate_directly_for_two_fresh_in_band_reads(self):
        obs,calls=observer_fixture(read_results=[optical(),optical(),optical()])
        rgb,z,K=native()
        self.assertEqual(obs.set_reference(rgb,z,K,3,1)['action'],'in_band')
        p=Policy(3)
        first=obs.read(rgb,z,K,3,2)
        self.assertEqual(type(first),dict)
        self.assertEqual(p.consume(first,3,2),('CONFIRM_SECOND_READ',()))
        second=obs.read(rgb,z,K,3,3)
        self.assertEqual(type(second),dict)
        self.assertEqual(p.consume(second,3,3),('COMPLETE',()))
        third=obs.read(rgb,z,K,3,4)
        self.assertEqual(p.consume(third,3,4),('HOLD',()))

    def test_wrong_epoch_or_current_tick_latch_stopped(self):
        for args in ((row('in_band',0.,0.,epoch=4,tick=1),3,1),(row('in_band',0.,0.,tick=1),3,2),(object(),3,1)):
            p=Policy(3)
            self.assertEqual(p.consume(*args),('HOLD',()))
            self.assertTrue(p.stopped)
            self.assertEqual(p.consume(row('in_band',0.,0.,tick=3),3,3),('HOLD',()))

    def test_repeated_or_stale_tick_latches_stopped(self):
        p=Policy(3)
        self.assertEqual(p.consume(row('in_band',0.,0.,tick=2),3,2),('CONFIRM_SECOND_READ',()))
        self.assertEqual(p.consume(row('in_band',0.,0.,tick=2),3,2),('HOLD',()))
        self.assertTrue(p.stopped)
        q=Policy(3)
        q.consume(row('in_band',0.,0.,tick=2),3,2)
        self.assertEqual(q.consume(row('in_band',0.,0.,tick=1),3,1),('HOLD',()))
        self.assertTrue(q.stopped)

    def test_negative_dispersion_missing_timeout_and_gate_mismatch_never_move(self):
        cases=(
            row('overstretch_veto',-.2,0.,tick=1),
            row('dispersion',0.,.16,tick=1),
            row('missing',None,None,tick=1),
            row('timeout',0.,0.,tick=1),
            row('in_band',.2,0.,tick=1),
            row('in_band',0.,0.,wall=201.,tick=1),
        )
        for bad in cases:
            with self.subTest(action=bad['action']):
                p=Policy(3)
                self.assertEqual(p.consume(bad,3,1),('HOLD',()))
                self.assertTrue(p.stopped)
                self.assertEqual(p.updates,0)
                self.assertEqual(p.travel,0.)

    def test_microstep_step_update_and_total_travel_limits_fail_when_exhausted(self):
        p=Policy(3)
        state,steps=p.consume(row('would_pull',.25,0.,tick=1),3,1)
        self.assertEqual(state,'RECOVER_TENSION')
        self.assertEqual(len(steps),3)
        self.assertTrue(all(0<s<=.00015+1e-15 for s in steps))
        self.assertAlmostEqual(sum(steps),.000375,places=15)
        state,steps=p.consume(row('would_pull',10.,0.,tick=2),3,2)
        self.assertEqual(len(steps),4)
        self.assertAlmostEqual(sum(steps),.0006,places=15)
        state,steps=p.consume(row('would_pull',10.,0.,tick=3),3,3)
        self.assertAlmostEqual(sum(steps),.000525,places=15)
        self.assertAlmostEqual(p.travel,.0015,places=15)
        self.assertEqual(p.consume(row('would_pull',10.,0.,tick=4),3,4),('HOLD',()))
        self.assertTrue(p.stopped)
        q=Policy(3)
        for tick in range(1,5):
            state,steps=q.consume(row('would_pull',.13,0.,tick=tick),3,tick)
            self.assertEqual(state,'RECOVER_TENSION')
        self.assertEqual(q.updates,4)
        self.assertEqual(q.consume(row('would_pull',.13,0.,tick=5),3,5),('HOLD',()))
        self.assertTrue(q.stopped)

    def test_actuator_refusal_latches_stopped(self):
        p=Policy(3)
        state,steps=p.consume(row('would_pull',.2,0.,tick=1),3,1)
        self.assertEqual(state,'RECOVER_TENSION')
        p.refuse()
        self.assertTrue(p.stopped)
        self.assertEqual(p.consume(row('in_band',0.,0.,tick=2),3,2),('HOLD',()))


class ProtocolGuardTests(unittest.TestCase):
    def test_live_boundary_locked_holdout_open_and_list_without_traversal(self):
        g=s2b_protocol.Boundary('live')
        for split in ('H1_holdout','H2_confirm'):
            path=str(s2b_protocol.ROOT/split/'mock')
            with self.assertRaises(PermissionError):g('open',(path,'rb',0))
            with self.assertRaises(PermissionError):g('os.listdir',(path,))


if __name__=='__main__':
    unittest.main()
