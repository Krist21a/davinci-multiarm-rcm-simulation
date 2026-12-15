"""Verify rotation direction, independent alignment and the boundaries of a closed WORK replay."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_entry_offset as entry
from phase4_entry_offset import correction,fixture,projection,reach


class OpticalEntry(unittest.TestCase):
    def setUp(self):
        self.config = reach.constants()
        self.q = np.array([2.,-1.6,.012,-.12,-.25,.035])
        self.pose = self.config[0].pose(self.q)
        self.world = projection.aligned_basis(self.config[0],self.pose)
        self.R = fixture.rotate(np.array([0.,0.,1.]),-31.)@fixture.rotate(np.array([0.,1.,0.]),19.)

    def observation(self,frame,rotation):
        camera = frame@rotation
        tip = np.array([.002,.001,.13])
        delta = np.array([-.00025,.007,.00020])@camera
        obs = dict(bound=True,mode='measured',jaw='closed',digest='current',tip_m=tip,
                   chart=dict(axes=camera,tip_m=tip),
                   landmark=dict(prefix=0,displacement_m=delta,point_m=tip+delta,cross_checked=False))
        return dict(bound=True,late=False,agreement=False,ms=12.,reader_ms=10.,observation=obs)

    def test_camera_to_robot_fit_on_multiple_aligned_frames(self):
        frames = [self.world@fixture.rotate(self.world[1],k) for k in range(16)]
        samples = [(frame,frame@self.R) for frame in frames]
        np.testing.assert_allclose(correction.fit_rotation(samples),self.R,atol=1.e-12)
        with self.assertRaisesRegex(ValueError,'incomplete'):
            correction.fit_rotation(samples[:-1])
        samples[0] = (frames[0],-frames[0])
        with self.assertRaises(ValueError):
            correction.fit_rotation(samples)
        samples[0] = (frames[0],frames[0]@fixture.rotate(self.world[0],90.)@self.R)
        with self.assertRaisesRegex(ValueError,'inconsistent'):
            correction.fit_rotation(samples)

    def test_orientation_and_position_recovered_for_both_tilts(self):
        for axis in [self.world[2],self.world[0]]:
            for angle in (-1.,1.):
                frame = self.world@fixture.rotate(axis,angle)
                call = self.observation(frame,self.R)
                estimate = correction.solve(*self.config,self.q,call,self.R)
                self.assertTrue(estimate['ok'])
                np.testing.assert_allclose(estimate['request_mm'],[-.25,4.,.20]@frame,atol=1.e-10)
                pose = self.config[0].pose(np.array(estimate['q']))
                target = self.pose[:,3]+np.array([-.00025,.004,.0002])@frame
                self.assertLess(np.linalg.norm(pose[:,3]-target),1.e-6)
                live = projection.aligned_basis(self.config[0],pose)
                self.assertLess(max(reach.angle(x,y) for x,y in zip(live,frame,strict=True)),.01)
                prior = projection.project(*self.config,self.q,projection.visible(call))
                old = projection.aligned_basis(self.config[0],self.config[0].pose(np.array(prior['q'])))
                self.assertGreater(max(reach.angle(x,y) for x,y in zip(old,frame,strict=True)),.95)

    def test_equivalent_observation_in_a_different_camera_frame(self):
        a = correction.solve(*self.config,self.q,self.observation(self.world,self.R),self.R)
        b = correction.solve(*self.config,self.q,self.observation(self.world,np.eye(3)),np.eye(3))
        np.testing.assert_allclose(a['q'],b['q'],atol=1.e-10,rtol=0.)

    def test_do_not_solve_for_wrong_or_missing_entry(self):
        good = self.observation(self.world,self.R)
        late = dict(good,ms=200.001)
        stale = dict(good,agreement=True)
        shifted = deepcopy(good)
        shifted['observation']['landmark']['prefix'] = 3
        bad = deepcopy(good)
        bad['observation']['chart']['axes'][0,2] = np.nan
        with patch.object(projection.tool_pose,'solve') as ik:
            for case in [late,stale,shifted,bad]:
                with self.assertRaises(ValueError):
                    correction.solve(*self.config,self.q,case,self.R)
            ik.assert_not_called()

    def test_mechanical_displacement_is_checked_in_three_dimensions(self):
        for setting in fixture.POSES.values():
            shift,rotation = fixture.perturb(*self.world[:2],setting)
            actual = np.column_stack([rotation@self.pose[:,:3],self.pose[:,3]+shift])
            self.assertTrue(entry.physical(self.pose,actual,self.world,setting)['ok'])
            actual[:,3] += .000021*self.world[1]
            self.assertFalse(entry.physical(self.pose,actual,self.world,setting)['ok'])
            actual[:,3] -= .000021*self.world[1]
            actual[:,:3] = fixture.rotate(self.world[1],.051)@actual[:,:3]
            self.assertFalse(entry.physical(self.pose,actual,self.world,setting)['ok'])

    def test_timeout_cannot_pass_on_a_valid_pixel_result(self):
        class Reader:
            def reset(self):
                pass

            def read(self,inputs):
                return dict(result=dict(bound=True),ms=171.,late=False)
        with patch.object(entry,'perf_counter_ns',side_effect=[0,200000001]), \
                patch.object(entry.seq.optics.packet,'packet',return_value=()):
            result = entry.expose(Reader(),())
        self.assertEqual(result['issue'],'late')
        self.assertNotIn('call',result)

    def test_integrity_check_handles_the_native_inverted_row_view(self):
        rgb = np.arange(36,dtype=np.uint8).reshape(3,4,3)
        z = np.arange(12,dtype=np.float32).reshape(3,4)
        inputs = (rgb[::-1],z,z>0.)
        packed = (rgb[::-1].copy(),z,z>0.)
        self.assertFalse(inputs[0].flags.c_contiguous)
        self.assertEqual(entry.pixel_digest(inputs),entry.seq.optics.work.bridge.optics.fingerprint(packed))
        self.assertNotEqual(entry.pixel_digest(inputs),entry.pixel_digest((rgb,z,z>0.)))

    def test_interrupted_slot_never_invokes_reader_or_fetches_pixel_data(self):
        plan = dict(interruption=entry.read(entry.RECOVERY))
        with patch.object(entry.seq,'frame') as load,patch.object(entry,'expose') as read:
            for key in fixture.KEYS:
                rec = entry.first_read(plan,None,None,'view_0',key,None)
                self.assertEqual(rec,dict(issue='interrupted_slot',ms=None))
            load.assert_not_called()
            read.assert_not_called()


if __name__=='__main__':
    unittest.main()
