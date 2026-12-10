"""Stateless work vision and the flat policy's command-order safety tests."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SCRIPTS/'task'),str(SCRIPTS/'vision')]
import m5_v3_controller as v3
from m5_v3_perception import WorkChart, work


def raster(prefix):
    rgb = np.zeros((160,120,3),np.uint8)
    depth = np.full(rgb.shape[:2],.22)
    for j in range(13):
        y = slice(20+7*j,27+7*j)
        red,lo = 32+48*(j%4),35+46*(j//4)
        rgb[y,42:54],rgb[y,66:78] = (red,235,lo),(red,lo,235)
        depth[y,42:54],depth[y,66:78] = .13,.13
        if j>=prefix:
            rgb[y,54:60],rgb[y,60:66] = (248,24+14*j,147),(248,24+14*j,205)
            depth[y,54:66]=.13
    return rgb,depth


class WorkVisionTests(unittest.TestCase):
    def read(self, rgb, depth, virgin=False):
        return work(rgb,depth,focal=640./np.tan(np.deg2rad(35.)),far=.3,sigma=0.,
                    virgin=virgin,goal_mm=9)

    def test_measured_two_rows_not_last_pixel_bin(self):
        uncut = self.read(*raster(0),virgin=True)
        opened = self.read(*raster(2))
        self.assertIsNotNone(uncut)
        self.assertIsNotNone(opened)
        self.assertEqual((uncut.prefix_mm,opened.prefix_mm),(0,2))
        self.assertAlmostEqual(opened.front[0],0.,places=8)
        np.testing.assert_allclose(opened.direction,[0,-1,0],atol=1e-8)
        self.assertAlmostEqual(float((opened.limit-opened.aim)@opened.direction),.000996,places=6)

    def test_occlusion_never_moves_or_leaves_a_remembered_front(self):
        rgb,z = raster(2)
        usable = self.read(rgb,z)
        self.assertIsNotNone(usable)
        for x in (55,63):
            corrupt = z.copy()
            corrupt[22:28,x] = .12
            self.assertIsNone(self.read(rgb,corrupt))
        rgb[34:41,66:78] = 0
        self.assertIsNone(self.read(rgb,z))

    def test_one_sided_face_is_not_an_open_row(self):
        rgb,z = raster(2)
        rgb[25:27,54:58] = (248,24,147)
        z[25:27,54:58] = .13
        self.assertIsNone(self.read(rgb,z))


class Port:
    def __init__(self):
        self.pos = np.array([0.,0.,.020,0.,0.,0.])
        self.initial = self.pos.copy()
        self.tick,self.prefix,self.jaws = 0,0,True
        self.stale_after_open = False
        self.log = []
        self.reviews = [{'verdict':'BELOW','prefix_mm':6},{'verdict':'TARGET','prefix_mm':9}]

    def closed(self):
        return self.jaws

    def safe(self):
        return True

    def ready(self):
        return bool(np.array_equal(self.initial,self.pos))

    def q(self):
        return self.pos.copy()

    def kinematics(self):
        return None,np.full(6,-1.),np.ones(6)

    def capture(self, review):
        self.log.append('review' if review else 'work')
        if not (self.stale_after_open and not self.jaws):
            self.tick += 1
        return v3.RGBD(self.tick,None,None,1200.,.3,np.eye(3),np.zeros(3),
                       np.array([0.,0.,self.pos[2]]),np.array([0.,0.,1.]),np.array([1.,0.,0.]))

    def blade_geometry(self):
        tcp = np.c_[np.eye(3),[0.,0.,self.pos[2]]]
        pivot = tcp[:,3]-np.array([0.,0.,.002])
        return tcp,[(pivot,np.array([1.,0.,0.]))]*2

    def move(self, q):
        self.log.append('move_closed' if self.jaws else 'move_open')
        self.pos = q.copy()
        return True

    def set_open(self):
        self.log.append('open')
        self.jaws = False
        return True

    def cut(self):
        self.log.append('cut')
        self.jaws = True
        return True

    def review(self, *_a, **_kw):
        r = self.reviews.pop(0)
        self.prefix = r['prefix_mm']
        return r

    def work(self, *_a, **_kw):
        return WorkChart(self.prefix,np.array([0.,0.,.022+self.prefix*.001]),
                         np.array([0.,0.,1.]),np.array([1.,0.,0.]),
                         np.array([0.,0.,.031]),np.array([0.,0.,.032]))

    def solve(self, _fk, q, _lim, point, *_axes, **_cols):
        self.log.append('solve')
        q[2] = point[2]
        return dict(q=q,converged=True)

    def hold(self):
        self.log.append('hold')

    def camera(self, _target):
        self.log.append('camera')
        return True


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.port = Port()
        for module,key,method in ((v3.perception,'work',self.port.work),
                                  (v3.perception,'review',self.port.review),
                                  (v3.ik,'solve',self.port.solve)):
            self.enterContext(patch.object(module,key,side_effect=method))
        self.world = v3.World(self.port,9)
        self.fsm = v3.FSM(self.world)

    def test_failed_advance_ik_never_opens(self):
        self.assertEqual(self.fsm.step(),'ALIGN')
        v3.ik.solve.side_effect = lambda *_a,**_kw:dict(converged=False)
        self.assertEqual(self.fsm.step(),'FAILED')
        self.assertIn('bounded pose solve refused',self.fsm.reason)
        self.assertNotIn('open',self.port.log)
        self.assertTrue(self.port.closed())

    def test_stale_post_advance_frame_never_closes(self):
        self.assertEqual(self.fsm.step(),'ALIGN')
        self.port.stale_after_open = True
        self.assertEqual(self.fsm.step(),'FAILED')
        self.assertIn('stale',self.fsm.reason)
        self.assertIn('open',self.port.log)
        self.assertNotIn('cut',self.port.log)
        self.assertEqual(self.port.log[-1],'hold')

    def test_post_advance_sweep_refusal_never_closes(self):
        self.assertEqual(self.fsm.step(),'ALIGN')
        raw = self.port.blade_geometry

        def blade():
            tcp,pivots = raw()
            if not self.port.closed():
                pivots = [(p+np.array([0.,0.,.020]),a) for p,a in pivots]
            return tcp,pivots

        with patch.object(self.port,'blade_geometry',side_effect=blade):
            self.assertEqual(self.fsm.step(),'FAILED')
        self.assertIn('sweep envelope refused',self.fsm.reason)
        self.assertIn('open',self.port.log)
        self.assertNotIn('cut',self.port.log)

    def test_budget_refuses_fourth_camera_attempt(self):
        for _ in range(3):
            self.world.look((3.,0.,.08))
        with self.assertRaises(v3.Refused):
            self.world.look((3.,0.,.08))
        self.assertEqual(self.world.camera_count,3)
        self.assertEqual(self.port.log.count('camera'),3)

    def test_unknown_after_one_cut_never_reaches_ready(self):
        self.port.reviews = [{'verdict':'UNKNOWN','prefix_mm':None}]
        self.assertEqual([self.fsm.step() for _ in range(3)],['ALIGN','REVIEW','FAILED'])
        self.assertEqual(self.port.log.count('cut'),1)
        self.assertTrue(self.port.closed())
        self.assertFalse(self.port.ready())

    def test_repeated_known_review_cannot_authorize_another_bite(self):
        self.port.reviews = [{'verdict':'BELOW','prefix_mm':6}]*2
        for _ in range(5):
            self.assertNotEqual(self.fsm.step(),'FAILED')
        self.assertEqual(self.fsm.step(),'FAILED')
        self.assertIn('no fresh growing',self.fsm.reason)
        self.assertEqual(self.fsm.step(),'FAILED')
        self.assertEqual(self.port.log.count('cut'),2)

    def test_growing_target_is_required_for_verified_ready(self):
        for _ in range(5):
            self.assertNotEqual(self.fsm.step(),'DONE')
            self.assertFalse(self.port.ready())
        self.assertEqual(self.fsm.step(),'DONE')
        self.assertTrue(self.port.closed())
        self.assertTrue(self.port.ready())
        self.assertEqual(self.port.log.count('cut'),2)


if __name__=='__main__':
    unittest.main()
