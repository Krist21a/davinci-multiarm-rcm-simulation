"""Sparse work geometry, near-endpoint continuation, and fixed review backoff."""
import unittest
from unittest.mock import patch

import numpy as np

from test_m5_v3_controller import Port, raster
import m5_v3_controller_v2 as v3
from m5_v3_perception_v2 import WorkChart, work
from m5_v3_rigid_fk import CutterFK


def read(rgb,depth,n,goal):
    return work(rgb,depth,focal=640/np.tan(np.deg2rad(35)),far=.3,sigma=0.,
                prefix_mm=n,goal_mm=goal)


class SparseVisionTests(unittest.TestCase):
    def test_blade_occluded_entrance_does_not_poison_ahead_stations(self):
        rgb,z = raster(2)
        direct = read(rgb,z,2,9)
        rgb[20:40,40:78]=0
        z[20:40,40:78]=.12
        with patch.object(v3.perception,'review',side_effect=AssertionError('not a work input')):
            covered = read(rgb,z,2,9)
        self.assertIsNotNone(covered)
        np.testing.assert_allclose(covered.front,direct.front,atol=.00015)
        np.testing.assert_allclose(covered.limit,direct.limit,atol=.000001)

    def test_only_ahead_and_goal_rows_must_be_visible(self):
        rgb,z = raster(2)
        rgb[20+7*5:20+7*7]=0
        self.assertIsNotNone(read(rgb,z,2,9))
        rgb[20+7*10:20+7*11,66:78]=0
        self.assertIsNone(read(rgb,z,2,9))

    def test_from_nine_sweep_limit_is_goal_ten(self):
        rgb,z = raster(9)
        self.assertIsNone(read(rgb,z,9,9))
        g = read(rgb,z,9,10)
        self.assertIsNotNone(g)
        self.assertEqual(g.prefix_mm,9)
        np.testing.assert_allclose(g.limit,g.aim)


class ExactTenPort(Port):
    def __init__(self):
        super().__init__()
        self.pos[2]=.018
        self.initial = self.pos.copy()
        self.reviews = [
            {'verdict':'TARGET' if n>=9 else 'BELOW','prefix_mm':n}
            for n in (3,5,7,9,10)
        ]
        self.at_exposure = []
        self.open_moves = []

    def limits(self):
        return np.full(6,-1.),np.ones(6)

    def capture(self, review):
        f = super().capture(review)
        if review:
            self.at_exposure.append((self.pos[2],self.closed(),self.ready()))
        return v3.RGBD(**vars(f))

    def move(self,q):
        if not self.closed():
            self.open_moves.append(q[2]-self.pos[2])
        return super().move(q)

    def work(self,*_a,prefix_mm,**_kw):
        if prefix_mm!=self.prefix:
            raise AssertionError('work prefix must be from accepted review only')
        a = np.array([0.,0.,.032])
        return WorkChart(prefix_mm,np.array([0.,0.,.022+prefix_mm*.001]),
                         np.array([0.,0.,1.]),np.array([1.,0.,0.]),a,a)


class ExactTenTests(unittest.TestCase):
    def test_all_five_reviews_at_entry_clear_and_nine_allows_only_one_mm(self):
        port = ExactTenPort()
        model = CutterFK(np.zeros(3),np.eye(3),0.,0.,np.eye(4),np.eye(3),
                         np.zeros(3),np.array([0.,0.,-.002]))
        with (patch.object(CutterFK,'pose',autospec=True,
                           side_effect=lambda _self,q: np.c_[np.eye(3),[0.,0.,q[2]]]),
              patch.object(v3.ik,'solve',side_effect=port.solve),
              patch.object(v3.perception,'work',side_effect=port.work),
              patch.object(v3.perception,'review',side_effect=port.review),
              patch.object(port,'blade_geometry',side_effect=AssertionError('no simulator TCP callback'))):
            fsm = v3.FSM(v3.World(port,10,model))
            for _ in range(24):
                if fsm.step() in ('DONE','FAILED'):
                    break
        self.assertEqual(fsm.state,'DONE',fsm.reason)
        self.assertEqual(fsm.bites,5)
        self.assertEqual(len(port.at_exposure),5)
        for position,closed,ready in port.at_exposure:
            self.assertAlmostEqual(position,.019)
            self.assertTrue(closed)
            self.assertFalse(ready)
        self.assertAlmostEqual(port.open_moves[-1],.001)
        self.assertTrue(port.ready())


if __name__=='__main__':
    unittest.main()
