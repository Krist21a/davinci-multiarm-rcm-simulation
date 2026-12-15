"""Regression of the aligned-tool assumption and the measured staging failure."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_optical_reach_replay as reach
import phase4_optical_reach_drift as drift
from phase4_optical_reach_replay import projection, read, sha, HOME


class OpticalProjection(unittest.TestCase):
    def setUp(self):
        self.model,self.limits,self.plan = reach.constants()
        self.q = np.array([2.,-1.6,.012,-.12,-.25,.035])
        self.call = dict(bound=True,late=False,reader_ms=1.,ms=2.,agreement=True,observation=dict(
            bound=True,mode='measured',jaw='closed',digest='current',tip_m=[0.,0.,.13],
            chart=dict(axes=np.eye(3),tip_m=[0.,0.,.13]),
            landmark=dict(prefix=5,displacement_m=[0.,.002,.0],point_m=[0.,.002,.13],cross_checked=False)))

    def solve(self,advance,vec):
        return projection.project(self.model,self.limits,self.plan,self.q,(5,advance,vec))

    def test_tool_frame_inverts_original_fixture_convention(self):
        pose = self.model.pose(self.q)
        u,v,_ = projection.aligned_basis(self.model,pose)
        pivot = self.model.blade_local()[0][0]
        a = np.arctan2(pivot[0],-pivot[2])
        np.testing.assert_allclose(-np.cos(a)*u-np.sin(a)*v,pose[:,0],atol=1.e-10)
        np.testing.assert_allclose(np.cos(a)*v-np.sin(a)*u,pose[:,2],atol=1.e-10)

    def test_optical_relative_measurement_needs_no_world_pose(self):
        value = projection.visible(self.call)
        self.assertEqual(value[:2],(5,True))
        np.testing.assert_allclose(value[2],[0.,2.,0.])
        changed = deepcopy(self.call)
        obs = changed['observation']
        r = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        t = np.array([.003,.01,.001])
        obs['tip_m'] = obs['chart']['tip_m'] = r@obs['tip_m']+t
        obs['chart']['axes'] = r.T
        mark = obs['landmark']
        mark.update(point_m=r@mark['point_m']+t,displacement_m=r@mark['displacement_m'])
        np.testing.assert_allclose(value[2],projection.visible(changed)[2])

    def test_bounds_account_for_solver_tolerance_without_extending_short_advances(self):
        long = self.solve(True,[.03,2.002,.01])
        self.assertTrue(long['ok'] and long['limited'])
        self.assertAlmostEqual(np.linalg.norm(long['delta_mm']),1.999)
        self.assertLessEqual(long['travel_mm'],2.)
        self.assertTrue(np.allclose(np.cross(long['delta_mm'],[.03,2.002,.01]),0.))
        short = self.solve(True,[.01,1.95,-.02])
        self.assertTrue(short['ok'])
        self.assertFalse(short['limited'])
        self.assertEqual(short['delta_mm'],[.01,1.95,-.02])
        stage = self.solve(False,[.01,10.,.07])
        self.assertEqual(stage['delta_mm'],[.01,8.,.07])

    def test_missing_or_malformed_views_cannot_determine_a_position(self):
        for key,value in [('agreement',None),('ms',201.),('late',True),('bound',False)]:
            with self.assertRaises(ValueError):
                projection.visible(dict(self.call,**{key:value}))
        for key,value in [('mode','tracking'),('jaw','open'),('landmark',None)]:
            obs = dict(self.call['observation'],**{key:value})
            with self.assertRaises(ValueError):
                projection.visible(dict(self.call,observation=obs))
        self.call['observation']['chart']['axes'] *= -1.
        with self.assertRaises(ValueError):
            projection.visible(self.call)

    def test_reject_invalid_direction_and_joints_before_solving(self):
        with patch.object(projection.tool_pose,'solve') as solver:
            for vec in ([0.,0.,0.],[0.,-2.,0.],[0.,np.nan,0.]):
                with self.assertRaises(ValueError):
                    self.solve(True,vec)
            self.q[0] = 3.001
            with self.assertRaises(ValueError):
                self.solve(True,[0.,2.,0.])
            solver.assert_not_called()


class FailedReach(unittest.TestCase):
    def setUp(self):
        self.data = read(HOME/'scores.json')
        self.drifts = read(HOME/'drift.json')

    def test_preserve_failed_station_and_all_denominators(self):
        summary = read(HOME/'summary.json')
        self.assertEqual(sha(HOME/'summary.json'),'5bc74ce05cf17eeefeb590036039321af1c0cfba3b7e43ec4e63f49d9c94d77d')
        self.assertEqual(sha(HOME/'lock.json'),summary['lock'])
        self.assertEqual(sha(HOME/'start.json'),read(HOME/'lock.json')['start'])
        self.assertEqual(sha(HOME/'scores.json'),summary['scores'])
        self.assertFalse(summary['passed'] or summary['closure_authority'] or summary['online'])
        self.assertTrue(all(summary[k]==v for k,v in reach.summarize(self.data).items()))
        flat = sum(self.data.values(),[])
        self.assertEqual(len(flat),64)
        self.assertTrue(all(x['converged'] and not x['at_limit'] for x in flat))
        self.assertEqual([(s,x['key']) for s,rows in self.data.items() for x in rows if not x['ok']],
                         [('view_5','aux/005_work')])
        self.assertGreater(self.data['view_5'][4]['error_mm'],.05)
        for row in flat[1::2]:
            self.assertLess(row['error_mm'],.05)
            self.assertLessEqual(row['advance_mm'],3. if row['station']==3 else 2.)
        self.assertEqual(sum(x['limited'] for x in flat),10)
        self.data['view_5'].pop(4)
        with self.assertRaises(ValueError):
            reach.summarize(self.data)

    def test_signed_error_terms_add_back_to_the_locked_measurements(self):
        self.assertEqual(sha(HOME/'drift.json'),'8b0c734b2f105da72173053daadfca75d7518a208c6534a0be58afd6669ac6cf')
        self.assertEqual(self.drifts['parent'],sha(HOME/'summary.json'))
        self.assertEqual(self.drifts['code'],sha(Path(drift.__file__)))
        rows = self.drifts['rows']
        self.assertEqual(self.drifts['magnitude_mm'],drift.report(rows))
        for row in rows:
            locked = next(x for x in self.data[row['slot']] if x['key']==row['keys'][0])
            self.assertEqual(row['error_mm'],locked['error_mm'])
            self.assertTrue(all(t>0 for t in row['interval_s']))
        missed, = [x for x in rows if not x['ok']]
        m = missed['components_mm']
        self.assertGreater(drift.distance(m['park_to_review']),.038)
        self.assertLess(drift.distance(m['review_to_stage']),.01)
        m['park_to_review'] = [0.,0.,0.]
        with self.assertRaises(ValueError):
            drift.report(rows)


if __name__=='__main__':
    unittest.main()
