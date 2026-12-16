"""The mechanical fixture and the original optical alignment guard have distinct requirements."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn')]
import phase4_bisector_audit as audit
import run_phase4_bisector as live
from run_phase4_bisector import control,sha,read,SLOTS,fixture
from phase4_near_stage_audit import reach,geo


class Bisector(unittest.TestCase):
    def setUp(self):
        self.model,limits,_ = reach.constants()
        self.q = np.array([2.,-1.6,.012,-.12,-.25,.035])
        stage = self.model.pose(self.q)
        self.u,self.v,_ = geo.aligned_basis(self.model,stage)
        self.t = stage[:,3]-[0.,0.,.13]
        self.front = stage[:,3]+.005*self.v
        self.stream = control.Sequence(self.model,limits,dict(cam_R=np.eye(3),cam_t=self.t))
        self.q[2] -= .002

    def step(self,i,**changes):
        tip = self.model.pose(self.q)[:,3]-self.t
        borders = np.zeros((2,6,3))
        borders[1,:,0] = .014
        borders[:,:,2] = .13
        stamp = .05*control.STEPS[i]
        digest = str(i)*64
        row = dict(u=self.u,v=self.v,chord=[self.u,self.v],depth_check_mm=.1,half_mm=.31,
                   tip_m=tip if i>1 else None,front_m=self.front-self.t,borders=borders,
                   observed=True,jaw='closed',bound=True,samples=100,length_mm=11.3,digest=digest,
                   state='near' if i in (4,5) else 'remote')
        row.update(changes)
        answer = self.stream.observe(control.ORDER[i],stamp,self.q,digest,dict(ms=40.,late=False,result=row))
        q = self.stream.consume(stamp,self.q,True,195.)
        if i in (1,3,5):
            np.testing.assert_array_equal(q,answer['goal_q'])
            self.q = q
        else:
            self.assertIsNone(q)
        return answer

    def test_angle_is_computed_from_calibrated_pivot(self):
        x,z = control.orientation(self.model,self.u,self.v)
        p = self.model.blade_local()[0][0]
        self.assertAlmostEqual(float(np.arccos(z@self.v)),.5*np.arctan2(p[0],-p[2]),places=10)
        pose = np.column_stack((x,np.cross(z,x),z,self.front-.001*self.v))
        result = control.alignment(self.model,pose,self.front,self.u,self.v)
        self.assertTrue(result['admissible'])
        self.assertLess(result['blade_deg'],4.3)
        self.assertFalse(fixture.directions(self.model,pose,self.u,self.v)['blade'])
        pose[:,3] += .002*self.u
        self.assertFalse(control.alignment(self.model,pose,self.front,self.u,self.v)['admissible'])

    def test_projection_limitation_is_not_a_fixture_pass(self):
        for i in range(7):
            item = self.step(i)
            if i in (4,5):
                self.assertTrue(item['image_angles']['admissible'])
                self.assertTrue(item['fk_angles']['admissible'])
                self.assertGreater(item['image_angles']['hinge_deg'],4.2)
                self.assertLess(item['image_angles']['blade_deg'],4.3)
        self.assertTrue(self.stream.confirmed)

    def test_failed_secondary_check_invalidates_pending_result(self):
        for i in (1,3,5):
            for field in ('chord','half_mm','depth_check_mm'):
                self.setUp()
                for j in range(i):
                    self.step(j)
                change = {'chord':[self.v,-self.u],'depth_check_mm':.251,'half_mm':.45}
                with self.assertRaises(ValueError):
                    self.step(i,**{field:change[field]})
                self.assertIsNone(self.stream.pending)
                self.assertIsNone(self.stream.base.pending)
                with self.assertRaises(ValueError):
                    self.stream.consume(.05*control.STEPS[i],self.q,True,5.)
                with self.assertRaises(ValueError):
                    self.step(i)

    def test_measured_axes_do_not_override_independent_score(self):
        for i in range(5):
            d = self.step(i)
        pose = self.model.pose(self.q)
        frame = geo.orthogonal([self.u,self.v,np.cross(self.u,self.v)])
        def grade():
            return audit.grade_point('near',d,self.front,frame,self.model,pose)
        self.assertTrue(grade()['accurate'])
        pose[:,:3] = np.column_stack((-self.u,np.cross(self.v,-self.u),self.v))
        self.assertFalse(grade()['angles']['admissible'])
        self.assertFalse(grade()['accurate'])

    def test_archived_closed_run(self):
        home = live.HOME/live.ID
        spec = read(live.SPEC)
        stats = read(home/'audit/summary.json')
        scores = read(home/'audit/scores.json')
        batch = read(home/'registration.json')
        self.assertEqual(batch['closed_stage'],spec)
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(spec['previous'],sha(live.HOME/live.prior.ID/'lock.json'))
        self.assertEqual(stats['start'],sha(home/'registration.json'))
        self.assertEqual(stats['start'],read(home/'lock.json')['registration.json'])
        self.assertEqual(stats['lock'],sha(home/'lock.json'))
        self.assertEqual(stats['audit'],sha(Path(audit.__file__)))
        self.assertEqual(stats['scores'],sha(home/'audit/scores.json'))
        self.assertTrue(all(sha(ROOT/k)==h for k,h in batch['acquisition_sources'].items()))
        computed = audit.summarize(scores)
        self.assertEqual({k:stats[k] for k in computed},computed)
        self.assertTrue(stats['passed'])
        self.assertEqual(stats['replayed'],28)
        self.assertEqual(stats['optical'],8)
        self.assertEqual(stats['q5_directions'],8)
        self.assertEqual(stats['fixture'],0)
        self.assertFalse(stats['closures'] or stats['advance_authority'] or stats['cut_authority']
                         or stats['open_checks'] or stats['qualification'])
        for slot in scores.values():
            self.assertEqual(slot['support']['steps'],191)
            for arm in ('psm1','psm3'):
                self.assertGreaterEqual(slot['support'][arm]['min_deep_nodes'],2)
                self.assertGreaterEqual(slot['support'][arm]['retained'],3)
        scores[SLOTS[0]]['observations']['verify']['angles']['admissible'] = False
        self.assertFalse(audit.summarize(scores)['passed'])


if __name__=='__main__':
    unittest.main()
