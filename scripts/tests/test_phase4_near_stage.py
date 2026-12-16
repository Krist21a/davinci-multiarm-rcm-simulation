"""Closed 1 mm approach, geometric limits, command replay and refusal behavior."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn')]
import phase4_near_stage_audit as audit
import run_phase4_near_stage as live
from run_phase4_near_stage import near,reach,sha,read


class Near(unittest.TestCase):
    def setUp(self):
        model,limits,_ = reach.constants()
        goal = np.array([2.,-1.6,.012,-.12,-.25,.035])
        pose = model.pose(goal)
        self.q = goal.copy()
        self.q[2] -= .002
        self.u,self.v,_ = near.geo.aligned_basis(model,pose)
        self.camera = pose[:,3]-[0.,0.,.13]
        self.front = pose[:,3]+.005*self.v-self.camera
        self.stream = near.Sequence(model,limits,dict(cam_R=np.eye(3),cam_t=self.camera))
        self.borders = np.zeros((2,6,3))
        self.borders[1,:,0] = .014
        self.borders[:,:,2] = .13

    def prepare(self,i,**changes):
        digest = str(i)*64
        tip = self.stream.base.model.pose(self.q)[:,3]-self.camera
        row = dict(observed=True,bound=True,digest=digest,samples=64,length_mm=11.5,
                   u=self.u,v=self.v,front_m=self.front,borders=self.borders.copy(),
                   tip_m=tip if i>=2 else None,jaw='closed',state='near' if i in (4,5) else 'remote')
        row.update(changes)
        return self.stream.observe(near.ORDER[i],near.STEPS[i]*.05,self.q,digest,
                                   dict(ms=30.,late=False,result=row))

    def take(self,i,**changes):
        decision = self.prepare(i,**changes)
        result = self.stream.consume(near.STEPS[i]*.05,self.q,True,185.)
        if i in (1,3,5):
            np.testing.assert_array_equal(decision['goal_q'],result)
            self.q = result
        else:
            self.assertIsNone(result)
            self.assertNotIn('goal_q',decision)
        return decision

    def until(self,n):
        for j in range(n):
            self.take(j)

    def test_fresh_pair_at_both_distances_then_park(self):
        self.until(3)
        stage_q = self.q.copy()
        self.assertGreater(self.take(3)['proposal']['clearance_mm'],.9)
        self.assertGreater(np.linalg.norm(self.q-stage_q),.01)
        self.assertTrue(self.take(4)['optical']['ok'])
        self.assertFalse(self.stream.aligned)
        self.assertTrue(self.take(5)['encoder']['ok'])
        self.assertTrue(self.stream.aligned)
        self.assertFalse(self.stream.confirmed)
        np.testing.assert_array_equal(self.q,stage_q)
        self.take(6)
        self.assertTrue(self.stream.confirmed)

    def test_confirm_image_changes_command(self):
        self.until(4)
        old = self.stream.base.model.pose(self.q)
        self.setUp()
        self.until(3)
        self.take(3,front_m=self.front+.0001*self.v)
        delta = self.stream.base.model.pose(self.q)[:,3]-old[:,3]
        self.assertAlmostEqual(float(delta@self.v)*1000.,.1,delta=.01)

    def test_latched_refusal_at_either_stop(self):
        for i,change in ((2,dict(state='near')),(3,dict(state='near')),(4,dict(state='remote')),
                         (5,dict(jaw='open')),(5,dict(tip_m=None)),(4,dict(bound=False)),
                         (4,dict(observed=False)),(6,dict(state='near')),(6,dict(samples=23))):
            with self.subTest(i=i,change=change):
                self.setUp()
                self.until(i)
                with self.assertRaises(ValueError):
                    self.prepare(i,**change)
                with self.assertRaises(ValueError):
                    self.prepare(i)
                self.assertFalse(self.stream.confirmed)

    def test_stale_or_expired_result_cannot_move(self):
        for i in (3,5):
            for fault in ('stamp','changed_q','open','late','second_request'):
                self.setUp()
                self.until(i)
                self.prepare(i)
                stamp = near.STEPS[i]*.05
                if fault=='second_request':
                    with self.assertRaises(ValueError):
                        self.prepare(i)
                with self.assertRaises(ValueError):
                    self.stream.consume(stamp+(.05 if fault=='stamp' else 0.),
                                        self.q+(1.e-7 if fault=='changed_q' else 0.),
                                        fault!='open',200.001 if fault=='late' else 190.)
                with self.assertRaises(ValueError):
                    self.stream.consume(stamp,self.q,True,10.)
                self.assertFalse(self.stream.aligned)

    def test_repeated_pixels_skipped_dwell_and_drift(self):
        for fault in ('frame','time','drift','encoder','skip'):
            self.setUp()
            self.until(4)
            if fault=='frame':
                self.stream.base.seen.add('4'*64)
            elif fault=='time':
                self.stream.stamp -= .05
            elif fault=='drift':
                self.borders[0,3,1] = .00041
            elif fault=='encoder':
                self.q[2] += .00001
            with self.assertRaises(ValueError):
                self.take(5 if fault=='skip' else 4)

    def test_lateral_error_blocks_return_despite_small_total_error(self):
        self.until(5)
        tip = self.stream.base.model.pose(self.q)[:,3]-self.camera
        with self.assertRaisesRegex(ValueError,'optical alignment'):
            self.take(5,tip_m=tip+.00031*self.u)
        self.assertFalse(self.stream.aligned)

    def test_independent_reference_checks_actual_axis(self):
        self.until(4)
        d = self.take(4)
        pose = self.stream.base.model.pose(self.q)
        ref = self.front+self.camera
        frame = np.array([self.u,self.v,np.cross(self.u,self.v)])
        def grade():
            return audit.grade_point('near',d,ref,frame,self.stream.base.model,pose)
        self.assertTrue(grade()['accurate'])
        pose[:,:3] = self.stream.base.model.pose(self.stream.base.target)[:,:3]
        result = grade()
        self.assertLess(result['actual_mm'],.1)
        self.assertFalse(result['accurate'])


class Sweep(unittest.TestCase):
    def test_interior_angle_is_stricter_than_both_endpoints(self):
        p = np.array([-.01,0.,0.])
        axis = np.array([0.,0.,1.])
        t = .273
        d = np.array([np.cos(t),np.sin(t),0.])
        peak = near.maximum(p,axis,d)
        self.assertAlmostEqual(peak,.01*(1.-np.cos(t)),places=12)
        self.assertGreater(peak,.01*(np.cos(.5-t)-np.cos(t)))
        self.assertEqual(near.maximum(p,-axis,d),0.)
        self.assertAlmostEqual(near.maximum(-p,axis,d),-p@d)
        with self.assertRaises(ValueError):
            near.maximum(p,axis*0.,d)

    def test_projection_can_refuse_a_well_aligned_tip(self):
        u,v,w = np.eye(3)
        pose = np.column_stack((-u,w,v,np.zeros(3)))
        model = Mock()
        model.blade_local.return_value = ((.0007*w,u),(.0007*w,-u))
        result = near.geometry(model,pose,.001*v,u,v)
        self.assertLess(result['error_mm'],.001)
        self.assertFalse(result['ok'])
        self.assertLess(result['clearance_mm'],.40)

    def test_unconfirmed_motion_exact_targets_and_early_refusal(self):
        goals = [np.full(6,i,dtype=float) for i in range(4)]
        moves = [dict(q=q.copy(),closed=True,accepted=True) for q in goals]
        def verify():
            return audit.motions(moves,goals[:3],goals[3],True)
        self.assertTrue(verify())
        with self.assertRaises(ValueError):
            audit.motions(moves,goals[:3],goals[3],False)
        moves[1]['accepted'] = False
        with self.assertRaises(ValueError):
            verify()
        moves[1]['accepted'] = True
        moves[1]['q'][0] += 1.e-9
        with self.assertRaises(ValueError):
            verify()


class Captures(unittest.TestCase):
    def test_controller_sources_and_compact_evidence(self):
        folder = ROOT/'validation/task'/live.ID
        batch = read(folder/'registration.json')
        seal = read(folder/'lock.json')
        grades = read(folder/'audit/scores.json')
        stats = read(folder/'audit/summary.json')
        self.assertEqual(stats['lock'],sha(folder/'lock.json'))
        self.assertEqual(stats['audit'],sha(Path(audit.__file__)))
        self.assertEqual(stats['scores'],sha(folder/'audit/scores.json'))
        self.assertEqual(stats['start'],sha(folder/'registration.json'))
        self.assertEqual(stats['start'],seal['registration.json'])
        self.assertEqual(batch['closed_stage'],read(live.SPEC))
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(batch['closed_stage']['steps'],list(near.STEPS))
        self.assertEqual(batch['closed_stage']['order'],list(near.ORDER))
        self.assertTrue(all(sha(ROOT/k)==v for k,v in batch['acquisition_sources'].items()))
        self.assertEqual(list(grades),live.SLOTS)
        recomputed = audit.summarize(grades)
        self.assertEqual({k:stats[k] for k in recomputed},recomputed)
        self.assertFalse(stats['qualification'] or stats['cut_authority'] or stats['new_families'])
        self.assertEqual(stats['closures'],0)
        for key,slot in grades.items():
            self.assertIn(key+'/support.npz',seal)
            for tag in slot['observations']:
                self.assertIn(key+'/'+tag+'.npz',seal)
            for arm in ('psm1','psm3'):
                self.assertGreaterEqual(slot['support'][arm]['retained'],3)
                self.assertGreaterEqual(slot['support'][arm]['min_deep_nodes'],2)
                self.assertGreaterEqual(slot['support'][arm]['deepest_mm'],2.5)
        self.assertEqual(stats['near_scored'],8)
        self.assertTrue(stats['passed'])
        self.assertLessEqual(stats['near_max']['lateral_mm'],.28)
        self.assertLessEqual(stats['near_max']['error_mm'],.40)
        self.assertLessEqual(stats['near_max']['hinge_deg'],5.)
        self.assertGreaterEqual(stats['clearance_min_mm'],.40)
        grades[live.SLOTS[0]]['observations'].pop('verify')
        self.assertFalse(audit.summarize(grades)['passed'])
        grades.pop(live.SLOTS[0])
        with self.assertRaises(ValueError):
            audit.summarize(grades)


if __name__=='__main__':
    unittest.main()
