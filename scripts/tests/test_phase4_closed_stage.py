"""Closed entry requires current optics, real kinematics, complete support and no blade permissions."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn')]
import phase4_closed_stage_audit as audit
from phase4_closed_stage_audit import stage,geo,read,sha,reach,live


class ClosedStage(unittest.TestCase):
    def setUp(self):
        model,limits,_ = reach.constants()
        self.goal = np.array([2.,-1.6,.012,-.12,-.25,.035])
        self.q = self.goal.copy()
        self.q[2] -= .002
        pose = model.pose(self.goal)
        u,v,_ = geo.aligned_basis(model,pose)
        self.station = dict(cam_R=np.eye(3),cam_t=pose[:,3]-[0.,0.,.13])
        self.stream = stage.Sequence(model,limits,self.station)
        self.borders = np.zeros((2,6,3))
        self.borders[1,:,0] = .014
        self.borders[:,:,2] = .13
        self.row = dict(observed=True,bound=True,samples=120,length_mm=11.,u=u.tolist(),v=v.tolist(),
                        jaw='closed',tip_m=[0.,0.,.13],front_m=([0.,0.,.13]+.005*v).tolist(),
                        borders=self.borders.tolist())
        self.times = [1.,1.05,1.8,1.85]

    def observe(self,i,**changes):
        stamp = self.times[i]
        digest = str(i)*64
        row = dict(self.row,digest=digest)
        row.update(changes)
        return self.stream.observe(stage.ORDER[i],stamp,self.q,digest,dict(ms=10.,late=False,result=row))

    def step(self,i,**changes):
        decision = self.observe(i,**changes)
        target = self.stream.consume(self.times[i],self.q,True,180.)
        if i==1:
            np.testing.assert_array_equal(decision['goal_q'],target)
            self.q = target
        else:
            self.assertIsNone(target)
            self.assertNotIn('goal_q',decision)
        return decision

    def test_only_second_shutter_can_issue_a_closed_stage(self):
        self.step(0,tip_m=None)
        decision = self.step(1,tip_m=None)
        self.assertEqual(set(decision),{'goal_q','row0','entrance','u','v','drift'})
        self.assertLess(stage.distance(self.stream.model.pose(self.q)[:,3],
                                       self.stream.model.pose(self.goal)[:,3]),.001)
        self.step(2)
        self.assertFalse(self.stream.confirmed)
        self.step(3)
        self.assertTrue(self.stream.confirmed)
        with self.assertRaises(ValueError):
            self.step(3)

    def test_image_shift_changes_the_actual_target(self):
        self.step(0)
        front = np.asarray(self.row['front_m'])+[.00015,0.,0.]
        d = self.step(1,front_m=front.tolist())
        new_pose = self.stream.model.pose(self.q)
        delta = (new_pose[:,3]-self.stream.model.pose(self.goal)[:,3])*1.e3
        np.testing.assert_allclose(delta,[.15,0.,0.],atol=.001)
        self.assertGreater(np.linalg.norm(np.subtract(d['goal_q'],self.goal)),1.e-5)

    def test_changed_joints_stale_time_and_timeout_cancel_target(self):
        for change in ('moved','stale','open','late','missing'):
            with self.subTest(change=change):
                self.setUp()
                self.step(0)
                self.observe(1)
                time,q,closed,ms = self.times[1],self.q.copy(),True,200.
                if change=='moved':
                    q[1] += 1.e-7
                elif change=='stale':
                    time += .05
                elif change=='open':
                    closed = False
                elif change=='late':
                    ms += .001
                else:
                    ms = float('nan')
                with self.assertRaises(ValueError):
                    self.stream.consume(time,q,closed,ms)
                with self.assertRaises(ValueError):
                    self.stream.consume(self.times[1],self.q,True,1.)
                self.assertIsNone(self.stream.target)

    def test_pending_result_cannot_be_replaced_then_consumed(self):
        self.step(0)
        self.observe(1)
        with self.assertRaises(ValueError):
            self.observe(1)
        with self.assertRaises(ValueError):
            self.stream.consume(self.times[1],self.q,True,10.)

    def test_refusals_latch_without_retry(self):
        for bad in [dict(observed=False),dict(digest='f'*64),dict(bound=False),dict(jaw='open'),
                    dict(length_mm=10.),dict(u=self.row['v']),dict(samples=0),dict(front_m=[0.,0.,.20])]:
            self.setUp()
            self.step(0)
            with self.assertRaises(ValueError):
                self.observe(1,**bad)
            with self.assertRaises(ValueError):
                self.observe(1)

    def test_arrival_requires_tip_in_both_images(self):
        for i,bad in [(2,dict(tip_m=None)),(3,dict(jaw=None)),(3,dict(tip_m=[0.,0.,.1305]))]:
            self.setUp()
            for j in range(i):
                self.step(j)
            with self.assertRaises(ValueError):
                self.observe(i,**bad)
            self.assertFalse(self.stream.confirmed)

    def test_missed_dwell_and_repeated_frame(self):
        self.step(0)
        self.times[1] += .05
        with self.assertRaises(ValueError):
            self.step(1)
        self.setUp()
        self.step(0)
        with self.assertRaises(ValueError):
            self.stream.observe('stage',1.05,self.q,'0'*64,
                                dict(ms=5.,late=False,result=dict(self.row,digest='0'*64)))

    def test_span_checks_both_sides_and_dispersion(self):
        for drift in (.121,-.121,[.18,-.18]*3,[0.]*5+[.41]):
            moved = self.borders.copy()
            moved[1,:,0] += np.asarray(drift)*.001
            with self.assertRaises(ValueError):
                stage.shift(self.borders,moved)
        with self.assertRaises(ValueError):
            stage.shift(self.borders,self.borders+[0.,.00041,0.])

    def test_independent_actual_tip_error_rejects_consistent_optical_bias(self):
        ref = np.zeros(3)
        pose = np.column_stack([np.eye(3),[0.,-.005,0.]])
        d = dict(row0=ref,entrance=pose[:,3].copy(),u=np.eye(3)[0],v=np.eye(3)[1],
                 tip=pose[:,3].copy(),encoder_gap_mm=0.)
        self.assertTrue(audit.grade_point(d,ref,np.eye(3),pose)['accurate'])
        pose[0,3] += .000401
        self.assertFalse(audit.grade_point(d,ref,np.eye(3),pose)['accurate'])


class Release(unittest.TestCase):
    def setUp(self):
        import run_phase4_closed_stage_v2 as v2
        self.release = v2.release
        self.p = Mock(closures=0)
        self.p.ready.return_value = self.p.safe.return_value = self.p.closed.return_value = True
        self.trial = Mock(port=self.p,grip={'open_rad':.6},initial=[1,2,3])
        self.trial.sample.return_value = [1,2,3]

    def test_zero_contact_required_after_release(self):
        self.release(self.trial)
        self.p.safe.assert_called_once_with()
        self.trial.aperture.assert_called_once_with(.6)
        self.trial.phase.assert_called_with('complete')
        self.assertEqual([c.args for c in self.trial.sample.call_args_list],
                         [('release_'+str(i),False,0) for i in range(5)])
        self.trial.w.steps.assert_called_once_with(10)

    def test_unstable_grasp_prevents_release(self):
        self.p.safe.return_value = False
        with self.assertRaises(ValueError):
            self.release(self.trial)
        self.trial.aperture.assert_not_called()

    def test_damage_or_residual_contact_after_release_blocks_completion(self):
        for fault in ('edge','contact','blade','ready'):
            self.setUp()
            if fault=='edge':
                self.trial.sample.return_value = [1,2,0]
            if fault=='contact':
                self.trial.sample.side_effect = ValueError('residual contact')
            if fault=='blade':
                self.p.closed.side_effect = [True,False]
            if fault=='ready':
                self.p.ready.side_effect = [True,False]
            with self.assertRaises(ValueError):
                self.release(self.trial)
            self.trial.phase.assert_called_with('release')


class ClosedProofs(unittest.TestCase):
    def test_held_poses_and_completed_releases_are_separate(self):
        import run_phase4_closed_stage_v2 as restored
        for script in (live,restored):
            home = ROOT/'validation/task'/script.ID
            batch = read(home/'registration.json')
            self.assertEqual(batch['closed_stage'],read(script.SPEC))
            self.assertEqual(sha(script.SPEC),script.PIN)
            self.assertEqual(list(batch['cases']),live.SLOTS)
            self.assertTrue(all(sha(ROOT/path)==pin for path,pin in batch['acquisition_sources'].items()))
            seal = read(home/'lock.json')
            stats = read(home/'audit/summary.json')
            grades = read(home/'audit/scores.json')
            self.assertEqual(stats['lock'],sha(home/'lock.json'))
            self.assertEqual(stats['start'],sha(home/'registration.json'))
            self.assertEqual(stats['start'],seal['registration.json'])
            self.assertEqual(stats['audit'],sha(Path(audit.__file__)))
            self.assertEqual(stats['scores'],sha(home/'audit/scores.json'))
            computed = audit.summarize(grades)
            self.assertEqual({k:stats[k] for k in computed},computed)
            self.assertEqual(stats['closures'],0)
            self.assertFalse(stats['new_families'] or stats['cut_authority'] or stats['qualification'])
            for slot,r in grades.items():
                self.assertIn(slot+'/run.json',seal)
                for key in r['observations']:
                    self.assertIn(slot+'/'+key+'.npz',seal)
                for arm in ('psm1','psm3'):
                    self.assertGreaterEqual(r['support'][arm]['retained'],3)
                    self.assertGreaterEqual(r['support'][arm]['min_deep_nodes'],2)
                    self.assertGreaterEqual(r['support'][arm]['deepest_mm'],2.5)
            if script is live:
                self.assertEqual(stats['confirmed'],4)
                self.assertEqual(stats['completed'],0)
                self.assertFalse(stats['passed'])
                self.assertTrue(all(r['error']=='lost grasp' for r in grades.values()))
            else:
                self.assertEqual(batch['closed_stage']['previous'],sha(ROOT/'validation/task'/live.ID/'lock.json'))
                self.assertNotEqual(batch['closed_stage']['seed_base'],read(live.SPEC)['seed_base'])
                self.assertTrue(stats['passed'])
                self.assertEqual(stats['completed'],4)
                self.assertEqual(stats['support_steps'],640)
                self.assertEqual(stats['under_100'],0)
                for k in ('shots','accurate','replayed','timely'):
                    self.assertEqual(stats[k],16)
                for k in ('row0_mm','setback_mm','tip_mm','actual_mm'):
                    self.assertLessEqual(stats['maxima'][k],.40)
            grades.pop(live.SLOTS[-1])
            with self.assertRaises(ValueError):
                audit.summarize(grades)


if __name__=='__main__':
    unittest.main()
