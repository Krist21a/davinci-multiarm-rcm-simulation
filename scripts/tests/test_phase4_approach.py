"""Regress relative measurements, different camera frames and the complete locked replay."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_approach_replay as audit


def measurements():
    # A 2 mm advance with a 1 mm camera shift. The physical target does not move.
    rows = []
    for i in range(4):
        obs = dict(bound=True,digest=str(i))
        rows.append(dict(bound=True,late=False,reader_ms=25.,ms=30.,agreement=i==2,observation=obs))
    parked,review,pre,current = [row['observation'] for row in rows]
    review.update(prefix=3,candidate=False,head='unknown',wall='FULL',decision='UNKNOWN')
    for obs in (parked,pre):
        obs.update(mode='measured',jaw='closed',landmark=dict(prefix=3,cross_checked=False))
    pre['landmark'].update(point_m=[0.,.002,.14],displacement_m=[0.,.002,0.])
    pre.update(tip_m=[0.,0.,.14],chart=dict(axes=np.eye(3),far_m=[0.,.008,.14]))
    current.update(jaw='open',mode='open',landmark=None,tip_m=[0.,.001,.14],
                   distance=dict(edge_m=[0.,.007,.14]),
                   material=dict(station=5,diagonal_m=[0.,.0011,.14],
                                 vector_mm=[0.,.1,0.],axes=np.eye(3)))
    return rows


class Approach(unittest.TestCase):
    def setUp(self):
        self.calls = measurements()

    def test_displacement_is_consumed_before_current_residual(self):
        obs = audit.optical(self.calls)
        for key in ('pre','local','travel'):
            np.testing.assert_allclose(obs[key],[0,2,0],rtol=0,atol=1.e-12)
        for key in ('registered','current'):
            np.testing.assert_allclose(obs[key],0.,rtol=0,atol=1.e-12)
        # The parked measurement supplies a prefix, never the point.
        self.calls[0]['observation']['landmark']['point_m'] = [1.,2.,3.]
        np.testing.assert_allclose(audit.optical(self.calls)['current'],obs['current'])

    def test_new_view_can_rotate_independently(self):
        obs = self.calls[-1]['observation']
        r = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        obs['tip_m'] = r@obs['tip_m']
        obs['distance']['edge_m'] = r@obs['distance']['edge_m']
        m = obs['material']
        m.update(axes=r.T,diagonal_m=r@m['diagonal_m'],vector_mm=r@m['vector_mm'])
        result = audit.optical(self.calls)
        np.testing.assert_allclose(result['travel'],[0.,2.,0.],rtol=0,atol=1.e-12)
        np.testing.assert_allclose(result['registered'],0.,rtol=0,atol=1.e-12)

    def test_reject_foreign_or_missing_evidence(self):
        for index,path,value in [(0,'landmark.prefix',5),(1,'prefix',7),(1,'candidate',True),
                                 (2,'landmark.cross_checked',True),(3,'digest','0'),
                                 (3,'material.station',7),(3,'material.axes',-np.eye(3)),
                                 (3,'material.vector_mm',[0.,.9,0.]),(2,'tip_m',[0.,np.nan,0.])]:
            with self.subTest(path=path):
                calls = deepcopy(self.calls)
                target = calls[index]['observation']
                keys = path.split('.')
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
                with self.assertRaises(ValueError):
                    audit.optical(calls)
        for index,key,value in [(2,'agreement',False),(3,'late',True),(3,'bound',False),(2,'ms',201.)]:
            calls = deepcopy(self.calls)
            calls[index][key] = value
            with self.assertRaises(ValueError):
                audit.optical(calls)

    def test_future_target_changes_are_visible_to_scorer_only(self):
        obs = audit.optical(self.calls)
        goal = np.array([0.,2.,0.])
        point = goal+np.array([.05,0.,0.])
        result = audit.compare(obs,np.eye(3),np.eye(3),goal,point,np.zeros(3),goal)
        self.assertFalse(result['ok'])
        for key in audit.REQUIRED:
            self.assertAlmostEqual(result['mm'][key],0. if key=='observed_residual' else .05)
        self.assertGreater(result['mm']['stale_error'],2.)

    def test_physical_basis_and_camera_orientation_are_distinct(self):
        rotated = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        obs = audit.optical(self.calls)
        goal = rotated@obs['pre']
        data = audit.compare(obs,rotated.T,rotated,goal,goal,np.zeros(3),goal)
        self.assertTrue(data['ok'])
        self.assertAlmostEqual(data['mm']['travel_error'],0.)
        self.assertAlmostEqual(data['mm']['stale_error'],2.)
        self.assertFalse(audit.compare(obs,rotated.T,np.eye(3),goal,goal,np.zeros(3),goal)['ok'])


class ArchivedApproaches(unittest.TestCase):
    def setUp(self):
        self.data = audit.read(audit.HOME/'scores.json')
        self.bad = audit.read(audit.HOME/'negatives.json')

    def test_all_exposures_and_negative_probes_remain_bound(self):
        folder = audit.HOME
        summary = audit.read(folder/'summary.json')
        lock = audit.read(folder/'lock.json')
        self.assertEqual(audit.sha(folder/'summary.json'),'c4a6bb0e9532446020375c32b46fbe30f6de8987d848dea7d398168cff0eaa63')
        self.assertEqual(audit.sha(folder/'lock.json'),summary['lock'])
        self.assertEqual(audit.sha(folder/'scores.json'),summary['scores'])
        self.assertEqual(audit.sha(folder/'negatives.json'),lock['negatives'])
        self.assertEqual(audit.sha(folder/'start.json'),lock['start'])
        self.assertEqual(list(lock['files']),audit.seq.SLOTS)
        self.assertEqual(self.data['digests'],176)
        stats = audit.summarize(self.data,self.bad)
        self.assertTrue(all(summary[k]==v for k,v in stats.items()))
        self.assertTrue(stats['passed'] and stats['replay_passed'])
        self.assertEqual(stats['approaches'],32)
        self.assertEqual(stats['comparisons'],96)
        self.assertEqual(stats['change_mm'],0.)
        self.assertTrue(all(not summary[k] for k in ('online','qualification','closure_authority','new_families')))

    def test_cross_frame_difference_retains_the_outlying_case(self):
        samples = self.data['approaches']
        self.assertEqual(len(samples),32)
        self.assertTrue(all(all(x['mm'][k]<.05 for k in audit.REQUIRED) for x in samples))
        self.assertGreater(min(x['mm']['stale_error'] for x in samples),1.97)
        self.assertLess(max(x['mm']['target_movement'] for x in samples),.00686)
        misses = [(x['slot'],x['station']) for x in samples if x['mm']['travel_error']>=.05]
        self.assertEqual(misses,[('view_2',3)])

    def test_incomplete_trajectory_or_failed_control_cannot_pass(self):
        self.bad['time']['next'] = None
        self.assertFalse(audit.summarize(self.data,self.bad)['replay_passed'])
        self.data['approaches'].pop()
        with self.assertRaises(ValueError):
            audit.summarize(self.data,self.bad)


if __name__=='__main__':
    unittest.main()
