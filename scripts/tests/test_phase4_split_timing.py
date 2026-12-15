"""Fresh optical bindings, isolated workers and bit-identical finite differences."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_split_timing as trial
from phase4_split_timing import batch, split, read, sha, pair, sag


class Projection(unittest.TestCase):
    def setUp(self):
        self.model,self.bounds,_ = sag.reach.constants()

    def test_concurrent_joint_perturbations_match_individual_poses(self):
        rng = np.random.default_rng(2555)
        original = batch.reference
        delta = np.diag(original._FD_EPS)
        for q in (np.zeros(6),*self.bounds,*rng.uniform(*self.bounds,size=(25,6))):
            z = q*original._SCALE
            points = np.vstack([z+delta,z-delta])/original._SCALE
            axes,centres = batch.probes(self.model,points)
            truth = np.array([self.model.pose(x) for x in points])
            np.testing.assert_array_equal(axes,truth[:,:,:3])
            np.testing.assert_array_equal(centres,truth[:,:,3])

    def test_exact_solver_state_for_multiple_targets_and_limits(self):
        rng = np.random.default_rng(2555)
        margin = batch.reference._MARGIN
        opts = dict(yaw_col=0,tol_p=batch.optics.POSITION_M,tol_axis=batch.optics.ANGLE_RAD)
        examples = rng.uniform(self.bounds[0]+margin,self.bounds[1]-margin,size=(8,6))
        for q in (*examples,*self.bounds):
            solve = batch.for_frame(self.model)
            for sign in (1.,-1.):
                target = self.model.pose(q+sign*np.array([.08,.14,.00035,-.003,.004,-.003]))
                args = (self.model.pose,q,self.bounds,target[:,3],target[:,2],target[:,0])
                expected = batch.reference.solve(*args,**opts)
                result = solve(*args,**opts)
                np.testing.assert_array_equal(expected.pop('q'),result.pop('q'))
                self.assertEqual(expected,result)
            with self.assertRaises(ValueError):
                solve(*args,**dict(opts,tol_p=1.e-4))

    def test_restore_original_on_exception(self):
        default = pair.observe
        stream = pair.Stream((self.model,self.bounds,{}),None,None,None)
        with patch.object(stream,'measure',side_effect=ValueError('unavailable')):
            with self.assertRaises(ValueError):
                trial.measure_split(stream,None)
        self.assertIs(pair.observe,default)
        self.assertIs(batch.optics.tool_pose,batch.reference)


class Shutter(unittest.TestCase):
    def test_no_tip_crossing_or_partial_result(self):
        parts = {k:dict(digest='a',bound=True) for k in split.PARTS}
        parts['tip'].update(tip_m=[.001,.002,.11],rough_m=[.001,.002,.11],
                            profile=dict(tip_m=[.001,.002,.11]))
        parts['surface'].update(point_m=[.001,.009,.11],chart=dict(levels_px=list(range(19))))
        edge,observation = split.bind('a',parts)
        self.assertEqual(edge,parts['edge'])
        self.assertEqual(observation['digest'],'a')
        np.testing.assert_allclose(observation['landmark']['displacement_m'],[0.,.007,0.])
        for name in parts:
            for field,value in [('digest','old'),('bound',False)]:
                changed = deepcopy(parts)
                changed[name][field] = value
                with self.assertRaises(ValueError):
                    split.bind('a',changed)
        with self.assertRaises(ValueError):
            split.bind('a',dict(edge=parts['edge'],tip=parts['tip']))
        self.assertIsNone(split.call(edge,200.)['issue'])
        self.assertEqual(split.call(edge,200.001)['issue'],'late')
        self.assertEqual(split.call(None,99.)['issue'],'refused')


class TimingArchive(unittest.TestCase):
    def test_no_missing_slow_call_and_exact_pose_signatures(self):
        home = trial.HOME
        result = read(home/'summary.json')
        self.assertEqual(sha(home/'summary.json'),'d81ecf6c95dee87ec31e2928ea5cd34f44439bf78651c63c1841209293a405c9')
        self.assertEqual(sha(home/'lock.json'),result['lock'])
        ref = trial.prior.HOME/'reference.json'
        self.assertEqual(sha(ref),result['reference'])
        lock = read(home/'lock.json')
        self.assertEqual(sha(home/'start.json'),lock['start'])
        start = read(home/'start.json')
        self.assertEqual(start['protocol'],read(trial.SPEC))
        self.assertEqual(sha(trial.SPEC),trial.PIN)
        for k,v in start['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for k,v in lock['files'].items():
            self.assertEqual(sha(home/k),v,k)
        rows = [row for name in lock['files'] for row in read(home/name)]
        measured = trial.summarize(rows,read(ref))
        self.assertTrue(all(result[k] == v for k,v in measured.items()))
        self.assertFalse(result['passed'] or result['online'] or result['motion_authority']
                         or result['new_families'] or result['qualification'])
        for name,n,held in [('parallel',0,15),('split',63,23)]:
            values = measured['methods'][name]
            self.assertEqual((values['n'],values['matched'],values['within_100ms']),(72,72,n))
            self.assertEqual(values['windows']['38']['held'],held)
        for bad in (rows[:-1],rows[::-1]):
            with self.assertRaises(ValueError):
                trial.summarize(bad,read(ref))
        rows[0]['method'] = 'unknown'
        with self.assertRaises(ValueError):
            trial.summarize(rows,read(ref))


if __name__ == '__main__':
    unittest.main()
