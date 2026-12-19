"""Isolated stress cases must preserve the recorded prefix, axes, branch length and alarms."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p)
                for p in ('task','analysis','tests','vision','learn','build')]
import phase4_stage_contact_screen as stage
from phase4_stage_contact_screen import HOME,read,sha


def sample():
    poses = np.zeros((515,2,3,4))
    poses[:,:,:,:3] = np.eye(3)
    poses[:,0,0,3] = -.012
    poses[:,1,0,3] = .012
    return SimpleNamespace(tcp=poses,u=np.array([1.,0.,0.]))


class StageMechanics(unittest.TestCase):
    def test_only_final_closed_poses_can_change(self):
        for end in (390,515):
            w = sample()
            before = w.tcp.copy()
            for mode,order in stage.DIRECTIONS.items():
                path = stage.schedule(w,end,mode)
                self.assertEqual(len(path),end-353)
                np.testing.assert_array_equal(path[:-12],before[353:end-12])
                np.testing.assert_array_equal(path[:,:,:,:3],before[353:end,:,:,:3])
                np.testing.assert_array_equal(path[-12::2],path[-11::2])
                np.testing.assert_allclose(1000.*(path[-1,:,:,3]-before[end-1,:,:,3]),
                                           .15*np.outer(order,w.u),atol=1.e-12)
                np.testing.assert_array_equal(w.tcp,before)
        w.tcp[-1,1,0,3] += .00004
        with self.assertRaisesRegex(ValueError,'unexpected support motion'):
            stage.schedule(w,515,'hold')
        with self.assertRaisesRegex(ValueError,'invalid exposure'):
            stage.schedule(w,516,'both_out')

    def test_zero_change_can_hide_two_moving_arms(self):
        w = sample()
        for m in ('translate_left','translate_right'):
            positions = stage.schedule(w,515,m)[-1,:,0,3]
            np.testing.assert_allclose(np.diff(positions),np.diff(w.tcp[-1,:,0,3]))
            self.assertTrue(np.all(abs(positions-w.tcp[-1,:,0,3])>.00012))
            self.assertFalse(np.array_equal(positions,w.tcp[-1,:,0,3]))

    def test_archived_experiment(self):
        root = HOME/stage.ID
        spec,seal,scores,report = [read(root/(f+'.json')) for f in ('start','lock','scores','summary')]
        self.assertEqual(sha(root/'scores.json'),report['scores'])
        self.assertEqual(sha(root/'start.json'),seal['start'])
        self.assertEqual(sha(root/'lock.json'),report['lock'])
        self.assertEqual(spec['inputs'][Path(stage.__file__).relative_to(stage.ROOT).as_posix()],
                         sha(Path(stage.__file__)))
        self.assertEqual(list(spec['cases'].values()),[390]*4+[515]*2)
        result = stage.summarize(scores,spec)
        self.assertEqual(result,{k:report[k] for k in result})
        self.assertEqual(result['comparisons'],54)
        self.assertEqual(result['new_trials'],0)
        self.assertFalse(result['authority'] or result['qualification'])
        for m in ('missing','drift','torn','label'):
            broken = deepcopy(scores)
            profiles = next(iter(broken.values()))['profiles']
            if m=='missing':
                profiles.pop('left_in')
            if m=='drift':
                profiles['hold']['maximum_error_mm'] = .01
            if m=='torn':
                profiles['hold']['alarms'] = ['tear']
            if m=='label':
                profiles['hold']['change']['full']['action'] = 'invalid'
            with self.subTest(m=m),self.assertRaises(ValueError):
                stage.summarize(broken,spec)
