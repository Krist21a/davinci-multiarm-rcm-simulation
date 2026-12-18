"""Changing left location cannot substitute a different grasp aperture or silently omit alarms."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_left_visibility_dynamics as exp
from phase4_left_visibility_dynamics import read,sha


class LeftPositionControls(unittest.TestCase):
    def test_ramp_only_while_open(self):
        world = SimpleNamespace(u=np.eye(3)[0],v=np.eye(3)[1])
        data = np.zeros((449,2,3,4))
        data[18:20,0,:,3] = [.000275,.00008125,0.]
        data[20:,0,:,3] = [.00055,.0001625,0.]
        with patch.object(exp.rate,'path',side_effect=lambda *_:data.copy()):
            np.testing.assert_array_equal(exp.path(world,4),data)
            poses = exp.path(world,0)
            np.testing.assert_array_equal(poses[:18],data[:18])
            np.testing.assert_array_equal(poses[:,1],data[:,1])
            np.testing.assert_allclose(poses[19,0,:,3],[-.000125,.00003125,0.])
            np.testing.assert_allclose(poses[20,0,:,3],[-.00025,.0000625,0.])
            with self.assertRaisesRegex(ValueError,'invalid left index'):
                exp.path(world,-1)

    def test_paired_screen(self):
        root = exp.HOME/exp.ID
        self.assertEqual(sha(root/'summary.json'),'e2d19d392f426683ed2e073ecf9acdd4cd94edae4177fbc9395c299c1e7cf1f7')
        self.assertEqual(read(root/'start.json'),exp.plan())
        self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
        s = read(root/'summary.json')
        rows = read(root/'scores.json')
        self.assertEqual(s,dict(exp.summarize(rows),lock=sha(root/'lock.json'),scores=sha(root/'scores.json')))
        self.assertEqual((s['trials'],s['controls'],s['passing']),(40,4,[9]))
        self.assertEqual([g['loaded'] for g in s['groups']],[0]*8+[4,4])
        self.assertEqual(s['groups'][8]['alarms'],[['psm1:slip']]*4)
        self.assertFalse(s['authority'] or s['qualification'] or s['new_cuts'])
        bad = deepcopy(rows)
        bad[exp.SLOTS[0]][9]['result']['peak_strain'] = .22
        with self.assertRaisesRegex(ValueError,'terminal control'):
            exp.summarize(bad)
