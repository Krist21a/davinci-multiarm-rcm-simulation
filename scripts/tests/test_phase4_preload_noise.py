"""Depth-noise repeats condition on the retained frame and are never extra trajectories."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_preload_noise as exp
from phase4_preload_noise import read,sha


class PreloadNoise(unittest.TestCase):
    def test_original_and_missing_depth(self):
        z = exp.noise(117)+np.float32(.13)
        z[:,0] = 0.
        np.testing.assert_array_equal(exp.render(z,117,117),z)
        v = exp.render(z,117,159)
        np.testing.assert_array_equal(v[:,0],0.)
        np.testing.assert_array_equal(v[:,1:],np.float32(.13)+exp.noise(159)[:,1:])
        z[0,0] = np.nan
        with self.assertRaisesRegex(ValueError,'bad retained'):
            exp.render(z,117,159)

    def test_separate_draws_and_frames(self):
        root = exp.HOME/exp.ID
        self.assertEqual(sha(root/'summary.json'),'8da0139c376bd381f2ff626c4f2b4cbcc4d0d9e1a4aa37c60eda72d694487e76')
        self.assertEqual(exp.plan(),read(root/'start.json'))
        self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
        s = read(root/'summary.json')
        rows = read(root/'scores.json')
        self.assertEqual(s,dict(exp.summarize(rows),lock=sha(root/'lock.json'),scores=sha(root/'scores.json')))
        self.assertEqual((s['images'],s['fresh_pairs'],s['draws_per_image']),(8,64,18))
        self.assertEqual(s['paired'],dict(old_only=48,new_only=0,both=16,neither=0))
        self.assertFalse(s['authority'] or s['qualification'])
        self.assertEqual(len({exp.seed(k,i) for k in exp.SLOTS for i in range(18)}),72)
        for key,value in [('seed',0),('first_three',False),('digest',rows[exp.KEYS[0]][0]['digest'])]:
            bad = deepcopy(rows)
            bad[exp.KEYS[0]][1][key] = value
            with self.assertRaisesRegex(ValueError,'paired draws'):
                exp.summarize(bad)
