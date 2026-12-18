"""Fixed RGB, observed support and original shutters for depth sensitivity only."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_recovery_noise as exp


class Noise(unittest.TestCase):
    def test_original_draw_validation(self):
        rng = np.random.default_rng(345)
        n = exp.noise(rng,(32,32))
        z = np.float32(.12)+n
        z[:3] = 0.
        raw,rough = exp.restore(z,n)
        self.assertLess(rough[1],.25*rough[0])
        self.assertTrue(np.array_equal(z,exp.redraw(raw,n)))
        with self.assertRaises(ValueError):
            exp.restore(z,exp.noise(rng,z.shape))
        with self.assertRaises(ValueError):
            exp.restore(np.zeros_like(z),n)
        with self.assertRaises(ValueError):
            exp.fresh(exp.SLOTS[0],20,1)

    def test_no_extrapolation(self):
        z = np.array([[.11,0.,.10,.12]],np.float32)
        delta = np.array([[.20,.13,-.11,.001]],np.float32)
        x = exp.redraw(z,delta)
        self.assertTrue(np.array_equal(x[:,:3],np.zeros_like(x[:,:3])))
        self.assertAlmostEqual(x[0,-1],.121)
        delta[0,0] = np.nan
        with self.assertRaises(ValueError):
            exp.redraw(z,delta)

    def test_sealed_blocks_and_missingness(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'c235bf01bae49b0ac959bde9e2f59753e522ee0754b612b4d2a9091d1bb39738')
        self.assertEqual(exp.read(p/'start.json'),exp.plan())
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        s = exp.read(p/'summary.json')
        rows = exp.read(p/'scores.json')
        self.assertEqual(s,dict(exp.summarize(rows),scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        self.assertEqual((s['photos'],s['original']['total'],s['original']['wrong']),(48,37,4))
        self.assertEqual([x['changed'] for x in s['all'].values()],[11,18,16])
        for x in s['all'].values():
            self.assertEqual((x['total'],x['actions']['missing'],x['changed_rows']),(296,144,0))
        self.assertEqual(s['by_veto'][exp.trial.ID+'/probe_1_0/recovery_3']['current']['wrong'],6)
        self.assertEqual(s['by_veto'][exp.trial.ID+'/probe_3_0/recovery_4']['current']['wrong'],0)
        self.assertTrue(s['synthetic'])
        self.assertFalse(s['authority'] or s['qualification'])
        rows[exp.KEYS[-1]]['recovery_4']['draws']['both'].pop()
        with self.assertRaises(ValueError):
            exp.summarize(rows)
