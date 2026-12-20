"""Offline verification from small receipts. No simulator, external archive or motion permission."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_entrance_occlusion as analysis
from phase4_entrance_occlusion import HOME,ROOT,ID,run,read,sha,eye

BASE = HOME/ID
PIN = '397cc09cebc925f8f7d6181951751fe5b1ef00034b7881f3e9993b09b76baab9'


class EntranceOcclusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = read(BASE/'start.json')
        cls.rows = read(BASE/'scores.json')
        cls.summary = read(BASE/'summary.json')

    def test_forensic_record_matches_camera_dispositions(self):
        self.assertEqual(sha(BASE/'summary.json'),PIN)
        self.assertEqual(self.cfg['optical_audit'],sha(HOME/run.ID/'summary.json'))
        self.assertEqual(read(BASE/'lock.json'),dict(start=sha(BASE/'start.json'),
                         predictions=sha(BASE/'scores.json')))
        for f,h in self.cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        old = read(HOME/run.ID/'scores.json')
        for g,records in self.rows.items():
            for n,samples in records.items():
                for k,pair in samples.items():
                    for side,item in pair.items():
                        self.assertEqual(item['readable'],side in old[g][n]['errors'][k])
        self.assertEqual(self.summary,dict(analysis.summarize(self.rows,self.cfg),
                         scores=sha(BASE/'scores.json'),lock=sha(BASE/'lock.json')))
        self.assertTrue(self.summary['truth_only'])
        self.assertFalse(self.summary['authority'] or self.summary['qualification'] or self.summary['independent_trials'])

    def test_both_sides_are_distinct(self):
        a = self.summary['stages']['arrival']
        self.assertEqual([a[k] for k in ('ends','readable','solid_nearer','partial','unreadable_with_wall')],
                         [20,0,10,5,5])
        for records in self.rows.values():
            for data in records.values():
                left = data['arrival']['left']
                self.assertEqual((left['metal'],left['depth_count']),(9,9))
                self.assertGreater(left['farthest_mm'],0.)
                self.assertLess(data['arrival']['right']['metal'],9)
        with self.assertRaises(ValueError):
            analysis.summarize(self.rows,dict(self.cfg,truth_only=False))

    def test_projection_and_invalid_depth(self):
        rgb = np.zeros((*eye.SHAPE,3),np.uint8)
        rgb[:,:,:] = [100,110,120]
        z = np.full(eye.SHAPE,.125,np.float32)
        valid = z>0
        point = np.array([0.,0.,.13])
        x = analysis.patch_at((rgb,z,valid),point)
        self.assertEqual((x['metal'],x['depth_count']),(9,9))
        self.assertAlmostEqual(x['median_mm'],5.)
        empty = analysis.patch_at((rgb,z,~valid),point)
        self.assertEqual(empty['depth_count'],0)
        self.assertIsNone(empty['median_mm'])
        with self.assertRaises(ValueError):
            analysis.patch_at((rgb,z,valid),np.array([.12,0.,.13]))


if __name__=='__main__':
    unittest.main()
