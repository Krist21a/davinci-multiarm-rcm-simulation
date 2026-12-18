from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_fourth_precision as study
from phase4_fourth_precision import camera,read,sha


class FourthPrecision(unittest.TestCase):
    def test_rereading_pixels_does_not_create_information(self):
        ids = np.arange(32)
        a,b,c = [camera.information(i,1.,.04) for i in
                 (ids,np.repeat(ids,3),np.r_[ids,np.zeros(32,dtype=int)])]
        self.assertEqual(a['wall_sigma_mm'],b['wall_sigma_mm'])
        self.assertEqual(a['gain'],b['gain'])
        self.assertGreater(c['gain'],b['gain'])
        self.assertAlmostEqual(a['wall_sigma_mm'],.5/np.sqrt(32))
        self.assertAlmostEqual(a['sigma_mm']**-2,a['wall_sigma_mm']**-2+.04**-2)
        for ids,p,z in [(ids,.5,.04),(ids,1.,0.),(ids[:23],1.,.04),(ids,1.,np.nan)]:
            with self.assertRaises(ValueError):
                camera.information(ids,p,z)

    def test_no_bypass_and_no_spoofed_gain(self):
        rows = read(study.HOME/study.ID/'scores.json')
        altered = deepcopy(rows)
        selected = next(v for v in altered.values() if v and v['shots'][0]['value'])
        selected['shots'][0]['value']['gain'] = 1.
        with self.assertRaisesRegex(ValueError,'inconsistent precision'):
            study.summarize(altered)
        rows[study.REFUSAL]['tests'][0]['profile'] = True
        with self.assertRaisesRegex(ValueError,'different control or bypass'):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'8b6ee744e221d006734d62381636ece5c05176f640727a6b009815f274ffba64')
        self.assertEqual(sha(root/'lock.json'),'b0831b6570daa3f428a0a14345fa61e8a3de128fc7a1bb7c6b0176c79e5e8c37')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertFalse(report['eligible'])
        self.assertTrue(report['refusal']['precision'] and report['refusal']['both'])
        early,late = report['groups'].values()
        self.assertEqual((early['pairs'],late['pairs'],late['covered']),(10,39,72))
        self.assertEqual(late['hidden'],late['shots'])
        self.assertEqual(late['counts']['precision']['lost'],0)
        self.assertEqual(late['counts']['precision']['added'],2)
        self.assertEqual(late['counts']['both']['lost'],4)
