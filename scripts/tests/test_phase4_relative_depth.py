"""A shared contour cannot count twice toward depth precision or override a measured veto."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests')]
import phase4_relative_depth as study
from phase4_relative_depth import read,sha,optical


class RelativeDepth(unittest.TestCase):
    def test_one_colour_edge(self):
        p = dict(depth=.130,edge=.05,noise=.00004,slope=-.0001,rays=1900)
        m = optical.combine(p,dict(p,depth=.1301))
        self.assertAlmostEqual(m['depth'],.13005)
        self.assertAlmostEqual(m['sigma'],np.hypot(p['noise']/np.sqrt(2.),p['edge']*p['slope']))
        self.assertAlmostEqual(m['z'],.0001/(np.sqrt(2.)*p['noise']))
        self.assertLess(optical.combine(p,dict(p,noise=.00002))['weight'],.5)
        for update in (dict(noise=0.),dict(edge=.1)):
            with self.assertRaises(ValueError):
                optical.combine(p,dict(p,**update))

    def test_stress_and_coverage(self):
        rows = read(study.HOME/study.ID/'scores.json')
        item = next(t for v in rows.values() if v for t in v['tests'] if not t['valid'])
        item['wide'] = dict(ok=True)
        self.assertNotIn('wide',study.summarize(rows)['candidates'])
        shot = next(s for v in rows.values() if v for s in v['shots'])
        del shot['ranges']['wide']
        item['wide'] = dict(ok=False)
        self.assertNotIn('wide',study.summarize(rows)['candidates'])
        copy = deepcopy(rows)
        del copy[next(iter(copy))]
        with self.assertRaises(ValueError):
            study.summarize(copy)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'9e9e62fabe1cb6f00ac0027718d556e198ff99017581b77c1a2b3f6d60ad9eba')
        self.assertEqual(sha(root/'lock.json'),'074ea5045eaf4867bd54f57e32a9c5ee820b7a6cecf2a70645788ec9e4652c44')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['pairs'],report['shots'],report['invalid']),(26,52,73))
        self.assertEqual(report['candidates'],['wide'])
        last = rows['phase4_visual_resume_v12/probe_3_0']
        self.assertTrue(last['preview']['exact'] and last['preview']['intact'])
        self.assertEqual(last['preview']['lost'],18)
        self.assertTrue(last['tests'][0]['valid'])
        self.assertFalse(last['tests'][0]['current']['ok'])
        self.assertFalse(rows['phase4_visual_resume_v2/probe_1_0']['preview']['exact'])
