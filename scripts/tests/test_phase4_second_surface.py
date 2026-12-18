"""The second sweep and the closed confirmation must succeed together."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_second_surface_replay as study
from phase4_second_surface_replay import dual,sha,read


class SecondSurface(unittest.TestCase):
    def test_between_observed_targets(self):
        for error in [-.18,-.01,0.,.025,.16]:
            for method in dual.MODES[2:]:
                delta = dual.correction(error,.06,method)
                self.assertLessEqual(delta,max(error,0.))
                self.assertGreaterEqual(delta,min(error,0.))
        self.assertEqual(dual.correction(.12,.05,'midpoint'),.06)
        self.assertEqual(dual.correction(.12,.05,'bounded'),.05)
        for args in ((np.nan,.05,'midpoint'),(.2,.16,'bounded'),(.41,.01,'bounded'),(.1,.05,'other')):
            with self.assertRaises(ValueError):
                dual.correction(*args)

    def test_current_image_only(self):
        o = dict(digest='a',v=np.array([0.,1.,0.]),tip=np.zeros(3),front=np.array([0.,.001,0.]))
        m = dict(digest='a',rays=1200,difference_mm=.08)
        fit = dict(material=.03,metal=.06)
        tip,front = dual.corrected(o,m,fit,o['tip'])
        np.testing.assert_allclose(1000.*tip,[0.,-.06,0.])
        np.testing.assert_allclose(1000.*front,[0.,1.05,0.])
        for wrong in (dict(digest='b'),dict(rays=1199),dict(difference_mm=.6),dict(error='missing')):
            with self.assertRaises(ValueError):
                dual.corrected(o,dict(m,**wrong),fit,o['tip'])
        with self.assertRaises(ValueError):
            dual.corrected(o,m,fit,o['front'])

    def test_all_observations_and_counterexamples(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'3e85b5d8d574d4b0bff77164ba545158d5848ac3a76bc0fd81407d1c9ac329c1')
        self.assertEqual(sha(root/'lock.json'),'4b758ddd0ee913ad56cf3da94f191f5ec2dbe4f7299ea585debb709f983cd85f')
        self.assertEqual(sha(root/'fit.json'),'169510ffdcd3c1c1e000cc7bdced93ac14ea6a29d107d4847cb8bcfd4f007fd0')
        self.assertEqual(study.registration(),read(root/'start.json'))
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        rows = read(root/'scores.json')
        summary = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(summary,lock=sha(root/'lock.json'),
                         scores=sha(root/'scores.json')))
        self.assertEqual(summary['frames'],136)
        self.assertFalse(summary['qualification'] or summary['authority'])
        self.assertEqual(summary['stats']['original_raw']['both'],29)
        bad = deepcopy(rows)
        case = next(v for v in bad.values() if v and v['arrived'])
        case['results']['original']['tests'].pop()
        with self.assertRaises(ValueError):
            study.summarize(bad)
        case['results'] = deepcopy(next(v for v in rows.values() if v and v['arrived'])['results'])
        case['errors'][0]['digest'] = case['errors'][1]['digest']
        with self.assertRaises(ValueError):
            study.summarize(bad)
        self.assertTrue(summary['passed'])
        self.assertEqual(summary['chosen'],'midpoint_dual')
        choice = summary['stats'][summary['chosen']]
        self.assertEqual((choice['ready'],choice['both'],choice['outside'],choice['false_accepts']),
                         (34,33,62,0))
        changed = deepcopy(rows)
        tests = [t for x in changed.values() if x for t in x['results']['midpoint']['tests']]
        next(t for t in tests if not t['valid'])['dual'] = True
        self.assertNotEqual(study.summarize(changed)['chosen'],'midpoint_dual')
