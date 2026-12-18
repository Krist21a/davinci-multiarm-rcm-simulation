"""Every changed closed pose must correspond to a tested travel allocation."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_terminal_interval_replay as first
import phase4_terminal_interval_v2_replay as second
from phase4_terminal_interval_v2_replay import allocation,read,sha


class TerminalAllocation(unittest.TestCase):
    def test_constant_travel(self):
        start = np.zeros(3)
        end = np.array([.0003,.00195,0.])
        for mode,upper in [('split',16),('restage',32)]:
            for i in range(upper):
                a,b,trim = allocation.segment(start,end,1.8,mode,i/32.)
                self.assertAlmostEqual(np.linalg.norm(b-a)*1000.,1.8)
                self.assertAlmostEqual(np.linalg.norm(a-start)*1000.,trim*i/32.)
                self.assertAlmostEqual(np.linalg.norm(b-end)*1000.,trim*(1.-i/32.))
        for mode,f in [('split',.75),('restage',-1.),('shorten',0.)]:
            with self.assertRaises(ValueError):
                allocation.segment(start,end,1.8,mode,f)

    def test_both_comparisons(self):
        for module,pin,lock in [(first,'930e63ae350bb082335d950e10f79b701346d381aae7fdd6faf35c71b1ac93c2','3faf648b09d01a1a1e5e984ada7e7e338011b0d9222c59afcf853a9e4d0c87dc'),
                                (second,'a84961135ad0a3c57865278f61da0370ac9cacbf32323340cf83ae64b7f34b49','8a4fd69ccd8ce8c125572a37c43311ae7239ed449fd5cafccecb61d1fe61413b')]:
            root = module.HOME/module.ID
            self.assertEqual(sha(root/'summary.json'),pin)
            self.assertEqual(sha(root/'lock.json'),lock)
            self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
            self.assertEqual(module.registration(),read(root/'start.json'))
            rows = read(root/'scores.json')
            report = module.summarize(rows)
            self.assertEqual(read(root/'summary.json'),dict(report,lock=lock,scores=sha(root/'scores.json')))
            self.assertFalse(report['authority'] or report['qualification'])
            self.assertEqual(report['stats']['baseline']['passed'],19)
            self.assertEqual(report['passed'],module is second)
        self.assertEqual(report['chosen'],'furthest')
        self.assertEqual(report['stats']['furthest'],dict(planned=20,passed=20,robust=70))
        case = rows['phase4_visual_resume_v7/probe_0_0']
        self.assertEqual(case['furthest']['original'],'restage')
        self.assertEqual(case['keep_start']['tests'][0]['lost'],17)
        self.assertTrue(all(x['exact'] for x in case['furthest']['tests']))
        bad = deepcopy(rows)
        same = next(r for r in bad.values() if r and r['baseline']['passed'])
        same['middle']['tests'][0]['lost'] = 17
        with self.assertRaises(ValueError):
            second.summarize(bad)
