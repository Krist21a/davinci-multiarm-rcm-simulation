"""Check concentric sensor projections and separate framing from foreground clearance."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_parked_aperture as study
from phase4_parked_aperture import HOME,ROOT,read,sha

P = HOME/study.ID
PIN = '6f1b2944d5cd9c146f26fb782ad45312d65507992ca8ebe2685540ec2b7556b9'


class ParkedApertureTests(unittest.TestCase):
    def test_complete_schedule(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        self.assertEqual(cfg['source'],sha(HOME/study.parent.ID/'summary.json'))
        x = read(P/'scores.json')
        rows = x.pop('rows')
        h = sha256((json.dumps(x,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        s = study.summarize(x['forecast'],rows)
        self.assertEqual(dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')),read(P/'summary.json'))
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        self.assertEqual(s['exposures'],9)
        old,new = s['counts']['work'],s['counts']['full']
        self.assertEqual([old['tip_and_bank'],old['segment_and_bank'],old['with_foreground']],[9,6,0])
        self.assertEqual([new['tip_and_bank'],new['segment_and_bank'],new['with_foreground']],[9,9,2])
        for n in ('probe_0_0','probe_1_0'):
            shot = rows[n][-1]
            pad = x['forecast'][n][-1]['pad']
            self.assertLess(shot['edge']['work'],pad)
            self.assertGreater(shot['edge']['full'],pad)
            self.assertGreater(shot['separation'],pad+study.EXTRA)
        bad = deepcopy(rows)
        bad['probe_0_0'][2]['edge']['work'] = 1000.
        with self.assertRaises(ValueError):
            study.summarize(x['forecast'],bad)

    def test_focal_ratio_and_extreme_pixel_centres(self):
        center = study.optical.CENTER
        ratio = study.optical.FOCAL/study.work.FOCAL
        for h,w in study.LENSES.values():
            self.assertAlmostEqual(study.margin([center],(h,w)),ratio*(min(h,w)-1.)/2.)
            for axis,extent in enumerate((w,h)):
                q = center.copy()
                q[axis] += ratio*(extent-1.)/2.
                self.assertAlmostEqual(study.margin([q],(h,w)),0.)
                q[axis] += 1.
                self.assertAlmostEqual(study.margin([q],(h,w)),-1.)
