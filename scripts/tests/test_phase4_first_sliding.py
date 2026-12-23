"""Check saturation, original safety drift and matched contact turnover."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_first_sliding as study
from phase4_first_sliding import HOME,ROOT,read,sha

P = HOME/study.ID
PIN = '383ae2d7aea114b3d56be3fc3d46fb3d8fafc3e61fba5d91510c9fec7fc81b4b'


class FirstSlidingTests(unittest.TestCase):
    def test_complete_schedule(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        self.assertEqual(cfg['source'],sha(HOME/study.reference.ID/'summary.json'))
        x = read(P/'scores.json')
        rows = x.pop('rows')
        self.assertEqual(x['fixed'],study.schedule())
        h = sha256((json.dumps(x,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        s = study.summarize(x['fixed'],rows)
        self.assertEqual(dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')),read(P/'summary.json'))
        self.assertEqual(s['verified_steps'],348)
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        for n,r in s['results'].items():
            self.assertEqual(r['psm3']['first_saturation'],416)
            if n!='probe_1_0':
                self.assertIsNone(r['psm3']['first_loss'])
        a = s['results']['probe_1_0']['psm3']
        self.assertEqual([a[k] for k in ('first_loss','first_add','peak_tick','peak_axial_tick')],
                         [416,418,419,421])
        for r in rows['probe_1_0']['arms']['psm3']:
            if r['t'] in (419,421):
                self.assertLess(abs(r['increment_mm']),1.e-9)

    def test_turnover_and_endpoint_checked(self):
        x = read(P/'scores.json')
        for i,key in ((1,'lost'),(-1,'axial_mm')):
            bad = deepcopy(x['rows'])
            bad['probe_1_0']['arms']['psm3'][i][key][0] += 1
            with self.assertRaises(ValueError):
                study.summarize(x['fixed'],bad)
