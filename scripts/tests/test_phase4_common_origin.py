"""Verify matched epochs, original trajectory coverage and signed axial differences."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_common_origin as study
from phase4_common_origin import HOME,ROOT,read,sha

P = HOME/study.ID
PIN = '071d98f50109f605e1bc2061bbc174b4e9723afaad9acdc45e3417d05e3828cc'


class CommonOriginTests(unittest.TestCase):
    def test_complete_schedule(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        self.assertEqual(cfg['source'],sha(HOME/study.trial.ID/'audit/summary.json'))
        x = read(P/'scores.json')
        rows = x.pop('rows')
        self.assertEqual(x['ticks'],study.schedule())
        h = sha256((json.dumps(x,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        s = study.summarize(x['ticks'],rows)
        self.assertEqual(dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')),read(P/'summary.json'))
        self.assertEqual([r['n'] for r in s['results'].values()],[9,9])
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        for n,p in rows.items():
            for i,k in enumerate(study.ARMS):
                self.assertEqual(p[k]['outer'],[24*j+(1,22)[i] for j in range(4,8)])
                self.assertTrue(all(0<=u<336 for u in p[k]['ids']))

    def test_changed_reference_fails(self):
        x = read(P/'scores.json')
        for name in study.ARMS:
            bad = deepcopy(x['rows'])
            bad['probe_0_0'][name]['samples']['478']['loaded'][0] += .01
            with self.assertRaises(ValueError):
                study.summarize(x['ticks'],bad)
