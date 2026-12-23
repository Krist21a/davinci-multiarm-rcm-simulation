"""Verify the registered paired comparison and per-request limits."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_right_onset_audit as study
from phase4_right_onset_audit import HOME,ROOT,read,sha

P = HOME/study.ID
PIN = 'd9d67ef732785f0690e629b604607f0be99913dd0a5fc5386eca9b5fca5907e1'


class RightOnsetTests(unittest.TestCase):
    def test_complete_schedule(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        self.assertEqual(cfg['source'],sha(HOME/study.previous.ID/'summary.json'))
        seq = study.schedule()
        h = sha256((json.dumps(dict(seq=seq),allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        rows = read(P/'scores.json')['rows']
        s = study.summarize(rows)
        self.assertEqual(dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')),read(P/'summary.json'))
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        for n in rows:
            ref = read(HOME/study.previous.ID/'summary.json')['results'][n]['psm3']
            self.assertAlmostEqual(s['details']['original']['residual'][n]['peak_mm'],ref['safety_mm'])
        bad = deepcopy(rows)
        bad['probe_0_0']['uniform']['ideal']['samples'].pop()
        with self.assertRaises(ValueError):
            study.summarize(bad)

    def test_dose_and_timing(self):
        base = read(HOME/study.trial.ID/'audit/scores.json')
        for row in base.values():
            p = row['observation']['allocation']['estimate']
            old = study.motion.baseline(p)
            for k in ('uniform','ramp'):
                steps = study.motion.steps(p,k)
                self.assertEqual([a for a,(l,r) in steps],[a for a,(l,r) in old])
                self.assertEqual([l for a,(l,r) in steps],[l for a,(l,r) in old])
                self.assertEqual(steps[24:],old[24:])
                self.assertAlmostEqual(sum(r for a,(l,r) in steps[:12])*1000.,p['mm'][1]/3.)
                self.assertAlmostEqual(sum(r for a,(l,r) in steps)*1000.,p['mm'][1]-.1)
                self.assertTrue(all(0.<r<=.00005 for a,(l,r) in steps))
                self.assertTrue(steps[0][1][1]<old[0][1][1])
            with self.assertRaises(ValueError):
                study.motion.steps(p,'unknown')
