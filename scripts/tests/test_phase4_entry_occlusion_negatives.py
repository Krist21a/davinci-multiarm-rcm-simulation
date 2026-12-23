"""Stress controls cannot claim independent trials or convert missing rays to successes."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_entry_occlusion_negatives as study
from phase4_entry_occlusion_negatives import HOME,BASE,sha,read

P = HOME/study.ID
PIN = '4151055981152ea8c5f8c3c1c9ec4e87ef6b9db93edb11bb5d06f3fecf80d8d6'


class EntryControls(unittest.TestCase):
    def test_stress_evidence(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        self.assertEqual(study.plan(study.PIN),read(P/'start.json'))
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=sha(P/'scores.json')))
        rows,prior = [read(p/'scores.json')['rows'] for p in (P,BASE)]
        s = study.summarize(rows,prior)
        self.assertEqual(read(P/'summary.json'),dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json'),
                                                    parent=sha(BASE/'summary.json')))
        self.assertEqual(len(rows),234)
        self.assertEqual(s['negative'],702)
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        for k in study.MASK:
            self.assertEqual(s['results'][k]['samples'],83)
        h = next(h for h,v in rows.items() if 'same_depth' in v)
        fresh = deepcopy(rows[h])
        fresh['same_depth']['digest'] = fresh['reference']['digest']
        with self.assertRaises(ValueError):
            study.summarize({**rows,h:fresh},prior)
        del fresh['same_depth']
        with self.assertRaises(ValueError):
            study.summarize({**rows,h:fresh},prior)
        fresh = deepcopy(rows[h])
        fresh['missing_skin']['positive']['candidate'] = True
        fresh['missing_skin']['equal'] = False
        self.assertEqual(study.summarize({**rows,h:fresh},prior)['false_positive'],
                         s['false_positive']+int(not rows[h]['missing_skin']['positive']['candidate']))
