"""Recompute locked paired orientation comparisons without depending on external trajectories."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_direction as study
from phase4_field_direction import HOME,ROOT,read,sha,MODES

WORK = HOME/study.ID
PIN = '380151a014cbd09026b7c08c500bcc505b879c316aff121651f6d5150e44b08e'


class RemoteDirections(unittest.TestCase):
    def test_evidence(self):
        self.assertEqual(sha(WORK/'summary.json'),PIN)
        cfg = read(WORK/'start.json')
        for k,v in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        data = read(WORK/'scores.json')
        reviews = data.pop('reviews')
        h = sha256((json.dumps(data,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(WORK/'lock.json'),dict(start=sha(WORK/'start.json'),predictions=h))
        report = study.summarize(data['rows'],reviews)
        self.assertFalse(report['authority'] or report['qualification'] or report['active_recovery']
                         or report['independent_trials'] or report['complete_cuts'])
        self.assertEqual(read(WORK/'summary.json'),dict(report,lock=sha(WORK/'lock.json'),
            scores=sha(WORK/'scores.json'),parent=sha(HOME/study.parent.ID/'summary.json')))
        self.assertEqual(cfg['source'],sha(HOME/study.parent.ID/'lock.json'))
        self.assertEqual(cfg['baseline'],sha(HOME/study.parent.ID/'summary.json'))
        for key in ('window','native'):
            stats = read(HOME/study.parent.ID/'summary.json')['results'][key]
            self.assertEqual(report['results'][key]['latest']['verified'],
                             [k for k,v in stats['post'].items() if v])
            self.assertEqual(len(report['results'][key]['latest']['false_plan']),stats['false_plan'])

    def test_never_change_position_or_skip_snapshot(self):
        data = read(WORK/'scores.json')
        rows,reviews = data['rows'],data['reviews']
        n = next(k for k,r in rows.items() if r['native']['candidates']['pair']['eligible'])
        for key in ('pair','anchored'):
            changed = deepcopy(rows)
            changed[n]['native']['candidates'][key]['target'][0] += .0001
            with self.assertRaises(ValueError):
                study.summarize(changed,reviews)
        reviews[n]['native']['pair'].pop()
        with self.assertRaises(ValueError):
            study.summarize(rows,reviews)

    def test_stale_direction(self):
        v = dict(digest='a'*64)
        with self.assertRaises(ValueError):
            study.axis.orient([v,v],{},'pair')
        for mode in MODES:
            self.assertFalse(study.axis.candidate([],[],{},None,None,None,None,mode)['eligible'])
