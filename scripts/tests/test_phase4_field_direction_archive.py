"""Recompute locked paired orientation comparisons without depending on external trajectories."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_direction_archive as study
from phase4_field_direction_archive import HOME,ROOT,read,sha,MODES

WORK = HOME/study.ID
PIN = 'ee2cc281228b3875a45f20df06366ffa3398d10edc808333abf07560cd80f13c'


class ArchiveDirections(unittest.TestCase):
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
            scores=sha(WORK/'scores.json'),parent=sha(HOME/study.study.ID/'summary.json')))
        self.assertEqual(cfg['source'],sha(HOME/study.study.ID/'summary.json'))
        self.assertEqual(cfg['groups'],study.GROUPS)
        for k,h in study.GROUPS.items():
            group = HOME/k
            summary = read(group/'resume/summary.json')
            self.assertEqual(sha(group/'resume/summary.json'),h)
            self.assertEqual(sha(group/'resume/scores.json'),summary['scores'])
            self.assertEqual(sha(group/'lock.json'),summary['physical'])
            self.assertEqual(sha(group/'resume/lock.json'),summary['lock'])
        self.assertEqual(report['slots'],64)
        self.assertEqual(report['pairs']+report['missing'],64)
        self.assertEqual(report['pairs'],report['unique_images'])
        for result in report['results'].values():
            self.assertEqual(len(result['verified'])+len(result['refused'])+
                             len(result['false_plan']),report['pairs'])

    def test_two_actual_snapshots(self):
        data = read(WORK/'scores.json')
        rows,reviews = data['rows'],data['reviews']
        n = next(k for k in rows if rows[k])
        changed = deepcopy(rows)
        changed[n]['digests'][1] = changed[n]['digests'][0]
        with self.assertRaises(ValueError):
            study.summarize(changed,reviews)
        reviews[n]['tests']['pair'].pop()
        with self.assertRaises(ValueError):
            study.summarize(rows,reviews)
