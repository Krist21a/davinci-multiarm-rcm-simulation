"""Trajectory maxima should dominate a single well-observed exposure."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_range_transfer as study
from phase4_range_transfer import read,sha


class GapTransfer(unittest.TestCase):
    def test_joint_interval(self):
        def row(error):
            return dict(shots=[dict(actual_mm=1.,ranges={'wide':dict(gap_mm=1.+e,sigma_mm=1.)})
                        for e in (0.,error)])
        training = [row(e) for e in range(1,14)]
        result = study.coverage(training,[row(1),row(13),row(14)],'wide')
        self.assertEqual((result['factor'],result['nominal'],result['calibrated']),(13.,1,2))
        with self.assertRaises(ValueError):
            study.coverage(training[:4],[row(1)],'wide')
        with self.assertRaises(ValueError):
            study.ratios([dict(shots=row(1)['shots'][:1])],'wide')

    def test_overlap_must_match(self):
        rows = deepcopy(read(study.HOME/study.ID/'scores.json'))
        held = read(study.NEW/'scores.json')
        shot = next(v for k,v in rows.items() if k in held and v)['shots'][0]
        shot['actual_mm'] += .003
        with self.assertRaises(ValueError):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'ad1803ce2599989731dd2aa65dfa1e1365268efd9ef4a74bd6e2b75f737c2ce5')
        self.assertEqual(sha(root/'lock.json'),'6bb070f65a0e54b8eb28c4b73d5994e17b058dde03d5cd1437adb5bfd51809e7')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['calibration'],report['overlap'],report['evaluated']),(13,6,26))
        self.assertFalse(report['passed'])
        self.assertGreater(report['stats']['wide']['mae_mm'],report['stats']['current']['mae_mm'])
        self.assertEqual(report['stats']['wide']['false_accepts'],0)
