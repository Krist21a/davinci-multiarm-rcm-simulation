"""Every executed segment must match exactly, including first-segment rejections."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_reference_segments as study
from phase4_reference_segments import read,sha


class IndependentTrace(unittest.TestCase):
    def test_rejected_second_segment_is_not_observed(self):
        rows = read(study.HOME/study.ID/'scores.json')
        d = next(d for r in rows.values() for d in r.values()
                 if d['trace']['parts'] and d['trace']['parts'][0]['bad'] and d['trace']['parts'][1]['changed'])
        self.assertTrue(study.reconcile(d,d['trace'],None))
        for k in ('rays','changed'):
            d['sampling'][k] += d['trace']['parts'][1][k]
        with self.assertRaises(ValueError):
            study.reconcile(d,d['trace'],None)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'984e9f0675345cc9f0eec3bd62dffba974bd214cf372cf27fc812a58e8f49c17')
        self.assertEqual(sha(root/'lock.json'),'f01363902f2364709bdd3044d3060e3a7a92a1027e90b3e961b8746911f5dd1f')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertTrue(report['verified'])
        self.assertEqual((report['changed'],report['matched'],report['early_exit']),(92,259,21))
