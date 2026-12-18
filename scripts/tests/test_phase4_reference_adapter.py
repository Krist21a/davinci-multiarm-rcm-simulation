"""Verify actual reader transport, never promote a post-cut exposure to an intact reference."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_reference_adapter as study
from phase4_reference_adapter import read,sha


class ReferenceAdapter(unittest.TestCase):
    def test_one_negative_or_missing_attempt_fails(self):
        rows = read(study.HOME/study.ID/'scores.json')
        v = next(r['second'] for r in rows.values() if 'second' in r)
        v['raw'] = 'UNCUT'
        self.assertFalse(study.summarize(rows)['passed'])
        del rows[next(iter(rows))]
        with self.assertRaises(ValueError):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'d6ff43c85142d8d4187236ff012c19b5630a9fe0e80a96536ee094ef53afae43')
        self.assertEqual(sha(root/'lock.json'),'2cff0c1dc56287531e1204f1dda069efd2614ce34474c23abee967074b770437')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertTrue(report['passed'])
        self.assertEqual(sum(g['intact'] for g in report['groups'].values()),92)
        self.assertEqual(sum(g['post'] for g in report['groups'].values()),167)
        self.assertFalse(report['qualification'] or report['authority'])
