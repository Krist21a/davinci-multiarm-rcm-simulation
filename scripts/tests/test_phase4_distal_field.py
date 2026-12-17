"""Check immutable development evidence and counterexamples."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_distal_field as study


class Development(unittest.TestCase):
    def test_sealed(self):
        home = study.HOME/study.ID
        self.assertEqual(study.read(home/'start.json'),study.registration())
        self.assertEqual(study.sha(home/'lock.json'),'814928e71a61ea4911e0edca357dcde550326f8aeb088784720b25651df1fca2')
        self.assertEqual(study.sha(home/'summary.json'),'c047fc64ef7204e1a9e10f48b89f4f7e9e7eb67f619f5ebff33f1d1d8fe9887f')
        report = study.summarize(study.read(home/'scores.json'))
        self.assertEqual(study.read(home/'summary.json'),dict(report,lock=study.sha(home/'lock.json'),
                         scores=study.sha(home/'scores.json')))
        self.assertFalse(report['authority'] or report['qualification'] or report['new_cuts'])
        self.assertEqual([report[x] for x in ('cases','complete','best','max_distal','eligible')],
                         [10,6,0,10,0])
        self.assertEqual(report['selected'],None)

    def test_no_certificate_without_distal_support(self):
        rows = study.read(study.HOME/study.ID/'scores.json')
        next(iter(rows.values()))[0] = [False,9.,8.88,9.12]
        with self.assertRaises(ValueError):
            study.summarize(rows)

    def test_coverage(self):
        rows = study.read(study.HOME/study.ID/'scores.json')
        rows.pop(next(iter(rows)))
        with self.assertRaises(ValueError):
            study.summarize(rows)
