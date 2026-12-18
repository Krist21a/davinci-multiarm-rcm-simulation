"""Compare actual activations and distinguish prior cuts from new intact starts."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_reference_counts as study
from phase4_reference_effect import read,sha


class ReferenceEffect(unittest.TestCase):
    def test_reject_missing_visits_and_changed_counts(self):
        rows = read(study.HOME/study.ID/'scores.json')
        visits = next(iter(rows.values()))
        now = visits['pair']['tests']['axis']
        now['changed'] -= 1
        with self.assertRaises(ValueError):
            study.summarize(rows)
        now['changed'] += 1
        visits['pair']['rays'] -= 1
        with self.assertRaises(ValueError):
            study.summarize(rows)
        visits['pair']['rays'] += 1
        visits.popitem()
        with self.assertRaises(ValueError):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'bf5252dfd4b8997beb8dcc5b5e1a28cd5087959646912d7b7f0a9a3cdbacbfa9')
        self.assertEqual(sha(root/'lock.json'),'9f6b18fc0c5a911e0a40184162efc75840d4e200e6a255fdab08271702204af1')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['initial'],report['post']),(4,14))
        self.assertEqual((report['path_points'],report['interior_samples']),(49,45))
        self.assertEqual(report['methods']['axis'],report['methods']['nearest'])
        self.assertEqual(report['methods']['axis']['false_intact'],0)
