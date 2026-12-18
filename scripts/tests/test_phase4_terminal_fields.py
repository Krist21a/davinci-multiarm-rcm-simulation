"""A missing native target or disagreeing evidence cannot produce a new certificate."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_terminal_fields as study
from phase4_terminal_fields import read,sha


class FrozenFields(unittest.TestCase):
    def test_no_fallback_to_unsupported_target(self):
        indices = study.MODES['phase']
        fields = [None]*len(study.SETTINGS)
        for i in indices:
            fields[i] = [9.,8.9,9.1]
        self.assertEqual(study.choose(fields,indices)['index'],study.REFERENCE)
        fields[study.REFERENCE] = None
        self.assertIsNone(study.choose(fields,indices))
        fields[study.REFERENCE] = [9.4,9.3,9.5]
        self.assertIsNone(study.choose(fields,indices))

    def test_cannot_create_a_wider_interval(self):
        fields = [[9.,8.9,9.1]]*len(study.SETTINGS)
        recorded = study.selection(fields)
        for row in recorded['choices'].values():
            self.assertEqual(row['certificate'],fields[row['index']])
        fields[0] = [9.,8.6,9.4]
        with self.assertRaises(ValueError):
            study.selection(fields)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'0751e3d27dbe2a9feb3f235c0f69436ce0e5b5988a74d2424acd51fd564ea850')
        self.assertEqual(sha(root/'lock.json'),'409e6f8bbbef329e4e2d067fc00fba943fc75e110e3b083ec280137062cf3cee')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual(report['eligible'],[])
        self.assertEqual(report['resumed'],22)
        self.assertEqual(report['results']['native']['accepted'],21)
        self.assertEqual(report['results']['phase']['lost'],5)
        self.assertEqual(report['results']['all_fields']['lost'],10)
