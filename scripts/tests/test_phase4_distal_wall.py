"""Check immutable development evidence and counterexamples."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_distal_wall as study


class Development(unittest.TestCase):
    def test_sealed(self):
        home = study.HOME/study.ID
        self.assertEqual(study.read(home/'start.json'),study.registration())
        self.assertEqual(study.sha(home/'lock.json'),'24c5c7293901feb597e3139b36196a2c8ddee2374c22fb84d8e9e9d979e25001')
        self.assertEqual(study.sha(home/'summary.json'),'185b749f209c473bb82d037c97c03d8e721c511565c41066c9f34cf04e648602')
        report = study.summarize(study.read(home/'scores.json'))
        self.assertEqual(study.read(home/'summary.json'),dict(report,lock=study.sha(home/'lock.json'),
                         scores=study.sha(home/'scores.json')))
        self.assertFalse(report['authority'] or report['qualification'] or report['new_cuts'])
        self.assertEqual([report[x] for x in ('cases','complete','best','max_distal','eligible')],
                         [10,6,6,10,20])
        self.assertEqual(report['selected'],[0.85,0.2,"p00","fixed_face"])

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
