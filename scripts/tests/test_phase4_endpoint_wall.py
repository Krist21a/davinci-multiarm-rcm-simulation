"""Check immutable development evidence and counterexamples."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_endpoint_wall_replay as study


class Development(unittest.TestCase):
    def test_sealed(self):
        home = study.HOME/study.ID
        self.assertEqual(study.read(home/'start.json'),study.registration())
        self.assertEqual(study.sha(home/'lock.json'),'c9100f0e1230dde93c76416a0e7b053e8bd1b48a61412d8f3aefe3d4d7f86f9b')
        self.assertEqual(study.sha(home/'summary.json'),'73d3426594f44764493b5227ebf1a082e7bad72791f22e4a490a17c962f6095b')
        report = study.summarize(study.read(home/'scores.json'))
        self.assertEqual(study.read(home/'summary.json'),dict(report,lock=study.sha(home/'lock.json'),
                         scores=study.sha(home/'scores.json')))
        self.assertFalse(report['authority'] or report['qualification'] or report['new_cuts'])
        self.assertEqual([report[k] for k in ('complete','partial','correct','rejected')],[6,4,0,30])
        self.assertFalse(report['passed'])

    def test_invalid_interval(self):
        data = study.read(study.HOME/study.ID/'scores.json')
        first = next(iter(data.values()))
        first['modes'][study.CHOICE] = dict(status='TARGET_CERT',mm=9.,interval=[8.49,9.1])
        with self.assertRaises(ValueError):
            study.summarize(data)

    def test_coverage(self):
        rows = study.read(study.HOME/study.ID/'scores.json')
        rows.pop(next(iter(rows)))
        with self.assertRaises(ValueError):
            study.summarize(rows)
