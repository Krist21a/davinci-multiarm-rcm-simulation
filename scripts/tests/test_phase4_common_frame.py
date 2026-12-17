"""Check immutable development evidence and counterexamples."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_common_frame_replay as study


class Development(unittest.TestCase):
    def test_sealed(self):
        home = study.HOME/study.ID
        self.assertEqual(study.read(home/'start.json'),study.registration())
        self.assertEqual(study.sha(home/'lock.json'),'2dc3c4fa8f359d3b8c53790b88b091dfd2e2c3158570b8a42c7ebfc162820bd4')
        self.assertEqual(study.sha(home/'summary.json'),'2ba7262970a5de0c4fea6819a084174753aa318c16c260ddc557c38870da2307')
        report = study.summarize(study.read(home/'scores.json'))
        self.assertEqual(study.read(home/'summary.json'),dict(report,lock=study.sha(home/'lock.json'),
                         scores=study.sha(home/'scores.json')))
        self.assertFalse(report['authority'] or report['qualification'] or report['new_cuts'])
        self.assertEqual((report['fallback'],report['exact'],report['displaced']),(1,3,3))
        self.assertFalse(report['passed'])
        body = study.read(home/'scores.json')
        candidate = next(c for c in body.values() if c['fallback'])
        self.assertEqual(candidate['tests'][0]['prefix'],8)
        candidate['passed'] = True
        with self.assertRaises(ValueError):
            study.summarize(body)

    def test_coverage(self):
        rows = study.read(study.HOME/study.ID/'scores.json')
        rows.pop(next(iter(rows)))
        with self.assertRaises(ValueError):
            study.summarize(rows)
