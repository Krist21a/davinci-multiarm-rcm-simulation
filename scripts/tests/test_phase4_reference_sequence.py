"""Do not invent a continuation or mutate a previously observed post-cut measurement."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_reference_sequence as study
from phase4_reference_sequence import read,sha


class SequenceReplay(unittest.TestCase):
    def test_missing_or_changed_trajectory(self):
        for missing in (False,True):
            rows = read(study.HOME/study.ID/'scores.json')
            series = next(r for r in rows.values() if 'second' in r)
            if missing:
                del series['second']
            else:
                series['second']['same_wide'] = False
            with self.assertRaises(ValueError):
                study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'159568e22319625820cbda03634a13b849e869536b055506a5bf9ea47488802c')
        self.assertEqual(sha(root/'lock.json'),'26ed1d54951da4b5adb5a0ebcc75d44e34756af4ca1adfa102cfc629a6cb00a8')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertTrue(report['passed'])
        self.assertEqual(sum(d['posts'] for d in report['counts'].values()),25)
        self.assertEqual(sum(d['gained'] for d in report['counts'].values()),1)
