"""Check the actual observation pair separately from counterfactual terminal sweeps."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_fourth_staged as study
from phase4_fourth_staged import read,sha


class TerminalPlacement(unittest.TestCase):
    def test_incomplete_or_altered(self):
        with self.assertRaisesRegex(ValueError,'missing placement'):
            study.summarize({})
        rows = read(study.HOME/study.ID/'scores.json')
        target = rows['phase4_visual_resume_v15/probe_3_0']
        self.assertFalse(target['observed']['permitted'])
        bad = deepcopy(rows)
        v = bad['phase4_visual_resume_v15/probe_3_0']['observed']
        v['permitted'] = True
        with self.assertRaisesRegex(ValueError,'wrong refusal'):
            study.summarize(bad)
        v['permitted'] = False
        v['frames'][1]['digest'] = v['frames'][0]['digest']
        with self.assertRaisesRegex(ValueError,'staging pair'):
            study.summarize(bad)

    def test_original_physical_receipts(self):
        for name,pin in study.PINS.items():
            self.assertEqual(sha(study.HOME/name/'lock.json'),pin)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'efdc3a1fb2f34d4cc88808e8a6ad621124b36f4efc9abb3b8ba6b91e09df22b8')
        self.assertEqual(sha(root/'lock.json'),'ecf5290c7412326cd024bb7101cfe025383df66ebce9db4545f48ed32a5b7645')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['slots'],report['pairs']),(8,7))
        self.assertEqual(report['failed_checks'],{'phase4_visual_resume_v15/probe_3_0':[[495,'wall_pose']]})
        self.assertEqual(report['post_move']['intact'],14)
        self.assertEqual(report['post_move']['exact'],14)
        self.assertFalse(report['authority'] or report['qualification'])
