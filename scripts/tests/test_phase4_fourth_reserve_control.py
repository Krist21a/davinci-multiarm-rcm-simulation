"""Distinguish the two executed allocations from the V7 retrospective comparison."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_fourth_reserve_control as study
from phase4_fourth_reserve_control import read,sha


class ReserveControl(unittest.TestCase):
    def test_active_case_and_replay(self):
        self.assertEqual(list(study.allocations()),[study.CONTROL,'phase4_visual_resume_v15/probe_3_0'])
        r = deepcopy(read(study.HOME/study.ID/'scores.json'))
        r['tests'][str(r['picks']['middle'])]['tests'][0]['exact'] = False
        with self.assertRaisesRegex(ValueError,'native outcome'):
            study.summarize(r)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'44909987593d8ca44e805a62ccb7d528b4d0b3467614adbf39aa7dec438e7221')
        self.assertEqual(sha(root/'lock.json'),'62e09813c513622e8162e20fb6004a1c19c26908b1914a8b0d8cb12d8a4a8890')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual(report['eligible'],[])
        self.assertEqual((report['activations'],report['unexecuted_reallocation']),(2,1))
        self.assertEqual(report['totals']['furthest']['displaced'],12)
        self.assertEqual(report['totals']['middle']['displaced'],8)
        self.assertFalse(report['authority'] or report['qualification'])
