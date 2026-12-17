"""Stable full denominators and exact original reference checks in the optical comparison."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_terminal_centre_replay as replay


class TerminalCentre(unittest.TestCase):
    def test_no_fixture_credit(self):
        root = replay.HOME/replay.ID
        self.assertEqual(replay.sha(root/'summary.json'),'78c3214d5ae01ff47d38955b9f12a2f3ea800d33f0e36d4baf4cc1ceb10bf67c')
        self.assertEqual(replay.read(root/'start.json'),replay.registration())
        self.assertEqual(replay.read(root/'lock.json')['start'],replay.sha(root/'start.json'))
        scores = replay.read(root/'scores.json')
        report = replay.summarize(scores)
        self.assertEqual(replay.read(root/'summary.json'),dict(report,scores=replay.sha(root/'scores.json'),
                                                                lock=replay.sha(root/'lock.json')))
        self.assertEqual(report['slots'],12)
        self.assertFalse(report['new_cuts'] or report['authority'] or report['qualification'])
        self.assertEqual(report['chosen'] is not None,report['passed'])
        for case in scores.values():
            if not case:
                continue
            for record in case.values():
                if 'tests' not in record:
                    continue
                if record['passed']:
                    self.assertEqual(record['tests'][0]['lost'],18)
                    self.assertFalse(record['tests'][0]['off_centre'])
        bad = deepcopy(scores)
        value = next(v for case in bad.values() for v in case.values() if v['passed'])
        value['tests'][0]['lost'] = 19
        with self.assertRaises(ValueError):
            replay.summarize(bad)
        with self.assertRaises(ValueError):
            replay.summarize(dict(list(scores.items())[:-1]))
