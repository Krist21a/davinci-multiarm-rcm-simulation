"""Both ends of the projected blade must be supported by measured optical geometry."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_blade_bisector_replay as replay


class SharedHeading(unittest.TestCase):
    def test_original_eligibility_is_preserved(self):
        scores = replay.read(replay.HOME/replay.ID/'scores.json')
        report = replay.summarize(scores)
        self.assertEqual(report['bisectors']['entry_split'],1)
        self.assertEqual(report['ranks'][report['chosen']][0],report['applicable'])
        self.assertEqual(report['chosen'],'entry_split')
        bad = deepcopy(scores)
        for case in bad.values():
            if case and case['entry_split']['bisector']:
                case['entry_split']['bisector'] = False
        with self.assertRaises(ValueError):
            replay.summarize(bad)

    def test_no_fixture_credit(self):
        root = replay.HOME/replay.ID
        self.assertEqual(replay.sha(root/'summary.json'),'0477f52eff850681db07c22b9651b8a047eaeb1e1ea9992941bb47aa107049bb')
        self.assertEqual(replay.read(root/'start.json'),replay.registration())
        self.assertEqual(replay.read(root/'lock.json')['start'],replay.sha(root/'start.json'))
        scores = replay.read(root/'scores.json')
        report = replay.summarize(scores)
        self.assertEqual(replay.read(root/'summary.json'),dict(report,scores=replay.sha(root/'scores.json'),
                                                                lock=replay.sha(root/'lock.json')))
        self.assertEqual((report['slots'],report['applicable']),(12,11))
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
