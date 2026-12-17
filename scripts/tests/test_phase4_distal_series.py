"""Check immutable development evidence and counterexamples."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_distal_series as study


class Development(unittest.TestCase):
    def test_sealed(self):
        home = study.HOME/study.ID
        self.assertEqual(study.read(home/'start.json'),study.registration())
        self.assertEqual(study.sha(home/'lock.json'),'d32ccc4e5e83e498072f13e96234cc4449cad2aab0ecf3c5cfbd8a2cc45a1dae')
        self.assertEqual(study.sha(home/'summary.json'),'c3ac52a545c8844ae447b3f6583933b9768a2ad163063e2535c70afc41590165')
        report = study.summarize(study.read(home/'scores.json'))
        self.assertEqual(study.read(home/'summary.json'),dict(report,lock=study.sha(home/'lock.json'),
                         scores=study.sha(home/'scores.json')))
        self.assertFalse(report['authority'] or report['qualification'] or report['new_cuts'])
        self.assertEqual([report[x] for x in ('cases','early','eligible','joint','spent')],[4,15,2,2,2])
        self.assertTrue(report['passed'])
        data = study.read(home/'scores.json')
        item = next(r['fifth'] for r in data.values() if 'fifth' in r)
        item['interval'][0] -= .05
        with self.assertRaises(ValueError):
            study.summarize(data)

    def test_selection_before_exposure(self):
        case = dict(tag='closed_secondary',closures=4,mm=9.01,post_mm=9.04,tick=36)
        self.assertTrue(study.live.use(case))
        for change in (dict(tag='open'),dict(tick=35),dict(mm=7.9),dict(post_mm=7.9),
                       dict(closures=3),dict(mm=float('nan'))):
            self.assertFalse(study.live.use(dict(case,**change)))
        self.assertTrue(study.live.use(dict(case,closures=3,mm=7.,post_mm=7.1)))

    def test_coverage(self):
        rows = study.read(study.HOME/study.ID/'scores.json')
        rows.pop(next(iter(rows)))
        with self.assertRaises(ValueError):
            study.summarize(rows)
