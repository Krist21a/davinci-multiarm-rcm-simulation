"""A simultaneous ruler must account for both sides and report unreadable frames."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_terminal_flanks as study
from phase4_terminal_flanks import read,sha


class FlankRuler(unittest.TestCase):
    def test_common_magnification_and_side_conflict(self):
        def sample(x):
            return dict(height=2.*x,length_mm=x)
        r = dict(centre=[sample(4.),sample(4.)],flanks=[sample(13.),sample(13.)])
        values = study.estimate(r,0.)
        for v in values.values():
            self.assertAlmostEqual(v['mm'],9.)
        r['flanks'][0] = sample(9.)
        for v in study.estimate(r,0.).values():
            self.assertIsNone(v['mm'])

    def test_missing_observation(self):
        self.assertEqual(study.estimate({},.003),dict(angular=None,chord=None))
        with self.assertRaisesRegex(ValueError,'missing frame'):
            study.summarize({})

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'1fcc351bf611e4836332f80f102b9b041c8de20e5c1f95cdbf96104297935168')
        self.assertEqual(sha(root/'lock.json'),'6bdb77fac5bb756a1b60d6d55cc86e133fc40b58c93e13c4048bc7dd9e4062d2')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['full'],report['partial'],report['resumed']),(28,4,22))
        self.assertEqual(report['measurable'],23)
        self.assertEqual(report['stats']['angular']['high'],1)
        self.assertEqual(report['stats']['chord']['lost'],14)
        self.assertEqual(report['eligible'],[])
        self.assertFalse(report['authority'] or report['qualification'])
