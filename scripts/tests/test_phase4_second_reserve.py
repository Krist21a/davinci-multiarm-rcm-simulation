"""Only pre-move surface forecasts may modify the second-stroke proposal."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_second_reserve as exp


class SecondReserve(unittest.TestCase):
    def test_two_independent_views(self):
        a = dict(digest='first',error_mm=.43,correction_mm=-.2,accepted=False)
        b = dict(a,digest='second',error_mm=.42,correction_mm=-.3)
        self.assertAlmostEqual(exp.policy.allowance([a,b]),.1)
        self.assertEqual(exp.policy.allowance([dict(a,correction_mm=-.34),b]),.15)
        for x in (dict(b,correction_mm=.25),dict(b,error_mm=.40),dict(b,accepted=True)):
            self.assertEqual(exp.policy.allowance([a,x]),0.)
        for case in ([a],[a,a]):
            with self.assertRaisesRegex(ValueError,'independent'):
                exp.policy.allowance(case)

    def test_previous_calibration(self):
        fit = exp.read(exp.HOME/exp.stage.ID/'fit.json')
        self.assertEqual(exp.policy.NEAR,fit['near'])
        self.assertEqual(exp.live.FIT,fit['staged'])
        self.assertEqual(exp.SHIFT,(0.,.15,.25,.35))

    def test_sealed_study(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'cec4144e31ee87d38e0d7237706f08d9431f699f885bf1e72a907e9b93a3a538')
        self.assertEqual(exp.read(p/'start.json'),exp.plan())
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        s = exp.read(p/'summary.json')
        rows = exp.read(p/'scores.json')
        self.assertEqual(s,dict(exp.summarize(rows),scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        self.assertFalse(s['authority'] or s['qualification'])
        self.assertEqual(s['attempts'],36)
        for case in rows.values():
            if not case:
                continue
            self.assertEqual(tuple(case['results']),exp.MODES)
            for key,entry in case['results'].items():
                self.assertTrue(0.<=entry['retreat_mm']<=.15 and .2<=entry['travel_mm']<=2.)
                self.assertEqual(case['arrived'],bool(entry['arrival']))
                self.assertEqual([v['shift'] for v in entry['tests']],list(exp.SHIFT))
                if entry['retreat_mm']:
                    self.assertNotEqual(key,'baseline')
                    self.assertGreaterEqual(exp.policy.allowance(case['approach']),entry['retreat_mm'])
                expected = (entry['tests'][0]['valid'] and entry['tests'][0]['accepted']
                            and entry['frozen']['passed'] and (not case['arrived'] or entry['arrival']['passed']))
                self.assertEqual(entry['joint'],expected)
        self.assertEqual((s['staged'],s['arrived']),(32,29))
        self.assertEqual([s['methods'][k]['joint'] for k in exp.MODES],[29,32,31])
        self.assertEqual([k for k in exp.MODES if s['methods'][k]['eligible']],['first'])
        self.assertEqual(s['methods']['first']['new_false_accepts'],0)
        self.assertEqual(s['methods']['first']['changed_offsets'],8)
        self.assertEqual(s['methods']['middle']['failed_sweeps_on_changes'],1)
