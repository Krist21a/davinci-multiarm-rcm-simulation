"""No episode labels, motion calls or simulator needed for the discrepancy gauge."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','learn','analysis','vision')]
import phase4_work_gauge_replay as replay
from phase4_work_gauge_replay import gauge,read,sha


def packet(i,span=11.,angle=.45):
    data = dict(jaw='closed',far_m=[0.,0.,.14],front_m=[0.,0.,.14-.001*span],
                angle=angle,digest=str(i)*64,span_mm=span,bound=True)
    return dict(result=data,ms=20.,late=False)


class WorkGauge(unittest.TestCase):
    def test_terminal_judgment_depends_on_measured_distance(self):
        m = gauge.Gauge()
        first = m.observe(1.,'1'*64,packet(1))
        self.assertEqual(first.mm,0.)
        row = m.observe(1.1,'2'*64,packet(2,11.*4/13))
        self.assertAlmostEqual(row.mm,9.)
        self.assertFalse(m.conflict(1.1,'2'*64,8.999))
        for value in (7.41468,7.60,float('nan'),None,True,10.):
            self.assertTrue(m.conflict(1.1,'2'*64,value))
        self.assertTrue(m.conflict(1.2,'2'*64,9.))
        self.assertTrue(m.conflict(1.1,'1'*64,9.))
        self.assertTrue(m.conflict(1.,'1'*64,0.))

    def test_open_is_not_a_previous_closed_observation(self):
        m = gauge.Gauge()
        m.observe(1.,'1'*64,packet(1))
        open_shot = packet(2)
        open_shot['result'] = dict(jaw='open',span_mm=None,digest='2'*64,bound=True)
        self.assertIsNone(m.observe(1.1,'2'*64,open_shot))
        self.assertTrue(m.conflict(1.,'1'*64,0.))
        self.assertTrue(m.conflict(1.1,'2'*64,0.))
        self.assertAlmostEqual(m.observe(1.2,'3'*64,packet(3,11.*10/13)).mm,3.)
        with self.assertRaises(ValueError):
            gauge.Gauge().observe(1.1,'2'*64,open_shot)

    def test_refusal_latches_and_rejects_inconsistent_geometry(self):
        for issue in ('angle','depth','repeat','older','tag','bound','deadline','nonfinite','inconsistent'):
            m = gauge.Gauge()
            m.observe(1.,'1'*64,packet(1))
            x = packet(2)
            r = x['result']
            stamp,key = 2.,'2'*64
            if issue=='angle':
                r['angle'] += .011
            elif issue=='depth':
                r['far_m'][2] += .0012
                r['front_m'][2] += .0012
            elif issue=='repeat':
                key = r['digest'] = '1'*64
            elif issue=='older':
                stamp = 1.
            elif issue=='tag':
                key = '3'*64
            elif issue=='bound':
                r['bound'] = False
            elif issue=='deadline':
                x['ms'] = 200.0001
            elif issue=='nonfinite':
                r['front_m'][1] = float('nan')
            else:
                r['span_mm'] = 11.4
            with self.subTest(issue=issue),self.assertRaises(ValueError):
                m.observe(stamp,key,x)
            self.assertTrue(m.stopped and m.conflict(1.,'1'*64,0.))
            with self.assertRaises(ValueError):
                m.observe(3.,'3'*64,packet(3))

    def test_historical_scores_and_all_underestimation_controls(self):
        d = ROOT/'validation/task/phase4_work_gauge_v1'
        initial,lock,summary,scores = [read(d/(k+'.json')) for k in ('start','lock','summary','scores')]
        self.assertEqual(sha(d/'summary.json'),'05ee4d9a83e67e510972eb77a385befef53df8a7d69c7d6238cf034c48b6521f')
        self.assertEqual(sha(d/'start.json'),lock['start'])
        self.assertEqual(sha(d/'lock.json'),summary['lock'])
        self.assertEqual(sha(d/'scores.json'),summary['scores'])
        self.assertEqual(sha(replay.HOME/'summary.json'),initial['inputs'])
        self.assertEqual(sha(replay.BIAS),initial['challenge'])
        self.assertEqual(list(lock['files']),[f'{kind}_{s}.json' for kind in ('full','compact')
                                              for s in replay.SLOTS])
        for path,pin in initial['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertTrue(all(summary[k]==v for k,v in replay.summarize(scores).items()))
        self.assertTrue(summary['passed'])
        self.assertEqual((summary['matched'],summary['accurate'],summary['no_open_scalar']),(136,104,32))
        self.assertEqual((summary['terminal'],summary['vetoes']),(16,32))
        self.assertLess(summary['max_error_mm'],.25)
        self.assertFalse(summary['motion_authority'] or summary['qualification'])
        for i,k,value in ((0,'mm',.80001),(-1,'vetoes',1),(0,'compact_ms',200.01),(1,'bound',False),
                          (2,'mm',0.),(3,'equal',False)):
            corrupted = deepcopy(scores)
            corrupted['view_1'][i][k] = value
            with self.subTest(item=i,key=k):
                self.assertFalse(replay.summarize(corrupted)['passed'])


if __name__ == '__main__':
    unittest.main()
