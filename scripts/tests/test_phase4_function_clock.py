"""An intact historical deadline and a separate, fail-closed stationary computation."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_function_clock as study
from phase4_function_clock import clock,read,sha,HOME,ID


class FunctionalTimeTest(unittest.TestCase):
    def test_timing_does_not_supply_geometry(self):
        ok = dict(encoder_mm=.4,entrance_mm=.4)
        self.assertTrue(clock.geometry(ok,200.)['strict'])
        self.assertEqual(clock.geometry(ok,209.28),
                         dict(functional=True,strict=False,ms=209.28,timely_200_ms=False))
        self.assertFalse(clock.original.valid(ok,209.28))
        for bad in (dict(ok,encoder_mm=.401),dict(ok,entrance_mm=.401),None):
            for t in (5.,500.):
                self.assertFalse(clock.geometry(bad,t)['functional'])
        for invalid in (0,-1.,True,float('inf'),float('nan')):
            with self.assertRaises(ValueError):
                clock.geometry(ok,invalid)

    def test_delayed_frame_still_needs_exact_readback(self):
        digest = 'a'*64
        q,jaws = [0.]*6,[.5,.5]
        ticket = dict(stamp=4.,steps=177,serial=8,exposures=[str(i)*64 for i in range(8)],
                      review=['8'*64,'9'*64])
        sample = dict(stamp=4.15,digest='b'*64)
        guard = dict(ordinary=sample,work=[sample.copy()])
        call = dict(ms=250.,late=True,result=dict(digest=digest,jaw='open',bound=True,
                                                 observed=True,width=16,samples=300))
        parts = [10000000]*3+[260000000]+[10000000]*2
        row = dict(steps=180,stamp=4.15,q=q,jaws=jaws,digest=digest,call=call,parts_ns=parts,
                   shutter=dict(serial=9,sensor=17,stamp=4.15),ms=sum(parts)*1.e-6,
                   decision=dict(encoder_mm=.02,entrance_mm=.10))
        def check(r,now=4.15):
            return clock.observation(r,'open',ticket,17,q,jaws,now,180,guard)
        self.assertTrue(check(row)['functional'])
        self.assertFalse(check(row)['strict'])
        self.assertFalse(check(dict(row,decision=None))['functional'])
        for bad in (dict(row,stamp=4.16),dict(row,q=[.1]*6),dict(row,ms=1.),
                    dict(row,call=dict(call,late=False)),dict(row,digest='9'*64),
                    dict(row,shutter=dict(row['shutter'],serial=10))):
            with self.assertRaises(ValueError):
                check(bad)
        guard['work'][0]['digest'] = 'c'*64
        with self.assertRaises(ValueError):
            check(row)

    def test_preserve_real_trips(self):
        folder = HOME/ID
        plan,rows,report = [read(folder/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'fc5ce163da7cdc69954d8a76c879eb91d6f983d5ae6d999de4cf1edddd8eea8d')
        for f,digest in plan['files'].items():
            self.assertEqual(sha(ROOT/f),digest,f)
        self.assertEqual(report,dict(study.summarize(rows),start=sha(folder/'start.json'),
                                     scores=sha(folder/'scores.json')))
        self.assertEqual(report['excursions'],98)
        self.assertEqual(report['excursions_timely'],0)
        self.assertEqual(report['verified_bites'],46)
        self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
        stage = report['stages']['opening']
        self.assertEqual((stage['n'],stage['functional'],stage['strict']),(47,46,45))
        self.assertEqual(stage['only_late'],['phase4_inward_review_v1/probe_0_0'])
        failed = rows[stage['only_late'][0]]
        self.assertEqual(failed['closures'],0)
        self.assertIsNone(failed['arrival'])
        self.assertFalse(rows['phase4_aligned_review_v1/probe_2_0']['opening']['functional'])
        failed['opening']['strict'] = True
        with self.assertRaises(ValueError):
            study.summarize(rows)


if __name__=='__main__':
    unittest.main()
