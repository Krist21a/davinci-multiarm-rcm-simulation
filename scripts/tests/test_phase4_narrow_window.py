"""Preserve original camera coordinates, historical optical outputs and a strict input boundary."""
from pathlib import Path
import math
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_narrow_window as roi
import phase4_narrow_window_replay as replay
import verify_phase4_narrow_window_camera as transfer


class NativeWindow(unittest.TestCase):
    def test_fixed_rays(self):
        w,h,degrees = roi.VIEW
        f = .5*w/math.tan(math.radians(.5*degrees))
        self.assertAlmostEqual(f,roi.FOCAL,places=10)
        for dim,extent,start in zip((h,w),roi.FULL,roi.ORIGIN,strict=True):
            self.assertEqual(dim+2*start,extent)
            # Every pixel centre is on the same calibrated ray within floating point roundoff.
            p = np.arange(dim)+.5
            np.testing.assert_allclose((p-dim*.5)/f,(p+start-extent*.5)/roi.FOCAL,atol=1.e-15,rtol=0.)
        data = np.arange(h*w,dtype=np.float32).reshape(h,w)
        with self.assertRaises(roi.Unreadable):
            roi.Rays(data)
        data.flags.writeable = False
        r = roi.Rays(data)
        self.assertEqual(r.shape,roi.FULL)
        np.testing.assert_array_equal(r[320:1536,426:1920],data[:1216,10:1504])
        np.testing.assert_array_equal(r[[320,1599],[416,2143]],data[[0,-1],[0,-1]])
        for y,x in [(319,416),(320,415),(1600,416),(321,2144),(320,-1),
                    (slice(300,500),416),(slice(320,1601),416),(slice(None),416),(320,4.5)]:
            with self.assertRaises(roi.Unreadable):
                r[y,x]

    def test_empty_input_latches(self):
        observer = roi.Observer()
        h,w = roi.SHAPE
        inputs = (np.zeros((h,w,3),np.uint8),np.zeros((h,w),np.float32),np.zeros((h,w),bool))
        for x in inputs:
            x.flags.writeable = False
        call = observer.observe(inputs)
        self.assertFalse(call['candidate'] or call['bound'])
        self.assertTrue(observer.failed)
        self.assertEqual(call['decision'],'UNKNOWN')
        self.assertEqual(call['digest'],roi.optics.fingerprint(inputs))

    def test_source_and_results(self):
        home = ROOT/'validation/task'/replay.ID
        for p in (home,home/'build'):
            for k,v in replay.read(p/'start.json')['sources'].items():
                self.assertEqual(replay.sha(ROOT/k),v,k)
        build = replay.read(home/'build/summary.json')
        self.assertEqual(build['script'],transfer.previous.sha256(transfer.script()).hexdigest())
        self.assertEqual(build['start'],replay.sha(home/'build/start.json'))
        self.assertEqual(build['cases'],[dict(width=w,height=h,bytes=w*h*7,exact=True,rejected=4)
                                         for w,h in transfer.SIZES])
        result = replay.read(home/'summary.json')
        self.assertEqual(result['lock'],replay.sha(home/'lock.json'))
        self.assertEqual(result['scores'],replay.sha(home/'scores.json'))
        self.assertEqual(replay.read(home/'lock.json')['start'],replay.sha(home/'start.json'))
        data = replay.read(home/'scores.json')
        rows = data['rows']
        for key,value in replay.summarize(rows,data['controls']).items():
            self.assertEqual(result[key],value)
        self.assertFalse(result['authority'] or result['acquisition'] or result['qualification'])
        row = next(iter(rows.values()))
        row['compact_ms'] = 200.01
        self.assertFalse(replay.summarize(rows,data['controls'])['passed'])
        rows.popitem()
        with self.assertRaises(ValueError):
            replay.summarize(rows,data['controls'])


if __name__=='__main__':
    unittest.main()
