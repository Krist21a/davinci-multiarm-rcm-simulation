"""A unique optical contour may suggest framing, never a 3D or cutting certificate."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_field_contour_replay as review
from phase4_field_contour_replay import eye,read,sha,ROOT
from test_phase4_view_feedback import frame,RIG


def synthetic(columns):
    rgb = np.zeros((960,1280,3),np.uint8)
    depth = np.full(rgb.shape[:2],.12,np.float32)
    for x in columns:
        rgb[365:453,x:x+8] = [112,116,128]
    return rgb,depth,depth>0.


class Framing(unittest.TestCase):
    def test_missing_ambiguous_and_foreground(self):
        view = frame(tool=False)
        for columns in ([],[621,654]):
            with self.assertRaisesRegex(ValueError,'unique'):
                eye.contour(synthetic(columns),view)
        pixels = synthetic([639])
        pixels[1][:] = .035
        with self.assertRaisesRegex(ValueError,'unique'):
            eye.contour(pixels,view)
        with self.assertRaisesRegex(ValueError,'invalid optical'):
            eye.contour((*pixels[:2],~pixels[2]),view)

    def test_only_one_fresh_request(self):
        view = frame(tool=False)
        blade = eye.contour(synthetic([639]),view)
        self.assertEqual(blade['tip_px'],[640.,452.])
        pair = [dict(blade=blade)]*2
        context = ((.5,-1.,.08),np.eye(3),np.zeros(3))
        def result(ref,now,samples):
            return review.suggest(RIG,ref,now,samples,context)
        blocked = frame(tool=False,obstacle=True)
        self.assertEqual(result(view,view,pair),dict(status='STATIONARY'))
        self.assertEqual(result(view,blocked,pair)['mode'],'parallax')
        for samples in (pair[:1],pair+[pair[0]],[dict(blade=None),pair[0]],[pair[0],dict(blade=None)]):
            self.assertEqual(result(view,blocked,samples)['status'],'HOLD')
        self.assertEqual(result(blocked,view,pair)['status'],'HOLD')
        self.assertIsNone(view['tool_uv'])

    def test_wrong_way_and_oversized(self):
        request = dict(status='REQUEST',mode='tracking',delta_deg=[-.5,0.],predicted_gain_px=5.)
        def evaluate(**kw):
            return review.evaluate('view_bias',dict(request,**kw),(.5,-1.,.08),(3.,0.,.08))
        self.assertFalse(evaluate()['matched'])
        self.assertTrue(evaluate(delta_deg=[1.,0.])['matched'])
        for invalid in (dict(delta_deg=[1.,1.]),dict(status='CONFIRM'),dict(predicted_gain_px=0.)):
            with self.assertRaises(ValueError):
                evaluate(**invalid)

    def test_sealed_development_replay(self):
        folder = review.exp.HOME/review.ID
        self.assertEqual(sha(folder/'summary.json'),'45fc63ef4c0840349f8d1a19422c41c52eefe93e5e814c76b654579c45d7a12f')
        self.assertEqual(read(folder/'lock.json'),review.replay.lock(folder))
        start = read(folder/'start.json')
        self.assertEqual(start['source'],sha(review.BASE/'summary.json'))
        self.assertEqual(start['physical'],sha(review.exp.HOME/review.exp.ID/'lock.json'))
        for name,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        rows = read(folder/'scores.json')
        report = review.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
                                                        scores=sha(folder/'scores.json')))
        self.assertEqual([report[k] for k in ('samples','found','enclosed','consistent')],[12]*4)
        self.assertEqual((report['requests'],report['matched']),(3,4))
        self.assertFalse(any(report[k] for k in ('actual_moves','active_recoveries','authority','qualification')))
        raw = read(review.BASE/'observations.json')
        for name,r in read(folder/'predictions.json').items():
            self.assertEqual([x['digest'] for x in r['frames']],[x['digest'] for x in raw[name]['frames']])
            self.assertEqual(r['first']['status'],rows[name]['status'])
            self.assertEqual(r['first'].get('delta_deg'),rows[name].get('delta_deg'))
        rows[review.SLOTS[0]]['frames'].pop()
        with self.assertRaises(ValueError):
            review.summarize(rows)
