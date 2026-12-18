"""Zero-motion subtraction must preserve detector gates, data splits and sealed decisions."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_hold_self_flow as exp
import phase4_hold_self_flow_worker as optical


class Tensor(np.ndarray):
    def float(self):
        return np.asarray(self,float)


class SelfMotion(unittest.TestCase):
    def test_source_grids_are_independent(self):
        def field(value):
            return np.full((1,2,4,5),value).view(Tensor)
        pair = dict(forward=field(6),backward=field(-7),mask=object(),visibility=object())
        current = optical.zeroed(pair,dict(forward=field(1)),dict(backward=field(-3)))
        np.testing.assert_array_equal(current['forward'],5.)
        np.testing.assert_array_equal(current['backward'],-4.)
        self.assertIs(current['mask'],pair['mask'])
        self.assertIs(current['visibility'],pair['visibility'])
        np.testing.assert_array_equal(pair['forward'],6.)
        with self.assertRaisesRegex(ValueError,'grids'):
            optical.zeroed(pair,dict(forward=field(1)),dict(backward=field(0)[:,:,:1]))

    def test_reject_inflated_cycle_support(self):
        log = dict(common=[[True,True]]*4,accepted=[[True,True]]*4,
                   cycle=[[1.5,1.5]]*4,distance=[[4.,4.]]*4)
        gate = dict(reference=[4]*4,current=[4]*4,agreement=[4]*4)
        value = dict(measurement={},facts={},points=[],alignment=10,current=dict(points=[]),filter=gate)
        packet = dict(native=value,calibrated=deepcopy(value),
                      trace=dict(native=log,calibrated=deepcopy(log)))
        exp.verify(packet)
        packet['trace']['calibrated']['cycle'][0] = [1.51,1.]
        with self.assertRaisesRegex(ValueError,'flow gates'):
            exp.verify(packet)
        packet['calibrated']['current']['points'] = [0.]
        with self.assertRaisesRegex(ValueError,'detector'):
            exp.verify(packet)

    def test_sealed_comparison(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'17c2a13111ed53da0b271459fc071ece5b1469391f12d87a2fb18a11da8456eb')
        self.assertEqual(exp.read(p/'start.json'),exp.plan())
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        rows = exp.read(p/'scores.json')
        s = exp.read(p/'summary.json')
        self.assertEqual(s,dict(exp.summarize(rows),scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        t = s['paired']
        self.assertEqual((s['slots'],s['anchors'],s['depth_controls'],t['n']),(24,19,38,271))
        self.assertEqual((t['native']['agree'],t['original']['agree'],t['calibrated']['agree']),(245,266,271))
        self.assertEqual(t['calibrated']['physical'],dict(in_band=271))
        self.assertFalse(t['lost'] or s['authority'] or s['qualification'])
        with self.assertRaisesRegex(ValueError,'cohort'):
            exp.summarize(dict(list(rows.items())[:-1]))
