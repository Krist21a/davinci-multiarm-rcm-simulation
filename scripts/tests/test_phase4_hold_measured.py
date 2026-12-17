"""Prove that the direct depth location preserves the paired veto and all other stations."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_hold_measured as experiment
from phase4_hold_measured_worker import measured
from test_phase4_hold_local import verify


class ObservedTest(unittest.TestCase):
    def test_preserve_veto(self):
        old = np.arange(32).reshape(4,4,2)
        target = old+50
        valid = np.ones((4,4),bool)
        valid[2,2] = False
        out = measured(old,target,valid)
        np.testing.assert_array_equal(out[:,[0,1,3]],old[:,[0,1,3]])
        np.testing.assert_array_equal(out[2,2],old[2,2])
        np.testing.assert_array_equal(out[[0,1,3],2],target[[0,1,3],2])
        self.assertFalse(np.shares_memory(out,old))
        one = dict(points=[None]*4,current={'points':[None]*4},measurement={},facts={},
                   filter=dict(cycle=[4]*4,depth=[4,0,2,0]))
        other = deepcopy(one)
        other['flow_depth'] = one['filter']['depth']
        other['filter']['depth'][2] = 3
        experiment.compare(other,one)
        other['filter']['cycle'][2] = 3
        with self.assertRaises(ValueError):
            experiment.compare(other,one)

    def test_depth_centre_replay(self):
        rows,r = verify(self,experiment,'e419d052e24b9773b5eefca03783dacacc0be79ad2eec927de3ff8d5024fc7e5')
        self.assertTrue(r['endpoint'])
        self.assertFalse(r['available'])
        self.assertEqual(r['first_stop'],dict(advanced=16,complete=18,interrupted=2))
        self.assertEqual(r['near_verified'],191)
        self.assertEqual(r['stages']['advanced']['actions'],dict(missing=16,in_band=18))
        self.assertTrue(all(v['mismatches']==0 and v['max_ms']<=200. for v in r['stages'].values()))
        self.assertEqual(list(r['column14'].values()),[828,828,812,812,778])
        changed = rows[experiment.NAMES[0]]['advanced']
        changed['counts']['agreement'][2] -= 1
        with self.assertRaises(ValueError):
            experiment.summarize(rows)


if __name__=='__main__':
    unittest.main()
