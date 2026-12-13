"""Refuse mechanical summaries that no longer back the sealed batch."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
import phase4_narrow_receipt as rc


class Receipt(unittest.TestCase):
    def setUp(self):
        control = rc.read(rc.live.PROOF/'summary.json')
        move = rc.read(rc.live.PROOF/'refresh.json')
        for ep in control['episodes']:
            ep['opening'] = move['checks'][ep['name']]
        self.items = [dict(episodes=control['episodes'],pairs=control['pairs'],loads_ok=True)]

    def test_original_fixture(self):
        facts = rc.mechanical(self.items)
        self.assertEqual(facts['families'],1)
        self.assertEqual(facts['pairs'],4)
        self.assertEqual(facts['wall_calls'],facts['wall_correct'])
        self.assertEqual(facts['wall_calls'],40)
        self.assertEqual(facts['support_steps'],672*8)
        self.assertLess(facts['peak']['residual_um'],50.)

    def test_reject_partial_or_unsafe_record(self):
        for key,value in [('pre_um',50.),('residual_um',50.),('step_mm',2.01),('adjust_um',12.51)]:
            changed = deepcopy(self.items)
            changed[0]['episodes'][0]['opening'][key] = value
            with self.assertRaises(ValueError):
                rc.mechanical(changed)
        for key,value in [('min_deep_nodes',1),('retained',2),('min_deepest_mm',2.49)]:
            changed = deepcopy(self.items)
            changed[0]['episodes'][2]['support'][key]['psm1'] = value
            with self.assertRaises(ValueError):
                rc.mechanical(changed)
        self.items[0]['episodes'].pop()
        with self.assertRaises(ValueError):
            rc.mechanical(self.items)


if __name__=='__main__':
    unittest.main()
