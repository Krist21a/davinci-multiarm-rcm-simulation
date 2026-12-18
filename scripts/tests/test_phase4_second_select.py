"""A frozen sweep cannot compensate for the loss of a staged position check."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_second_select_replay as study
from phase4_second_select_replay import policy,sha,read


class OpticalSelection(unittest.TestCase):
    def test_pre_adjustment_evidence(self):
        b = policy.METAL_MM
        self.assertEqual(policy.select([b,b],'mean'),'original')
        self.assertEqual(policy.select([.5*b,2*b],'mean'),'length')
        self.assertEqual(policy.select([.5*b,2*b],'both'),'original')
        self.assertEqual(policy.select([2*b,2*b],'both'),'length')
        self.assertEqual(policy.select([-.01,.3],'mean'),'original')
        for v in ([float('nan'),b],[b],[-.41,.1]):
            with self.assertRaises(ValueError):
                policy.select(v,'both')
        with self.assertRaises(ValueError):
            policy.select([b,b],'truth')

    def test_every_slot_and_lost_pass(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'beedcc4594bb21c563953e817e31746274bfb976347c3478358602f1a1cbac45')
        self.assertEqual(sha(root/'lock.json'),'51445b514c0922962d3031bc0dee24eeb06ece3ed9c101d1e1ea285b1c0393cb')
        self.assertEqual(read(root/'start.json'),study.registration())
        self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
        rows = read(root/'scores.json')
        stats = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(stats,lock=sha(root/'lock.json'),
                         scores=sha(root/'scores.json')))
        self.assertEqual((stats['slots'],stats['placements'],stats['arrivals']),(36,34,33))
        self.assertFalse(stats['authority'] or stats['qualification'] or stats['passed'])
        self.assertIsNone(stats['chosen'])
        self.assertEqual(stats['stats']['both']['lost'],3)
        self.assertEqual(stats['stats']['length']['exact'],33)
        bad = deepcopy(rows)
        e = next(v for v in bad.values() if v)
        e['choices']['mean']['errors_mm'][0] += .01
        with self.assertRaises(ValueError):
            study.summarize(bad)
        bad = deepcopy(rows)
        case = next(v for v in bad.values() if v and not v['scores'])
        case['scores'] = next(v['scores'] for v in bad.values() if v and v['scores'])
        with self.assertRaises(ValueError):
            study.summarize(bad)
