"""Validate the actual projected training receipt independently of later phases."""
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_projected_batch as batch

PLAN = batch.development.PLAN
RECEIPT = PLAN.parent/'train-summary.json'


class ProjectedTraining(unittest.TestCase):
    def test_frozen_acquisition_optics_and_audit(self):
        self.assertEqual(batch.sha(RECEIPT),'5adb3f1abc011575aa213391f7eeeef300e98f02e29aaa2d33711f8abfe083bd')
        result = batch.read(RECEIPT)
        self.assertTrue(batch.gate(result,'train',batch.sha(PLAN)))
        self.assertIsNone(result['model'])
        self.assertFalse(result['online'] or result['qualification'])
        self.assertNotIn('selection',result)
        self.assertEqual(result['predictions'],'f242be8617e0edb1a0611ccc9915234aae1c71f3df030c46acc7c8cc4e69da11')
        self.assertEqual(result['scoring'],'a26e94f6ce82dd2766fe8e65a1ab70aa788a301e4d212e386a73d07f197273c4')
        self.assertEqual(result['acquisition'],'98b0344c7170891f782d62f81be633874ce290edbce8b439efe403eb80100cf0')

    def test_bilateral_grasp_and_training_denominators(self):
        result = batch.read(RECEIPT)
        m = result['mechanical']
        self.assertEqual(m['support_steps'],384*672)
        self.assertEqual(m['wall_calls'],384*5)
        self.assertEqual(m['wall_calls'],m['wall_correct'])
        self.assertLessEqual(m['worst_review_ms'],200.)
        for arm in ('psm1','psm3'):
            self.assertGreaterEqual(m['minima']['retained'][arm],3)
            self.assertGreaterEqual(m['minima']['min_deep_nodes'][arm],1)
            self.assertGreaterEqual(m['minima']['min_deepest_mm'][arm],2.5)
        self.assertEqual(result['eligible_pairs'],[48]*4)
        self.assertEqual(result['chord_observations'],384*3+192)
        self.assertEqual(result['guide_order'],[.0005,.0001,.0015,None])
        self.assertEqual(set(result['models']),{'current','previous_current'})
        for name,n in [('current',16),('previous_current',48)]:
            model = result['models'][name]
            self.assertEqual(len(model['w']),n)
            self.assertTrue(all(map(math.isfinite,[model['b'],*model['w']])))
        slope,bias = result['line']
        self.assertTrue(.8<=slope<=1.2 and abs(bias)<=1.)


if __name__=='__main__':
    unittest.main()
