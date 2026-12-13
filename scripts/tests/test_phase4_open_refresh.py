"""Reject overtravel and stale targets even on a mechanical preflight."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
from run_phase4_open_refresh import STOP,SPEC,base,refresh


class BoundedRefresh(unittest.TestCase):
    def test_failure_is_not_replaced(self):
        self.assertEqual(base.sha256(STOP),json.loads(SPEC.read_bytes())['stop'])
        stop = json.loads(STOP.read_bytes())
        self.assertEqual(len(stop['earlier']),18)
        self.assertFalse(stop['complete'] or stop['fit'] or stop['evaluation'])
        self.assertTrue(all(not x['eligible'] for x in stop['cases'].values()))
        failed = [x['diagnostic'] for x in stop['cases'].values() if x['status']=='rejected']
        self.assertEqual(len(failed),4)
        self.assertTrue(all(x['stale_um']>=50 and x['residual_um']<50 and x['step_um']<=2000 for x in failed))

    def test_stale_before_refresh_is_rejected(self):
        v = np.array([1.,0.,0.])
        for x in (50.,70.,float('nan')):
            with self.assertRaises(ValueError):
                refresh(np.zeros(3),x/1e6*v,v)

    def test_no_extrapolation_or_added_open_travel(self):
        v = np.array([0.,1.,0.])
        rng = np.random.default_rng(732)
        for _ in range(512):
            point = rng.normal(size=3)
            d = rng.normal(size=3)
            opened = point+d/np.linalg.norm(d)*rng.uniform(0,49.999)*1e-6
            target,row = refresh(point,opened,v)
            self.assertLessEqual(row['step_mm'],2.+1e-9)
            self.assertLessEqual(row['adjust_um'],12.5+1e-6)
            self.assertLessEqual(np.linalg.norm(target-opened),np.linalg.norm(opened-point)+1e-12)
        target,_ = refresh(np.zeros(3),.00004*v,v)
        np.testing.assert_allclose(target,0.,atol=1e-12)


if __name__=='__main__':
    unittest.main()
