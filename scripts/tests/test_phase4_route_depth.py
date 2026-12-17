"""Preserve whole-frame mismatch and require an exact witness at any attributed pixel."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_route_depth as depth
from phase4_route_depth import read,sha,HOME,SLOTS,STUDIES


class DepthWitness(unittest.TestCase):
    def test_report_and_mismatched_pixels(self):
        base = HOME/depth.ID
        report,plan,rows = [read(base/(k+'.json')) for k in ('summary','start','scores')]
        self.assertEqual(sha(base/'summary.json'),'3c3adea4dc008417aace73a2116bc911b75c25c7c0c10d4b9589729db89da3f6')
        self.assertEqual(report['start'],sha(base/'start.json'))
        self.assertEqual(report['scores'],sha(base/'scores.json'))
        self.assertEqual(plan['trace'],sha(depth.BASE/'summary.json'))
        for k,v in plan['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        self.assertEqual(report,dict(depth.summary(rows),start=report['start'],scores=report['scores']))
        self.assertEqual([report[k] for k in ('frames','exact_frames','paths','rays','matched_rays')],
                         [8,0,16,197,197])
        self.assertEqual(len(report['failed']),3)
        self.assertEqual([r['pixel'] for r in report['failed']],[[635,478],[634,480],[634,480]])
        self.assertTrue(all(r['kind']=='negative' and abs(r['noise_mm'])<2.
                            and abs(r['witness_minus_expected_mm'])<2. and r['difference_mm']< -2.
                            for r in report['failed']))
        bad = deepcopy(rows)
        p = bad[STUDIES[1].ID][SLOTS[3]]['paths']['calibrated'][-1]
        p['matched'] = False
        with self.assertRaises(ValueError):
            depth.summary(bad)
        p.update(witness_mm=None,noise_mm=None,witness_minus_expected_mm=None)
        self.assertEqual(depth.summary(bad)['matched_rays'],196)
        p['allowed'] = not p['allowed']
        with self.assertRaises(ValueError):
            depth.summary(bad)

    def test_match_is_local(self):
        obs = read(depth.BASE/'observations.json')['calibrated'][STUDIES[1].ID][SLOTS[3]]
        sites = depth.original.sites(obs)
        z = np.zeros((512,512),dtype=np.float32)
        for item in sites:
            x,y = item['sample']
            z[y-224,x-384] = item['measured']
        valid = np.ones_like(z,bool)
        valid[480-224,634-384] = False
        trace = depth.decompose(obs,z,z,[('miss',None)]*len(sites),valid)
        rejected, = [p for p in trace if not p['allowed']]
        self.assertIsNone(rejected['noise_mm'])
        self.assertFalse(rejected['matched'])
        self.assertEqual(rejected['pixel'],[634,480])
        z[480-224,634-384] += .0001
        with self.assertRaises(ValueError):
            depth.decompose(obs,z,z,[('miss',None)]*len(sites),valid)


if __name__=='__main__':
    unittest.main()
