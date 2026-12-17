"""Check column-14 correspondence attribution without permitting any new observation."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_hold_association as study
from phase4_hold_association import HOME,ID,sha,read


class HoldAssociationTest(unittest.TestCase):
    def test_calibration_and_metrics(self):
        xyz = np.zeros((14,24,3))
        xyz[:,:,2] = .1
        xy = study.locations(xyz,(np.eye(3),np.zeros(3)))
        self.assertTrue(np.allclose(xy,[[176.5,160.5]]*4))
        def matrix(x):
            return [[None,None,x,None]]*4
        values = dict(origin=matrix([5.,5.]),track=matrix([6.,5.]),current=matrix([12.,5.]))
        result = study.residual(values,0,np.array([4.,5.]),np.array([5.,5.]))
        self.assertEqual(result['closer'],'flow')
        self.assertEqual((result['flow'],result['flow_delta'],result['gap']),(1.,0.,6.))
        self.assertIsNone(study.residual(dict(values,track=matrix(None)),0,None,None))
        with self.assertRaises(ValueError):
            study.stats([dict(counts=[4,4,2,3,1],rows=[result]*4)])

    def test_archive(self):
        root = HOME/ID
        plan,lock,rows,r = [read(root/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(root/'summary.json'),'d2aeecec915c36a1827ce0a68fc51b0b65743b3107086161e52cd65e1def811c')
        self.assertEqual(lock['start'],sha(root/'start.json'))
        self.assertEqual(plan['parent'],sha(study.BASE/'summary.json'))
        for f,pin in plan['files'].items():
            self.assertEqual(sha(ROOT/f),pin)
        self.assertEqual(r,dict(study.summarize(rows),lock=sha(root/'lock.json'),scores=sha(root/'scores.json')))
        self.assertEqual((r['calls'],r['near']['frames']),(310,207))
        self.assertFalse(r['qualification'] or r['authority'] or r['new_families'])
        bad = deepcopy(rows)
        del bad[study.NAMES[0]]['verify']
        with self.assertRaises(ValueError):
            study.summarize(bad)
        near = r['near']
        self.assertEqual(list(near['counts'].values()),[828,828,798,0,0])
        self.assertEqual(near['closer'],{'flow':828})
        self.assertEqual(near['missing'],0)
        self.assertGreater(near['errors_px']['gap']['median'],4.)
        self.assertLess(near['errors_px']['flow_delta']['maximum'],.74)


if __name__=='__main__':
    unittest.main()
