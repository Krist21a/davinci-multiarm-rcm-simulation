"""Verify bounded tile alignment, all sixteen phases and the unchanged original controls."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_stride as study
from phase4_wide_stride import read,sha,worker


class StrideStudy(unittest.TestCase):
    def test_sealed(self):
        folder = study.HOME/study.ID
        plan,lock,rows,report = (read(folder/(name+'.json')) for name in ('start','lock','scores','summary'))
        self.assertEqual(plan['parent'],sha(study.BASE/'summary.json'))
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        for k,v in study.summary(rows).items():
            self.assertEqual(report[k],v,k)
        self.assertFalse(report['authority'] or report['new_families'] or report['qualification'])
        self.assertEqual(sha(folder/'summary.json'),'71e6d51c8ba4792eba26624e8e34e5d9983212618b379fc6a655261df1e15099')
        self.assertEqual(plan['phases'],list(study.MODES))
        self.assertEqual(plan['measurements'],[list(s) for s in study.MEASURE])
        self.assertEqual(report['matched'],432)
        self.assertEqual(report['total'],6912)
        self.assertEqual(report['histogram']['3'],199)
        self.assertEqual(report['eligible'],0)
        self.assertIsNone(report['selection'])
        first = rows[study.SLOTS[0]][0]
        first['phases'].pop()
        with self.assertRaises(ValueError):
            study.summary(rows)

    def test_exact_phase(self):
        src = np.array([[3,21],[187,196]])
        original = src.copy()
        found = set()
        for mode in study.MODES:
            a,b = worker.aligned(src,mode)
            self.assertEqual(a.tolist(),b.tolist())
            self.assertEqual((a%4).tolist(),list(map(int,mode[1:])))
            self.assertTrue(np.all((a-src[1]>=-2)&(a-src[1]<=1)))
            found.add(tuple(a))
            np.testing.assert_array_equal(src,original)
        self.assertEqual(len(found),16)
        with self.assertRaises(ValueError):
            worker.aligned(src,'p44')
        with self.assertRaises(ValueError):
            worker.aligned(np.zeros_like(src),'p22')

    def test_pair_controls(self):
        xy = [184,196]
        src = np.array([xy,xy])
        event = dict(setting=[.4,.2],digest='d',flags=['111111']*5,status='BELOW_CERT',reason=None,
                     mm=3.,interval=[2.8,3.2])
        trials = {m:dict(origins=worker.aligned(src,m).tolist(),event=deepcopy(event)) for m in study.MODES}
        old = deepcopy(trials['p00'])
        self.assertEqual(len(study.verify(trials,old)['phases']),16)
        for issue in ('origin','result','input'):
            bad = deepcopy(trials)
            if issue=='origin':
                bad['p10']['origins'][0][0] += 4
            elif issue=='result':
                bad['p00']['event']['mm'] += .01
            else:
                bad['p01']['event']['digest'] = 'x'
            with self.subTest(issue=issue),self.assertRaises(ValueError):
                study.verify(bad,old)


if __name__=='__main__':
    unittest.main()
