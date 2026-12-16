"""Recheck detached station supports, controls, common-setting selection and failures."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_reference as study
from phase4_wide_reference import read,sha,worker


class ReferenceGrid(unittest.TestCase):
    def test_response(self):
        rgb = np.arange(512*512*3,dtype=np.uint8).reshape(512,512,3)
        z = np.linspace(.01,.299,512*512,dtype=np.float32).reshape(512,512)
        for s in set(study.previous.SETTINGS).intersection(study.SETTINGS):
            a = worker.response(rgb,z,s)
            b = study.previous.compact(rgb,z,s)
            for x,y in zip(a,b,strict=True):
                np.testing.assert_array_equal(x,y)
        val = dict(setting=[.50,.2],digest=study.host.optics.fingerprint(worker.response(rgb,z,(.50,.2))),
                   flags=['101101']*5)
        self.assertEqual(study.verify(val,(rgb,z),(.5,.2)),0)
        for k in range(5):
            bad = deepcopy(val)
            bad['flags'][k] = '100101'
            with self.assertRaises(ValueError):
                study.verify(bad,(rgb,z),(.5,.2))
        with self.assertRaises(ValueError):
            study.verify(val,(rgb,z),(.5,.21))

    def test_require_one_common_choice(self):
        self.assertFalse(study.hit(dict(status='UNKNOWN',mm=None,interval=None)))
        self.assertFalse(study.hit(dict(status='BELOW_CERT',mm=3.01,interval=[3.001,3.02])))
        self.assertFalse(study.hit(dict(status='BELOW_CERT',mm=3.81,interval=[2.99,3.82])))
        self.assertTrue(study.hit(dict(status='BELOW_CERT',mm=3.,interval=[2.99,3.01])))
        matrix = {s:dict(hits=3,max_error_mm=.01) for s in study.SETTINGS}
        self.assertEqual(study.rank(matrix),[])
        for s in ((.48,.2),(.49,.2),(.50,.2)):
            matrix[s]['hits'] = 4
        self.assertEqual(study.rank(matrix)[0],(.49,.2))
        self.assertEqual(len(study.neighbors((.38,.30))),2)

    def test_report(self):
        folder = study.HOME/study.ID
        plan,lock,rows,report = (read(folder/(name+'.json')) for name in ('start','lock','scores','summary'))
        self.assertEqual(plan['parent'],sha(study.BASE/'summary.json'))
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        self.assertEqual(plan['settings'],[list(s) for s in worker.CONDITIONS])
        self.assertEqual(plan['factors'],[list(s) for s in worker.FACTORS])
        for k,v in study.summary(rows).items():
            self.assertEqual(report[k],v,k)
        self.assertEqual(report['matched'],52)
        self.assertFalse(report['authority'] or report['new_families'] or report['qualification'])
        self.assertEqual(sum(report['histogram'].values()),533)
        self.assertEqual(sha(folder/'summary.json'),'0920a48994d5c0842fe7aef554a908b1a7501925468664f51eb10ce0ed69b829')
        self.assertIsNone(report['selection'])
        self.assertEqual(report['histogram']['3'],8)
        for name,result in rows.items():
            for point,x in zip(result['probes'],worker.FACTORS,strict=True):
                self.assertEqual(point['before']['setting'],list(x))
                self.assertEqual([e['setting'] for e in point['after']],[list(s) for s in worker.PROBES])
            if name==study.SLOTS[1]:
                self.assertFalse(any(study.hit(e) for e in result['grid']))
                self.assertEqual(sum(e['reason']=='missing_bilateral_entry_or_scale' for e in result['grid']),531)
        first = rows[study.SLOTS[0]]
        first['matched'] -= 1
        with self.assertRaises(ValueError):
            study.summary(rows)


if __name__=='__main__':
    unittest.main()
