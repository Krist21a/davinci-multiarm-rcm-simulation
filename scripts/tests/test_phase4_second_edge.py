"""The material offset is a separate measurement and cannot repair missing optical evidence."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_second_edge as study
from phase4_second_edge import read,sha,HOME,ID


class EdgeTest(unittest.TestCase):
    def test_optical_veto(self):
        chart = dict(observed=True,remaining_mm=8.65,front_m=[0.,0.,.14],tip_m=[0.,-.006,.14],
                     correction_m=[0.,0.,0.],v=[0.,1.,0.])
        item = dict(bound=True,jaw='closed',chart=chart,landmark=study.eye.work.chart.landmark(chart),
                    stock=dict(origin=[0.,0.,.14],axes=np.eye(3).tolist()))
        offset = np.array([.0,1.2975,.0])
        prediction = study.estimate(item,offset)
        np.testing.assert_allclose(prediction,[.0,.0012975,.14])
        self.assertIsNone(study.estimate(item,offset+.001+np.array([0.,0.,.41])))
        self.assertIsNone(study.estimate(dict(item,stock=None),offset))
        self.assertIsNone(study.estimate(dict(item,jaw='open'),offset))
        self.assertIsNone(study.estimate(dict(item,landmark=None),offset))
        saved = deepcopy(item)
        saved.pop('stock')
        study.compare(dict(item,estimate=prediction),saved,offset)
        with self.assertRaises(ValueError):
            study.compare(dict(item,estimate=None),saved,offset)

    def test_joint_evidence(self):
        folder = HOME/ID
        plan,lock,rows,report = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'52739df74730ba025441c9a38a667b24f5b8a2c22ca8fe0770a2c41f7ac230c7')
        self.assertEqual(lock['start'],sha(folder/'start.json'))
        for f,digest in plan['files'].items():
            self.assertEqual(sha(ROOT/f),digest,f)
        self.assertEqual(report,dict(study.summarize(rows),lock=sha(folder/'lock.json'),
                                     scores=sha(folder/'scores.json')))
        self.assertEqual(report['calls'],92)
        self.assertEqual(report['corroborated'],25)
        self.assertFalse(report['passed'] or report['authority'] or report['qualification'])
        self.assertEqual(report['detected'],85)
        self.assertEqual(report['stable'],30)
        self.assertEqual(report['accurate'],0)
        self.assertEqual(report['functional'],0)
        rows[study.NAMES[0]]['park']['digest'] = 'a'*64
        with self.assertRaises(ValueError):
            study.summarize(rows)


if __name__=='__main__':
    unittest.main()
