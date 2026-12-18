from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_fourth_wall as study
from phase4_fourth_wall import read,sha,depth


class NativeFourthWall(unittest.TestCase):
    def test_band_ignores_far_wall_and_refuses_missing_side(self):
        y,x = np.mgrid[0:4,-16:17]
        z = np.where(abs(x)<12,.134,.12)
        wall = np.ones_like(x,dtype=bool)
        def sample(mask):
            return depth.strip(x+2.,y+1.,0.,wall,z,mask,x+960,y+720,
                               np.array([0.,0.,1.]),np.array([0.,0.,.134]),12)
        item = sample(wall)
        self.assertEqual(item['rays'],92)
        self.assertEqual(item['left'],item['right'])
        self.assertAlmostEqual(item['offset_mm'],0.)
        with self.assertRaises(ValueError):
            sample(x>=0)
        with self.assertRaises(ValueError):
            depth.measure([z]*3,{})

    def test_refine_leaves_face_and_far_edge_in_place(self):
        v = np.array([0.,0.,1.])
        o = dict(prefix=7,digest='a',pitch=.88,front=np.zeros(3),v=v)
        m = dict(delta_mm=.07,digest='a')
        r,f = study.refine(o,m,.06)
        np.testing.assert_allclose(o['front']+.006*o['pitch']*v,r['front']+.006*r['pitch']*v)
        np.testing.assert_allclose(o['front']+.001*m['delta_mm']*v,r['front']+.001*f['delta_mm']*v)
        self.assertEqual(m['delta_mm'],.07)
        self.assertAlmostEqual(r['target'][2],.001*(.06+1.5*.87-.10))
        for bad in [dict(m,digest='b'),m]:
            with self.assertRaises(ValueError):
                study.refine(o,bad,.06 if bad!=m else .41)

    def test_reject_missing_or_duplicated_data(self):
        with self.assertRaisesRegex(ValueError,'missing slot'):
            study.summarize({})
        rows = read(study.HOME/study.ID/'scores.json')
        bad = deepcopy(rows)
        shots = bad[study.REFUSAL]['shots']
        shots[1]['digest'] = shots[0]['digest']
        with self.assertRaisesRegex(ValueError,'duplicate exposure'):
            study.summarize(bad)
        rows[study.REFUSAL]['tests'].pop()
        with self.assertRaisesRegex(ValueError,'missing shot or stress'):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'bb87d31ccb0bbf5eb43bc63923a7e20b5425f55b0656f74d561915df26f0baef')
        self.assertEqual(sha(root/'lock.json'),'4a53c099f092b73d7bb13df48eee50bd334e159cc2eb9eb6675f0cb127205227')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['slots'],report['frames']),(72,98))
        self.assertEqual(report['eligible'],[])
        self.assertTrue(report['refusal']['wide'] and report['refusal']['difference'])
        early,late = report['groups'].values()
        self.assertEqual(early['unreadable']+late['unreadable'],8)
        self.assertEqual((early['outside'],late['outside']),(92,151))
        self.assertEqual((early['counts']['original']['dense_false'],late['counts']['original']['dense_false']),(1,0))
        self.assertEqual((early['counts']['wide']['added'],late['counts']['wide']['added']),(1,2))
