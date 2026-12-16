"""Bilateral support, ray selection and sealed historical controls for entry depth."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn','tests')]
import phase4_wall_fit_replay as study
from phase4_wall_fit_replay import fit,sha,read


class Fit(unittest.TestCase):
    def setUp(self):
        x,y = np.meshgrid(np.arange(-23,24),np.arange(-3,5))
        self.u,self.v = x.ravel(),y.ravel()
        self.z = .127+3.e-6*self.u+1.e-5*self.v

    def test_center_ray_depth_under_partial_occlusion(self):
        use = (self.u<=-6)|(self.u>=11)
        z,record = fit.fit(self.u[use],self.v[use],self.z[use],.1269)
        self.assertAlmostEqual(z,.127,places=12)
        self.assertAlmostEqual(record['change_mm'],.1,places=8)
        self.assertEqual(record['samples'],int(use.sum()))

    def test_absent_flank_wrong_depth_and_singular_support(self):
        use = self.u>=-11
        for p in [(self.u[use],self.v[use],self.z[use],.127),
                  (self.u,self.v,self.z+np.where(self.u>0,.0005,0.),.127),
                  (self.u,self.v,self.z,.128),(self.u,self.v*0,self.z,.127),
                  (self.u,self.v,np.where(self.u==3,np.nan,self.z),.127)]:
            with self.assertRaises(ValueError):
                fit.fit(*p)

    def test_unchanged_distance_cutoff(self):
        row = dict(state='near',observed=True,jaw='closed',front_m=[0,0,.128],samples=32,
                   v=[0,1,0],tip_m=[.000401,-.001,.128])
        row['detail'] = dict(front_m=row['front_m'],tip_m=row['tip_m'])
        ideal = np.array([0,-.001,.128])
        score = study.point(row,np.eye(3),np.zeros(3),ideal,ideal)
        self.assertFalse(score['within'])
        self.assertAlmostEqual(score['image_mm'],.401)


class Sealed(unittest.TestCase):
    def setUp(self):
        root = study.HOME/study.ID
        self.root = root
        self.plan = read(root/'start.json')
        self.results = read(root/'scores.json')
        self.grade = read(root/'summary.json')

    def test_sources_coverage_and_controls(self):
        self.assertEqual(sha(study.SPEC),study.PIN)
        self.assertEqual(self.plan['plan'],read(study.SPEC))
        self.assertEqual(self.grade['lock'],sha(self.root/'lock.json'))
        self.assertEqual(self.grade['scores'],sha(self.root/'scores.json'))
        self.assertEqual(read(self.root/'lock.json')['start'],sha(self.root/'start.json'))
        for path,pin in self.plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        for batch,n in zip(self.plan['plan']['inputs'],self.plan['plan']['counts'],strict=True):
            root = study.HOME/batch
            files = read(root/'lock.json')
            self.assertEqual(self.plan['plan']['inputs'][batch],sha(root/'lock.json'))
            rows = [r for r in self.plan['frames'] if r[0]==batch]
            self.assertEqual(len(rows),n)
            self.assertEqual({f'{s}/{t}.npz':pin for _,s,t,pin in rows},
                             {k:v for k,v in files.items() if len(k.split('/'))==2
                              and Path(k).stem in self.plan['plan']['tags']})
        for key,value in study.summary(self.plan,self.results,self.grade['negative']).items():
            self.assertEqual(self.grade[key],value)
        self.assertTrue(self.grade['passed'])
        self.assertFalse(self.grade['authority'] or self.grade['online'] or self.grade['new_families'])

    def test_never_drop_refusal_or_credit_missing_view(self):
        def grade(rows):
            return study.summary(self.plan,rows,self.grade['negative'])
        with self.assertRaises(ValueError):
            grade(self.results[:-1])
        for key,value in [('matched',False),('current',None),('ms',200.001)]:
            rows = deepcopy(self.results)
            rows[0][key] = value
            self.assertFalse(grade(rows)['passed'])
        self.grade['negative']['missing'] = False
        self.assertFalse(grade(self.results)['passed'])


if __name__=='__main__':
    unittest.main()
