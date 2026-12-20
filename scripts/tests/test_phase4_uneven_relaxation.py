"""The three methods share the same disturbance, cut pose, timing and total travel."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_uneven_relaxation as study
from phase4_uneven_relaxation import HOME,ROOT,read,sha


class UnevenRelaxationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = HOME/study.ID
        cls.rows = read(cls.p/'scores.json')
        cls.cfg = read(cls.p/'start.json')

    def test_common_path_and_travel(self):
        schedule = self.cfg['schedule']
        u = np.array([1.,0.,0.])
        initial = np.stack([np.eye(3,4)]*2)
        initial[1,0,3] = .02
        for levels in study.LEVELS.values():
            for method in study.MODES:
                steps = study.moves(schedule,levels,method)
                self.assertEqual([x[0] for x in steps],[x[0] for x in schedule])
                mm = np.array(steps)[:,1:]*1.e6
                self.assertLessEqual(abs(mm).max(),50.+1.e-10)
                self.assertTrue((mm[:30]<0.).all() and (mm[30:]>0.).all())
                np.testing.assert_allclose(mm[:30].sum(0),-np.array(levels))
                self.assertAlmostEqual(mm.sum(),-100.)
                restored = levels if method=='independent' else np.full(2,np.mean(levels))
                reserve = [50.,50.] if method=='equal' else [0.,100.]
                np.testing.assert_allclose(mm[30:].sum(0),np.subtract(restored,reserve))
                path = study.poses(initial,u,steps,method)
                self.assertEqual(path.shape,(234,2,3,4))
                np.testing.assert_equal(path[:,:,:,:3],np.broadcast_to(initial[:,:,:3],path[:,:,:,:3].shape))
                for tick,travel in ((414,-np.array(levels)),(587,mm.sum(0))):
                    actual = (path[tick-354,:,:,3]-initial[:,:,3])@u
                    np.testing.assert_allclose(actual*[-1.e6,1.e6],travel,atol=1.e-8)

    def test_reject_unregistered_moves(self):
        schedule = self.cfg['schedule']
        for levels,mode in (([1500,900],'reserve'),([1500,1000],'oracle')):
            with self.assertRaises(Exception):
                study.moves(schedule,levels,mode)
        change = deepcopy(schedule)
        change[0][1] *= 1.01
        with self.assertRaises(Exception):
            study.moves(change,[1000,1500],'equal')
        steps = study.moves(schedule,[1000,1500],'reserve')
        steps[1][0] -= 1
        with self.assertRaises(Exception):
            study.poses(np.stack([np.eye(3,4)]*2),np.array([1.,0.,0.]),steps,'reserve')

    def test_common_controls_and_seals(self):
        p,cfg = self.p,self.cfg
        s = read(p/'summary.json')
        self.assertEqual(sha(p/'summary.json'),'dd6de3ab2c98308110d1c394b5c06589b751d92563c970bebf5d10c0e7b2a323')
        self.assertEqual(sha(p/'scores.json'),s['scores'])
        self.assertEqual(sha(p/'lock.json'),s['lock'])
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertEqual(cfg['pins'],study.PINS)
        for group,pin in study.PINS.items():
            self.assertEqual(sha(HOME/group/'summary.json'),pin)
        for k,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/k),h)
        controls = read(HOME/study.ref.ID/'scores.json')
        for n,r in self.rows.items():
            self.assertEqual(r['origin'],controls[n]['origin'])
        self.assertEqual(cfg['modes'],list(study.MODES))
        self.assertEqual(cfg['gates'],list(study.GATES))
        report = study.summarize(self.rows,cfg)
        self.assertEqual(report,{k:s[k] for k in report})
        self.assertEqual([s[k] for k in ('comparisons','controls','origins')],[48,8,3])
        self.assertEqual([s['results'][k]['passed'] for k in study.MODES],[0,0,16])
        self.assertEqual(s['optical_screen_um'],[300,500])
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])

    def test_reject_relabelled_comparisons(self):
        for key,bad in [('disturbed',None),('dead',[]),('end',586),('before',False),('min_deep',1),
                        ('max_slip_mm',.15)]:
            data = deepcopy(self.rows)
            data['probe_0_0']['profiles']['left_300']['independent'][key] = bad
            with self.subTest(key=key),self.assertRaises(Exception):
                study.summarize(data,self.cfg)


if __name__=='__main__':
    unittest.main()
