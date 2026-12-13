"""Independently measured shear from the first shared 50 um transfer."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_shear_check as checker
from phase4_shear_check import live,read,sha


class Shear(unittest.TestCase):
    def test_sealed_measurements(self):
        d = ROOT/'validation/task/phase4_shear_probe_v1'
        self.assertEqual(sha(d/'summary.json'),'6a54687f007f839edbbf11a241432164e8f09e882a6a00992d529527e282dc4c')
        plan,lock,summary = (read(d/(k+'.json')) for k in ('plan','lock','summary'))
        self.assertEqual(summary['plan'],sha(d/'plan.json'))
        self.assertEqual(summary['source'],sha(Path(checker.__file__)))
        self.assertEqual(summary['lock'],sha(d/'lock.json'))
        self.assertEqual(lock['start'],sha(d/'start.json'))
        self.assertEqual(plan['spec'],read(live.SPEC))
        for path,h in {**plan['source'],**plan['mechanical']}.items():
            self.assertEqual(sha(ROOT/path),h,path)
        self.assertTrue(summary['passed'] and not summary['qualification'] and not summary['online'])
        self.assertEqual(len(summary['groups']),4)
        for i,group in enumerate(summary['groups']):
            key = f'family_{i:03d}'
            self.assertEqual(lock['files'][key],sha(d/(key+'.json')))
            self.assertEqual(group['prediction'],lock['files'][key])
            self.assertTrue(group['passed'])
            self.assertEqual(sum(t['matched'] for t in group['pairs']),4)
            self.assertGreaterEqual(min(group['min_node_separation_mm']),.001)
            self.assertEqual(len(group['episodes']),8)
            for r in group['episodes']:
                self.assertTrue(r['passed'] and r['loads_ok'])
                self.assertEqual(r['support']['steps'],672)
                self.assertEqual(len(r['reviews']),5)
                self.assertTrue(all(t['correct'] and t['ms']<=200 for t in r['reviews']))
                for arm,pull in zip(live.ARMS,plan['spec']['preload_um'][i],strict=True):
                    m = r['plateaus'][arm]
                    self.assertLessEqual(m['postload_drift_um'],2)
                    self.assertLessEqual(m['max_error_um'],2)
                    self.assertAlmostEqual(m['along_um'][-1],live.along(pull),delta=2)
                    self.assertAlmostEqual(m['normal_um'][-1],pull,delta=2)

    def test_screen_design(self):
        spec = read(live.SPEC)
        self.assertEqual(spec['development'],sha(live.SUMMARY))
        self.assertEqual(len(spec['preload_um']),4)
        self.assertEqual({tuple(live.along(x) for x in loads) for loads in spec['preload_um']},
                         {(a,b) for a in (-6,6) for b in (-6,6)})
        for x in range(166,200):
            self.assertEqual(live.displacement(.05,x),0.)
            np.testing.assert_allclose([live.displacement(m,x)*1e6 for m in (0.,.05,.1,.15,.2)],
                                       np.array([0.,0.,2.,4.,6.])*(1 if x%2 else -1),atol=1e-12)
        with self.assertRaises(ValueError):
            live.along(201)
        with self.assertRaises(ValueError):
            live.displacement(.21,182)

    def test_three_axis_errors_and_drift(self):
        job = dict(actual_um=dict(psm1=180,psm3=189),along_um=dict(psm1=-6,psm3=6))
        u,v = np.eye(3)[:2]
        tcp = np.zeros((672,2,3,4))
        for i,t in enumerate(((-130,-6,0.),(139,6,0.))):
            tcp[:,i,:,3] = np.minimum(3,np.arange(672)//2)[:,None]*np.array(t)*1e-6/3.
        def adequate(m):
            return all(x['passed'] for x in checker.measured(m,u,v,job).values())
        self.assertTrue(adequate(tcp))
        for step,j,c in ((3,0,0),(5,1,1),(7,1,2),(400,0,1)):
            bad = tcp.copy()
            bad[step,j,c,3] += 2.01e-6
            self.assertFalse(adequate(bad))
        bad = tcp.copy()
        bad[:,:,1,3] = 0.
        self.assertFalse(adequate(bad))
        with self.assertRaises(ValueError):
            checker.measured(tcp,v,v,job)


if __name__=='__main__':
    unittest.main()
