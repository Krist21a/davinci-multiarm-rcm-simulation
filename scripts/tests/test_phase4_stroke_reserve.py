"""Preflight reserve guards and separation from the unreleased evaluation."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_reserve_probe as probe
from run_phase4_reserve_probe import reserve,read,sha


class Reserve(unittest.TestCase):
    def test_live_approach(self):
        proof = ROOT/'validation/task/phase4_reserve_probe_v1'
        self.assertEqual(sha(proof/'summary.json'),'3db9038e3eb5fc20ef47fb8171ceda5f94b334142b188544092b40f0c779444f')
        doc = read(proof/'summary.json')
        self.assertTrue(doc['passed'] and not doc['qualification'] and not doc['online'])
        self.assertEqual(doc['plan'],sha(proof/'plan.json'))
        self.assertEqual(doc['lock'],sha(proof/'lock.json'))
        plan,lock = read(proof/'plan.json'),read(proof/'lock.json')
        self.assertEqual(lock['start'],sha(proof/'start.json'))
        for name,h in {**plan['source'],**plan['mechanical']}.items():
            self.assertEqual(h,sha(ROOT/name),name)
        for i,group in enumerate(doc['groups']):
            name = f'family_{i:03d}'
            self.assertEqual(lock['files'][name],sha(proof/(name+'.json')))
            self.assertEqual(group['prediction'],lock['files'][name])
            self.assertEqual(sum(t['matched'] for t in group['pairs']),4)
            self.assertEqual(len(group['episodes']),8)
            for r in group['episodes']:
                self.assertTrue(r['passed'])
                self.assertEqual(r['support']['steps'],672)
                stroke = r['stroke']
                self.assertLess(stroke['max_gap_um'],50.)
                self.assertLess(stroke['tip_error_um'],50.)
                self.assertEqual(len(stroke['adjustment_um']),14)
                self.assertLessEqual(max(stroke['adjustment_um']),12.5+1e-6)
                self.assertLessEqual(sum(stroke['adjustment_um']),150.+1e-6)
                self.assertLessEqual(stroke['travel_mm'],2.+1e-9)

    def test_replay_no_evaluation(self):
        d = read(probe.HISTORY)
        self.assertEqual(sha(probe.HISTORY),read(probe.SPEC)['replay'])
        self.assertEqual(read(probe.SPEC)['stop'],sha(probe.STOP))
        self.assertFalse(read(probe.STOP)['scoring'])
        self.assertEqual(d['timing'],sha(Path(reserve.__file__)))
        self.assertEqual(d['source'],sha(ROOT/'scripts/analysis/phase4_reserve_replay.py'))
        self.assertEqual(list(d['results']),['train','calibration'])
        for group,n in [('train',384),('calibration',128)]:
            rec = d['results'][group]
            self.assertEqual(rec['episodes'],n)
            self.assertEqual(rec['audit'],read(probe.old.HOME/(group+'-receipt.json'))['audits'][group])
            peaks = rec['maximum']
            self.assertLess(peaks['max_gap_um'],22.)
            self.assertGreater(peaks['before_um'],48.)
            self.assertLess(peaks['travel_mm'],2.)
            self.assertLess(peaks['update_um'],12.5)
            self.assertLess(peaks['sum_um'],150.)

    def test_all_limits_survive_tracking(self):
        zero = np.zeros(3)
        axis = np.array([1.,0.,0.])
        for prior,now,total in [(0.,50.,0.),(95.,110.,.00010),(0.,10.,.000145),(0.,np.nan,0.)]:
            with self.assertRaises(ValueError):
                reserve.adjust(zero,axis*prior/1e6,axis*now/1e6,axis,total)
        later,total = reserve.adjust(zero,zero,axis*49/1e6,axis,0.)
        self.assertAlmostEqual(total,12.5e-6)
        self.assertAlmostEqual(np.linalg.norm(later),total)
        self.assertLessEqual(np.linalg.norm(later+.0019*axis),.002)

    def test_fit_and_reconstruction_agree_and_detect_intervening_expiry(self):
        rng = np.random.default_rng(982)
        axis = np.array([0.,1.,0.])
        for _ in range(128):
            g = np.cumsum(rng.normal(size=(34,14,24,3)),axis=0)*1e-6
            doc,start,commands = reserve.reconstruct(g,axis)
            initial = goal = reserve.measure(g[0],axis)
            total = 0.
            for i,x in zip(range(2,29,2),commands,strict=True):
                goal,total = reserve.adjust(initial,goal,reserve.measure(g[i],axis),axis,total)
                np.testing.assert_allclose(x,goal,rtol=0,atol=1e-12)
            self.assertAlmostEqual(doc['travel_mm'],np.linalg.norm(goal-start)*1e3)
            self.assertAlmostEqual(sum(doc['adjustment_um']),total*1e6)
        g[7] += .0002
        with self.assertRaises(ValueError):
            reserve.reconstruct(g,axis)


if __name__=='__main__':
    unittest.main()
