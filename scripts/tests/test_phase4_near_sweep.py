"""Compare geometric objectives on static copies. No combination grants motion."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_near_sweep as sweep
import phase4_near_center as center
from phase4_near_sweep import sha,read,reach


class Sweep(unittest.TestCase):
    def test_tool_and_blade_orientations_differ(self):
        model,_,_ = reach.constants()
        bound = sweep.incompatibility(model)
        self.assertTrue(bound['impossible'])
        self.assertLess(bound['cosine_ceiling'],.999)
        self.assertGreater(bound['minimum_blade_deg'],3.50)
        self.assertLess(bound['minimum_blade_deg'],3.51)
        u,v,w = np.eye(3)
        for angle,tool,blade in ((0.,True,False),(4.,True,False),(5.9,False,False),(8.5,False,True)):
            c,s = np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
            pose = np.column_stack((-c*u-s*v,w,c*v-s*u,np.zeros(3)))
            row = sweep.directions(model,pose,u,v)
            self.assertEqual((row['tool'],row['blade']),(tool,blade))
            if tool:
                self.assertLessEqual(row['blade_cos'],bound['cosine_ceiling'])

    def test_centering_uses_full_vector_budget_and_equal_opposite_errors(self):
        u,v,w = np.eye(3)
        start = -.001*v+.000035*u
        for slope in (0.,-.15,.075,.15):
            line = .01*(slope*u+v)
            end,shift = center.centered(start,line,np.zeros(3),u,v)
            entry = end-line*(end@v)/(line@v)
            self.assertAlmostEqual(float(end@u),float(-entry@u),places=12)
            self.assertAlmostEqual(shift,float((end-start)@u)*1000.,places=10)
            self.assertAlmostEqual(float(np.linalg.norm(end-start)),.002999,places=12)
        for line in (-v,.01*u,.01*(v+.3*u)):
            with self.assertRaises(ValueError):
                center.centered(start,line,np.zeros(3),u,v)
        with self.assertRaises(ValueError):
            center.centered(start,.01*v,.01*u,u,v)

    def test_registration_and_refusals_preserve_the_denominator(self):
        for study in (sweep,center):
            home = ROOT/'validation/task'/study.OUT.name
            plan,lock,scores,summary = [read(home/(key+'.json'))
                                        for key in ('start','lock','scores','summary')]
            self.assertEqual(plan,study.design())
            self.assertTrue(all(sha(ROOT/p)==pin for p,pin in plan['sources'].items()))
            self.assertEqual(lock['start'],sha(home/'start.json'))
            self.assertEqual(summary['lock'],sha(home/'lock.json'))
            self.assertEqual(summary['scores'],sha(home/'scores.json'))
            self.assertEqual(summary['geometry'],sweep.incompatibility(reach.constants()[0]))
            result = study.summarize(scores)
            self.assertEqual({k:summary[k] for k in result},result)
            self.assertEqual(summary['negative_controls'],8)
            self.assertFalse(summary['motion'] or summary['new_families'])
            for entry in summary['comparison'].values():
                self.assertEqual(entry['joint'],0)
                self.assertEqual(entry['solved'],8)
            scores[study.SLOTS[0]]['near']['modes']['as_held'] = dict(refused='fixture')
            self.assertEqual(study.summarize(scores)['comparison']['as_held']['solved'],7)
            scores[study.SLOTS[0]].pop('verify')
            with self.assertRaises(ValueError):
                study.summarize(scores)

    def test_exact_three_not_sufficient_for_pass(self):
        def comparison(study):
            return read(ROOT/'validation/task'/study.OUT.name/'summary.json')['comparison']
        plain = comparison(sweep)
        self.assertEqual(plain['as_held']['off_centre'],8)
        self.assertEqual(plain['four_degrees']['exact'],1)
        self.assertEqual(plain['line_aligned']['exact'],8)
        self.assertEqual(plain['line_aligned']['tool'],0)
        shifted = comparison(center)
        self.assertEqual(shifted['as_held']['exact'],0)
        tilt = shifted['four_degrees']
        self.assertEqual(tilt['exact'],8)
        self.assertEqual(tilt['centered'],8)
        self.assertEqual(tilt['off_centre'],0)
        self.assertEqual(tilt['blade'],0)
        self.assertEqual(tilt['joint'],0)


if __name__=='__main__':
    unittest.main()
