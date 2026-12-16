"""A projection is never an executed approach. Keep both tool-frame conventions visible."""
from pathlib import Path
import sys
import unittest
from copy import deepcopy

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_closed_alignment as alignment
from phase4_closed_alignment import MODES,KEYS,SLOTS,geo,reach,axes,read,sha


class ClosedAlignment(unittest.TestCase):
    def test_position_does_not_override_tool_axis_error(self):
        front = np.array([0.,.001,0.])
        u,v,_ = np.eye(3)
        for angle in (0.,4.9,5.1,8.5):
            c,s = np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
            x,z = -c*u-s*v,c*v-s*u
            pose = np.column_stack((x,np.cross(z,x),z,np.zeros(3)))
            row = axes(pose,front,u,v)
            self.assertAlmostEqual(row['hinge_deg'],angle,places=5)
            self.assertEqual(row['error_mm'],0.)
            self.assertEqual(row['ok'],angle<=5.)

    def test_lateral_and_depth_guards_are_independent(self):
        u,v,w = np.eye(3)
        pose = np.column_stack((-u,w,v,np.zeros(3)))
        for x,y,expected in [(0.,1.,True),(.279,1.,True),(.281,1.,False),
                             (0.,.599,False),(0.,1.401,False),(.25,.65,False)]:
            trial = axes(pose,.001*np.array([x,y,0.]),u,v)
            self.assertEqual(trial['ok'],expected)

    def test_registered_kinematics_expose_the_pivot_offset(self):
        model,limits,_ = reach.constants()
        q = np.array([2.,-1.6,.012,-.12,-.25,.035])
        pose = model.pose(q)
        u,v,_ = geo.aligned_basis(model,pose)
        front = pose[:,3]+.001*v
        initial = q.copy()
        initial[2] -= .002
        def solve(mode):
            return alignment.project(mode,model,limits,initial,front,u,v)
        kept = solve('setback_orientation')
        self.assertLess(kept['visible']['error_mm'],.001)
        self.assertFalse(kept['visible']['ok'])
        self.assertLess(kept['pivot_cross_mm'],.001)
        self.assertGreater(kept['visible']['hinge_deg'],8.)
        with self.assertRaises(ValueError):
            solve('best')

    def test_missing_alignment_cannot_reduce_denominator(self):
        ok = dict(visible=dict(ok=True),mechanical=dict(ok=True,hinge_deg=0.,lateral_mm=0.,error_mm=0.),
                  pivot_cross_mm=0.,ms=1.)
        data = {n:{k:{m:deepcopy(ok) for m in MODES} for k in KEYS} for n in SLOTS}
        self.assertTrue(all(r['passed'] for r in alignment.summarize(data).values()))
        data[SLOTS[0]][KEYS[0]] = None
        self.assertTrue(all(not r['passed'] for r in alignment.summarize(data).values()))
        data.pop(SLOTS[0])
        with self.assertRaises(ValueError):
            alignment.summarize(data)

    def test_measured_projection_proof_is_offline_only(self):
        home = ROOT/'validation/task'/alignment.ID
        regs = read(home/'start.json')
        lock = read(home/'lock.json')
        result = read(home/'summary.json')
        self.assertEqual(lock['start'],sha(home/'start.json'))
        self.assertEqual(lock['prior'],sha(ROOT/'validation/task'/alignment.experiment.ID/'lock.json'))
        self.assertEqual(result['lock'],sha(home/'lock.json'))
        self.assertEqual(result['scores'],sha(home/'scores.json'))
        self.assertEqual(result['comparison'],alignment.summarize(read(home/'scores.json')))
        self.assertFalse(result['online'] or result['authority'] or result['new_families'])
        self.assertTrue(all(sha(ROOT/k)==v for k,v in regs['sources'].items()))
        self.assertFalse(result['comparison']['setback_orientation']['passed'])
        self.assertEqual(result['comparison']['setback_orientation']['mechanical'],0)
        for k in ('planar','direct'):
            result_k = result['comparison'][k]
            self.assertTrue(result_k['passed'])
            self.assertEqual(result_k['visible'],8)
            self.assertEqual(result_k['mechanical'],8)
            self.assertGreater(result_k['max_pivot_cross_mm'],1.5)


if __name__=='__main__':
    unittest.main()
