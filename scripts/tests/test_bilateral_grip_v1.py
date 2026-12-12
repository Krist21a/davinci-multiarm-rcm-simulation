"""Offline controls for the opt-in bilateral grasper, using the actual Lua solver."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests', 'task')]
from test_lua_safety import LuaRuntime, FIXTURE, SOURCES
from run_bilateral_grip_v1 import stage
from bilateral_grip_audit import edge_depths, verify


# Two parallel finite triangles with independent horizontal position. The
# normal coordinates come from the actual joint readback, not setGrip.
SETUP = r'''
sysCall_init();auto=false
local shift,lowerShift=0,0
function sim.getShapeMesh(h)
    return {-.003,0,-.003,.003,0,-.003,0,0,.003},{0,1,2}
end
function sim.getObjectMatrix(h,relative)
    local x,y=shift,0
    if h=='top' then x,y=0,stub.q.a1_j1 end
    if h=='bottom' then x,y=lowerShift,-stub.q.a1_j2 end
    return {1,0,0,x,0,1,0,y,0,0,1,0}
end
T={x={{0,0,0}},pinned={},shapes={}}
local function setup(mu)
    assert(configureContact(1,'top','bottom',.0006,mu))
end
local function frame(half)
    stub.q.a1_j1,stub.q.a1_j2=half,half
    contactBegin()
    for j=1,12 do contactProject() end
    contactEnd()
    assert(next(T.pinned)==nil)
    assert(#getBilateralContacts(1)==tissueGrasp(1))
    return tissueGrasp(1)
end
setup(.7)
'''


class ContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = LuaRuntime()
        cls.canonical = '\n'.join(p.read_text(encoding='utf8') for p in SOURCES)
        cls.source = FIXTURE.read_text(encoding='utf8')+'\n'+stage(cls.canonical)+'\n'+SETUP

    def lua(self, body):
        self.runtime.run(self.source + body)

    def test_staging_no_pin_or_radius_attachment(self):
        self.assertNotIn('T.pinned[k]={arm=', self.source)
        self.assertNotIn('segDist2(x,x,P,Q)', self.source)
        self.assertIn('bendTransverse()', self.source)
        self.assertIn('contactProject()', self.source)
        with self.assertRaises(ValueError):
            stage(self.canonical.replace('local function tissueStep()', ''))

    def test_open_close_release_and_sheet_reset(self):
        self.lua('''
            assert(frame(.001)==0 and frame(.0002)==1)
            eq(getBilateralContacts(1)[1].upper,.0002)
            eq(getBilateralContacts(1)[1].lower,-.0002)
            shift=.00005;assert(frame(.0002)==1);eq(T.x[1][1],shift)
            assert(frame(.001)==0)
            shift=.0006;assert(frame(.001)==0);eq(T.x[1][1],.00005)
            assert(frame(.0002)==1)
            tissueRemove();assert(tissueGrasp(1)==0)
        ''')

    def test_outside_empty_or_only_one_jaw(self):
        self.lua('''
            T.x[1]={0,.0015,0};assert(frame(.001)==0 and frame(.0002)==0)
            eq(T.x[1][2],.0015)
            T.x[1]={.002,0,0};assert(frame(.001)==0 and frame(.0002)==0)
            T.x[1]={0,0,0};lowerShift=.005
            assert(frame(.001)==0 and frame(.0002)==0)
        ''')

    def test_no_teleport_through_closed_jaws(self):
        self.lua('''
            assert(frame(.0002)==0)
            assert(frame(.001)==0 and frame(.0002)==1)
            shift=.005;assert(frame(.0002)==0)
            shift=0;assert(frame(.0002)==0)
        ''')

    def test_friction_budget_sliding_and_zero_friction(self):
        self.lua('''
            assert(frame(.001)==0 and frame(.0002)==1)
            shift=.0005;assert(frame(.0002)==1)
            eq(T.x[1][1],.7*(.0006-.0004))
            setup(0);assert(frame(.001)==0 and frame(.0002)==1)
            shift=.0008;assert(frame(.0002)==1)
            eq(T.x[1][1],.00014)
        ''')

    def test_capability_and_invalid_input(self):
        self.lua('''
            assert(not configureContact(2,'top','bottom',.0006,.7))
            assert(not configureContact(1,'top','bottom',0/0,.7))
            assert(not configureContact(1,'top','bottom',.0006,-1))
            assert(not configureContact(1,'top','top',.0006,.7))
            T.pinned[1]={arm=1}
            assert(not pcall(contactStats))
        ''')

    def test_world_space_audit_disagrees_on_gap_or_wrong_side(self):
        v = np.array([[-.001, 0, -.001], [.001, 0, -.001], [0, 0, .001]])
        f = np.array([[0, 1, 2]])
        top, bottom = (v+[0, .0002, 0], f), (v-[0, .0002, 0], f)
        def check(x, y, upper=.0002):
            return verify(np.array([[x, y, 0]]), np.eye(3, 4), top, bottom,
                          [dict(node=0, upper=upper, lower=-.0002)], .0006, 1)
        self.assertAlmostEqual(check(0, 0)['gap_mm'][0], .4)
        for point in [(0, .0004), (0, .00015), (.002, 0), (0, 0, .0003)]:
            with self.subTest(point=point), self.assertRaises(ValueError):
                check(*point)

    def test_current_edge_depth_and_fold(self):
        u, v = np.eye(3)[:2]
        edge = np.array([[.001, 0, 0], [.003, .002, 0]])
        point = np.array([[.0045, .001, .0001]])
        self.assertAlmostEqual(edge_depths(edge, point, u, v)[0], 2.5)
        with self.assertRaises(ValueError):
            edge_depths(edge[::-1], point, u, v)


if __name__ == '__main__':
    unittest.main()
