"""Execute repository Lua chunks against deterministic, metre-scale jaw meshes."""

import unittest

from davinci_rcm.paths import Assets
from davinci_rcm.sim.scene import controller
from davinci_rcm.tissue import contact_report, damage_extent, tissue_source
from davinci_rcm.tissue.lua import NativeLua
from davinci_rcm.tissue.pbd import NU, NV

STUB = """
local opening=0.02
arms={{arm='psm1',tcp=10,grip={1,2}}}
function hasInstrumentCapability(i,cap) return i==1 and cap=='grasp_tissue' end
function setGrip(i,a) opening=a return true end
function sysCall_actuation() end
function sysCall_cleanup() end
sim={handle_world=-1}
function sim.getJointPosition() return opening end
function sim.getObjectMatrix() return {1,0,0,0,0,1,0,0,0,0,1,0} end
function sim.getMatrixInverse(m) return m end
function sim.multiplyVector(m,p) return {p[1],p[2],p[3]} end
function sim.getSimulationTime() return 0 end
function sim.getShapeMesh(h)
    local y=(h==3 and 1 or -1)*(opening==0 and 0.0002 or 0.001)
    return {-.01,y,-.01, .01,y,-.01, .01,y,.01, -.01,y,.01}, {0,1,2,0,2,3}
end
function sim.createMeshShape() return 12 end
function sim.removeObjects() end
function sim.setObjectAlias() end
function sim.setShapeColor() end
function sim.setObjectInt32Param() end
"""
CREATE = """
local spec={origin={0,0,0},u={1,0,0},v={0,0,1},nu=4,nv=4,spacing=.001,pretension=0}
assert(tissueCreate(spec)==16)
assert(#tissueNodes()==48 and #tissueConstraints()==126)
assert(tissueStats().alive==42 and tissueStats().torn==0)
"""
CONTACT = """
assert(not configureContact(1,3,3,.0006,.7))
assert(configureContact(1,3,4,.0006,.7))
sysCall_actuation()
assert(#getBilateralContacts(1)==0)
assert(setGrip(1,0))
sysCall_actuation()
local rows=getBilateralContacts(1)
assert(#rows==12 and tissueStats().grasped.psm1==12)
assert(math.abs(.0006-(rows[1].upper-rows[1].lower)-.0002)<1e-12)
assert(setGrip(1,.02) and #getBilateralContacts(1)==0)
sysCall_actuation()
assert(tissueRelease(1)==0)
-- Closed jaws without prior admission cannot manufacture support.
assert(setGrip(1,0) and configureContact(1,3,4,.0006,.7))
sysCall_actuation()
assert(#getBilateralContacts(1)==0)
tissueRemove()
assert(not tissueStats().exists)
"""


TRANSACTION = """
-- The actual staged transaction runs in the same Lua scope as the solver.
local q={.11,.12,.02,.04,.05,.06,.07,.08}
function sim.setJointPosition(h,v) q[h]=v end
function sim.getJointPosition(h) return q[h] end
function sim.getObjectPosition(h,ref) return {1,2,3} end
function sim.setObjectPosition(h,ref,p) assert(p[3]==3) end
arms={{arm='psm1',tcp=10,grip={7,8},handles={1,2},insertion=3,projection=9,
       gripAngle=.07,lastTarget={0,0,.02},maxDrift=0,failures=0,collisionBlocks=0}}
wrists[1]={available=true,handles={4,5,6}}
INSTRUMENTS.psm1={capabilities={'grasp_tissue'}}
assert(configureContact(1,3,4,.0006,.7))
assert(v1Begin(1,true))
assert(not v1Begin(1,false))
q[1],q[3],q[6],q[8]=1,2,3,4
arms[1].maxDrift=.1
arms[1].lastTarget={1,2,3}
T.springs[1].alive=false
T.cut=1
cutArmed[1]=true
contactState()[1].report={{node=1}}
assert(v1Rollback() and not v1Rollback())
assert(q[1]==.11 and q[3]==.02 and q[6]==.06 and q[8]==.08)
assert(arms[1].lastTarget[1]==0 and arms[1].maxDrift==0)
assert(T.springs[1].alive and T.cut==0 and not cutArmed[1])
assert(#getBilateralContacts(1)==0)
assert(v1Begin(1,false))
q[1]=.5
assert(v1Commit() and q[1]==.5 and not v1Rollback())
arms[1].collisionPairs={{1,2,'jaw','other'}}
function sim.checkCollision() return -1 end
assert(not checkArmCollision(1))
function sim.checkCollision() return 1 end
assert(not checkArmCollision(1))
function sim.checkCollision() return 0 end
assert(checkArmCollision(1))
"""


class TissueTests(unittest.TestCase):
    def test_compression_slip_and_lost_node(self):
        def point(i, x):
            return dict(node=i, lower=-.0002, upper=.0002, local_xyz=(x, 0, 0))
        report = contact_report([point(2, .0002)], .0006, previous=[point(2, 0), point(3, 0)],
                                slip_threshold_m=.0001)
        self.assertEqual((report.points, report.lost_points), (1, 1))
        self.assertAlmostEqual(report.deepest_compression_m, .0002)
        self.assertAlmostEqual(report.max_slip_m, .0002)
        self.assertTrue(report.slipped)
        for rows in ([point(2, 0)] * 2, [dict(point(1, 0), upper=.0005)]):
            with self.assertRaises(ValueError):
                contact_report(rows, .0006, slip_threshold_m=.0001)

    def test_partial_damage_and_incomplete_tables(self):
        flat = []
        for i in range(NU * NV):
            for d in (1, NU-1, NU, NU+1):
                if i+d < NU*NV and abs((i+d) % NU - i % NU) <= 1:
                    flat.extend((i, i+d, int(i != 10*NU)))
        self.assertAlmostEqual(damage_extent(flat), .011)
        for invalid in (flat[:-3], flat[:3] + flat[:3] + flat[6:],
                        [True, *flat[1:]], [*flat[:2], 2, *flat[3:]]):
            with self.assertRaises(ValueError):
                damage_extent(tuple(invalid))

    def exercise(self, run):
        assets = Assets()
        run(STUB + tissue_source(assets) + CREATE + """
sysCall_actuation()
assert(tissueStats().cut==0)
tissueRemove()
assert(not tissueStats().exists)
""")
        run(STUB + tissue_source(assets, bilateral=True) + CREATE + CONTACT)
        prefix = 'CONFIG={}\nCOLLISION_PAIRS={}\nINSTRUMENTS={["articulation"]={}}\n'
        code = controller(assets, prefix + assets.lua("endoscope/rcm_controller.lua"))
        run("package.preload.sim=function() return {} end\n" + code + "\n" + STUB + CREATE + TRANSACTION)

    def test_lua54_real_pbd_and_bilateral_solver(self):
        try:
            run = NativeLua("5.4").run
        except FileNotFoundError:
            try:
                from lupa.lua54 import LuaRuntime
            except ImportError:
                self.skipTest("Lua 5.4 unavailable. Set LUA_LIBRARY or install lupa.")
            def run(source):
                LuaRuntime().execute("assert(_VERSION=='Lua 5.4')\n" + source)
        self.exercise(run)

    def test_native_lua_library(self):
        try:
            native = NativeLua("5.3")
        except FileNotFoundError:
            try:
                native = NativeLua("5.4")
            except FileNotFoundError as exc:
                self.skipTest(str(exc))
        self.exercise(native.run)
