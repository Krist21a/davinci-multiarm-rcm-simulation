"""Verify support geometry and every ECM pair of the closed-trajectory comparison."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
from test_lua_safety import LuaRuntime
import run_phase4_ecm_separation as study
from run_phase4_ecm_separation import HOME,read,sha,geometry


class EnclosingBoxes(unittest.TestCase):
    def test_stopped_evidence(self):
        folder = study.BASE
        report,plan,rows = [read(folder/(k+'.json')) for k in ('summary','start','boxes')]
        self.assertEqual(sha(folder/'summary.json'),study.PIN)
        self.assertEqual(sha(folder/'start.json'),report['start'])
        self.assertEqual(sha(folder/'boxes.json'),report['boxes'])
        self.assertEqual(sha(HOME/geometry.first.ID/'start.json'),plan['interrupted'])
        self.assertEqual(plan['interrupted'],geometry.ATTEMPT)
        self.assertTrue(report['exited'] and report['passed'])
        self.assertEqual(report['shapes'],79)
        self.assertEqual(report['vertices'],204291)
        for k,v in geometry.summary(plan,rows).items():
            self.assertEqual(report[k],v)
        for k,v in plan['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        rows['TaskBead']['max_excess_m'] = .001
        with self.assertRaises(ValueError):
            geometry.summary(plan,rows)

    def test_binary_shape(self):
        v = np.array([[1,2,3],[2,2,3],[1,4,3]],dtype='<f8')
        i = np.array([0,2,1],dtype='<i4')
        c = np.sqrt(.5)
        packet = dict(size=[4.,2.,.5],pose=[1,2,3,0.,0.,c,c],nv=9,ni=3,v=v.tobytes(),i=i.tobytes())
        self.assertTrue(geometry.unpack(packet)['covered'])
        self.assertFalse(geometry.unpack(dict(packet,size=[3.99,2.,.5]))['covered'])
        for bad in (dict(ni=4),dict(nv=6),dict(i=np.array([0,1,3],dtype='<i4').tobytes()),
                    dict(pose=[0.]*7),dict(size=[1.,float('nan'),2.])):
            with self.assertRaises(ValueError):
                geometry.unpack(dict(packet,**bad))

    def test_contact_and_padding(self):
        transforms = np.tile(np.eye(3,4).ravel(),(79,1))
        points = np.zeros((79,8,3))
        pairs = np.array([[1,0,1],[2,0,2],[3,0,3]]).T
        transforms[1,3] = 2*geometry.PAD
        transforms[2,7] = 2.01*geometry.PAD
        transforms[3,11] = -1.99*geometry.PAD
        self.assertEqual(study.selection(transforms,(points,pairs)),[1,3])
        for bad in (np.nan,0.,-1.):
            transforms[5,0] = bad
            with self.assertRaises(ValueError):
                study.selection(transforms,(points,pairs))

    def test_every_native_pair(self):
        shapes,edges = study.catalog()
        labels = [r['name'] for r in shapes]
        records = [[labels.index(x)+1,labels.index(y)+1,x,y] for x,y in edges]
        controller = (ROOT/'src/endoscope/rcm_controller.lua').read_text(encoding='ascii')
        start = controller.index('local function collisionFree(arm)')
        end = controller.index('function checkArmCollision',start)
        invoke = study.scene.simtools.lua
        stubs = """
local sim={handle_world=-1}
local boxes=@BOXES@
local a={arm='ecm',tool_shape='ecm_insertion_visual',rcm_world={0,0,0},
         port_radius_m=.01,collisionPairs=@PAIRS@}
local arms={a}
local bad1,bad2,inside,drift,invalid
local t=0
function sim.getSystemTime() t=t+.001; return t end
function sim.getSimulationTime() return 1 end
function sim.getShapeBB(h)
    local r=boxes[h]
    return invalid and {0,0,0} or r.size,r.pose
end
function sim.getObjectMatrix(h)
    local p=boxes[h].pose
    return {1,0,0,(drift and h==bad1 and 10 or 0)-p[1],0,1,0,-p[2],0,0,1,-p[3]}
end
function sim.checkCollision(h,k)
    return (h==bad1 and k==bad2) and 1 or 0
end
function sim.checkCollisionEx(h,k)
    return 1,{0,0,0,0,0,inside and .005 or .051}
end
""".replace('@BOXES@',invoke(shapes)).replace('@PAIRS@',invoke(records))
        checks = """
local function trial(allowed,expected)
    phase4GroupBegin(1,1)
    assert(collisionFree(a)==allowed)
    local rec=phase4GroupEnd(1)[1]
    assert(rec.actual==allowed and rec.ok==expected)
    if not drift then assert(#rec.selection==769) end
end
trial(true,true)
local port=0
for _,p in ipairs(a.collisionPairs) do
    bad1,bad2=p[1],p[2]
    inside=false
    trial(false,false)
    if p[3]==a.tool_shape and p[4]=='Patient_Skin' then
        port=port+1
        inside=true
        trial(true,true)
    end
end
assert(port==1)
-- Deliberately inject a nonphysical disagreement. The native veto still wins.
drift=true
for _,p in ipairs(a.collisionPairs) do
    if p[3]~='Patient_Skin' and p[4]~='Patient_Skin' then
        bad1,bad2=p[1],p[2]
        trial(false,true)
        break
    end
end
invalid=true
phase4GroupBegin(1,1)
assert(not pcall(collisionFree,a))
phase4GroupEnd(1)
a.collisionPairs[1][2]=a.collisionPairs[1][1]
assert(not pcall(phase4GroupBegin,1,1))
"""
        LuaRuntime().run(stubs+controller[start:end]+study.script()+checks)

    def test_independent_selection(self):
        model = study.topology()
        transforms = np.tile(np.eye(3,4).ravel(),(79,1))
        chosen = study.selection(transforms,model)
        item = dict(clock=[0.,.001,.003],actual=True,ok=True,ordinary=True,ports=True,
                    matrices=transforms.tolist(),selection=chosen)
        stops = {}
        i = 0
        for tag in study.ROLES:
            stops[tag] = dict(stations=[])
            for _ in range(2):
                seq = []
                for j in range(9):
                    i += 1
                    t = .004*j
                    z = t+.001 if i%2 else t
                    seq.append(dict(item,ordinal=i,clock=[t,t+.001,t+.003],split=z+.0002,narrow=z+.0004))
                stops[tag]['stations'].append(dict(command_ns=30000000,samples=seq))
        self.assertEqual(len(study.measurements(stops)),144)
        sample = stops[study.ROLES[0]]['stations'][0]['samples'][0]
        for key,value in (('actual',False),('ports',False),('ordinal',2),('narrow',-.01),
                          ('selection',chosen[1:]),('selection',chosen+chosen[:1])):
            before = sample[key]
            sample[key] = value
            with self.assertRaises(ValueError):
                study.measurements(stops)
            sample[key] = before

    def test_sealed_experiment(self):
        folder = HOME/study.ID
        plan,lock,scores,report = [read(folder/(k+'.json')) for k in ('registration','lock','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'8aebfc449d8cca99c99198b0c5ec99b3c1f397513e3fccd71f6150506c86bb94')
        self.assertEqual(report['lock'],sha(folder/'lock.json'))
        self.assertEqual(report['scores'],sha(folder/'scores.json'))
        self.assertEqual(plan['comparison']['boxes'],study.PIN)
        self.assertEqual(sha(folder/'outcomes.json'),lock['outcomes.json'])
        self.assertEqual(sha(folder/'registration.json'),lock['registration.json'])
        for k,v in plan['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for k,v in study.summary(scores).items():
            self.assertEqual(report[k],v,k)
        self.assertEqual(report['states'],576)
        self.assertEqual(report['direct_pairs'],448704)
        self.assertFalse(report['qualification'] or report['authority'] or report['new_families'])
        self.assertTrue(report['physical'])
        for slot in scores.values():
            checks = slot['physical']
            self.assertTrue(checks['passed'] and checks['anchored'] and checks['healthy'] and checks['intact'])
            self.assertTrue(all(v['exact'] for v in checks['exact'].values()))
        bad = deepcopy(scores)
        bad[study.SLOTS[-1]]['samples'][0]['candidate'] += .1
        with self.assertRaises(ValueError):
            study.summary(bad)
        bad = deepcopy(scores)
        bad[study.SLOTS[0]]['samples'].pop()
        with self.assertRaises(ValueError):
            study.summary(bad)


if __name__=='__main__':
    unittest.main()
