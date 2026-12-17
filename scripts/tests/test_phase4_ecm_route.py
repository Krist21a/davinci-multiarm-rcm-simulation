"""Exercise the ECM-only route with native veto and native command rollback."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
from test_lua_safety import LuaRuntime
import run_phase4_ecm_route as route
from run_phase4_ecm_route import parent,read,sha,HOME,ROLES,SLOTS,TARGET,HOME_VIEW


class RouteTest(unittest.TestCase):
    def test_command_rollback(self):
        shapes,edges = parent.catalog()
        names = [c['name'] for c in shapes]
        records = [[names.index(a)+1,names.index(b)+1,a,b] for a,b in edges]
        compiler = parent.scene.simtools.lua
        stock = (ROOT/'src/endoscope/rcm_controller.lua').read_text(encoding='ascii')
        collision = stock[stock.index('local function collisionFree(arm)'):stock.index('function checkArmCollision')]
        motor = stock[stock.index('local function snapshotPoseState'):stock.index('function setAuto')]
        stubs = """
local sim={handle_world=-1}
local boxes=@BOXES@
local a={arm='ecm',tool_shape='ecm_insertion_visual',rcm_world={0,0,0},port_radius_m=.01,
         handles={1,2},insertion=3,collisionPairs=@PAIRS@,lastTarget={3,0,.08},converged=true,
         limits={yaw_deg=15,pitch_deg=15,insertion_min=.03,insertion_max=.14},
         projection=4,collisionBlocks=0,failures=0,lastCollision='',drift=.0001}
local arms={a}
local function finite(x) return type(x)=='number' and math.abs(x)<math.huge end
local pos={.3,0,.08,7}
local step,calls,fail,mode,port,ordinary=0,0
for _,p in ipairs(a.collisionPairs) do
    if p[3]==a.tool_shape and p[4]=='Patient_Skin' then port=p end
    if p[3]~='Patient_Skin' and p[4]~='Patient_Skin' then ordinary=p end
end
assert(port and ordinary)
function sim.getJointPosition(h) return pos[h] end
function sim.setJointPosition(h,v) pos[h]=v end
function sim.getObjectPosition(h) return {pos[h],0,0} end
function sim.setObjectPosition(h,w,v) pos[h]=v[1] end
function sim.getSimulationTime() return 1 end
function sim.getObjectAlias(h) return mode=='alias' and 'swapped' or boxes[h].name end
function sim.getShapeBB(h)
    local r=boxes[h]
    return (mode=='shape' and step==fail) and {0,0,0} or r.size,r.pose
end
function sim.getObjectMatrix(h)
    local p=boxes[h].pose
    local x=(mode=='matrix' and step==fail) and -1 or 1
    local offset=(mode=='port' or mode=='inside') and h==port[1] and 10 or 0
    return {x,0,0,offset-p[1],0,1,0,-p[2],0,0,1,-p[3]}
end
function sim.checkCollision(h,k)
    calls=calls+1
    local pair=mode=='contact' and ordinary or port
    if (mode=='contact' or mode=='port' or mode=='inside') and step==fail
       and h==pair[1] and k==pair[2] then return 1 end
    return 0
end
function sim.checkCollisionEx(h,k)
    assert(h==port[1] and k==port[2])
    return 1,{0,0,0,0,0,mode=='inside' and .005 or .051}
end
""".replace('@BOXES@',compiler(shapes)).replace('@PAIRS@',compiler(records))
        solver = """
local function control(arm,y,p,z)
    step=step+1
    pos[1],pos[2],pos[3],pos[4]=y,p,z,step
    arm.lastTarget={y,p,z}
    arm.drift=1
    if not collisionFree(arm) then
        arm.collisionBlocks=arm.collisionBlocks+1
        arm.failures=arm.failures+1
        return false
    end
    return true
end
"""
        checks = """
local original=a.lastTarget
local n=0
local function reject(why,k)
    step,mode,fail=0,why,k
    assert(not setRCMTarget(1,0,4.5,.088))
    n=n+1
    local log=phase4RouteEvidence()
    assert(log.filtered and log.forward and not log.accepted and log.serial==n and step==k)
    assert(a.failures==n and a.collisionBlocks==n and a.lastTarget==original and a.drift==.0001)
    assert(pos[1]==.3 and pos[2]==0 and pos[3]==.08 and pos[4]==7 and #a.collisionPairs==779)
    if why=='contact' or why=='port' then
        assert(not log.fault and #log.rows==k and not log.rows[k].accepted)
        local pair=why=='contact' and ordinary or port
        assert(a.lastCollision==pair[3]..' / '..pair[4])
    else
        assert(log.fault and a.lastCollision=='invalid ECM geometry')
    end
end
for k=1,9 do
    for _,why in ipairs({'contact','port','shape','matrix'}) do reject(why,k) end
end
reject('alias',1)
local h=a.collisionPairs[1][1]
a.collisionPairs[1][1]=a.collisionPairs[1][2]
reject('binding',1)
a.collisionPairs[1][1]=h
mode,step,fail='inside',0,5
assert(setRCMTarget(1,0,4.5,.088))
local log=phase4RouteEvidence()
assert(log.filtered and log.accepted and log.forward and #log.rows==9)
assert(#log.rows[1].selection<779 and not log.arm)
assert(setRCMTarget(1,3,0,.08))
assert(not phase4RouteEvidence().forward)
-- Other ECM routes and other arms retain all native queries, even with unusable box metadata.
mode,calls='alias',0
assert(setRCMTarget(1,2.5,0,.08) and calls==779)
a.arm='psm1'
a.lastTarget={3,0,.08}
calls=0
assert(setRCMTarget(1,0,4.5,.088) and calls==9*779)
"""
        LuaRuntime().run(stubs+collision+solver+motor+route.extension(2)+checks)

    def test_route_scope(self):
        for bad in (-1,False,3):
            with self.assertRaises(ValueError):
                route.extension(bad)
        proof = read(route.PROOF)
        native = route.scene.simtools.refreshed_controller_source(proof['prefix']+route.source.MARK,tissue=True)
        with self.assertRaises(ValueError):
            route.staged(native+' ','stock',0)
        with self.assertRaises(ValueError):
            route.staged(native,'marked',0)
        for i in range(3):
            code = route.staged(native,'stock',i)
            self.assertTrue(code.startswith(route.PLAIN(native,'stock')+'\n'))
            self.assertEqual(code.count('function phase4RouteEvidence('),1)

    def test_unfiltered_log_not_allowed_on_filtered_command(self):
        m = np.tile(np.eye(3,4).ravel(),(79,1))
        skin = [i for i,e in enumerate(parent.catalog()[1],1) if 'Patient_Skin' in e]
        chosen = parent.selection(m,parent.topology())
        sample = dict(accepted=True,matrices=m.tolist(),selection=chosen+skin)
        stops = {}
        for i,tag in enumerate(ROLES):
            visits = []
            for j,target in enumerate((TARGET,HOME_VIEW)):
                filtered = i%2==0
                record = dict(stamp=i,serial=2*i+j+1,forward=j==0,accepted=True,filtered=filtered,
                              rows=[sample if filtered else dict(accepted=True)]*9)
                visits.append(dict(pose=target,accepted=True,command_ns=50000000,rpc_s=.04,proof=record))
            stops[tag] = dict(stamp=i,stations=visits)
        self.assertEqual(len(route.measurements(stops,0)),8)
        with self.assertRaises(ValueError):
            route.measurements(stops,1)
        first = stops[ROLES[0]]['stations'][0]
        for key,bad in (('stamp',1),('serial',3),('forward',False),('rows',[sample]*8),('filtered',False)):
            original = first['proof']
            first['proof'] = dict(original,**{key:bad})
            with self.assertRaises(ValueError):
                route.measurements(stops,0)
            first['proof'] = original
        sample['selection'].pop()
        with self.assertRaises(ValueError):
            route.measurements(stops,0)

    def test_both_orders_required(self):
        scores = {}
        for j,name in enumerate(SLOTS):
            trips = []
            for i,role in enumerate(ROLES):
                flag = (i+j)%2==0
                trips.append(dict(role=role,filtered=flag,retained=2000 if flag else 14022,
                                  commands_ms=[30. if flag else 50.]*2,rpc_ms=[28.]*2))
            scores[name] = dict(physical=dict(passed=True),trips=trips)
        self.assertTrue(route.summary(scores)['passed'])
        bad = deepcopy(scores)
        bad[SLOTS[0]]['physical']['passed'] = False
        self.assertFalse(route.summary(bad)['passed'])
        bad = deepcopy(scores)
        bad[SLOTS[1]]['trips'][1]['commands_ms'][0] += 340.
        summary = route.summary(bad)
        self.assertLess(summary['overall_ms']['filtered']['mean'],summary['overall_ms']['native']['mean'])
        self.assertFalse(summary['passed'])
        scores[SLOTS[0]]['trips'].pop()
        with self.assertRaises(ValueError):
            route.summary(scores)

    def test_sealed_commands(self):
        folder = HOME/route.ID
        b,lock,r,scores = [read(folder/(k+'.json')) for k in ('registration','lock','summary','scores')]
        self.assertEqual(sha(folder/'summary.json'),'67ef575cd2102efd24d4c34384b69f39862b7c38f32cda3acd24a642d4b69c0b')
        self.assertEqual(sha(folder/'lock.json'),r['lock'])
        self.assertEqual(sha(folder/'scores.json'),r['scores'])
        for key in ('registration.json','outcomes.json'):
            self.assertEqual(sha(folder/key),lock[key])
        self.assertEqual(read(folder/'outcomes.json'),dict.fromkeys(SLOTS,'completed'))
        for k,v in b['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        proof = read(route.PROOF)
        native = route.scene.simtools.refreshed_controller_source(proof['prefix']+route.source.MARK,tissue=True)
        self.assertEqual([route.source.digest(route.staged(native,'stock',i)) for i in range(3)],
                         b['comparison']['controllers'])
        self.assertTrue(r['passed'] and r['physical'] and r['faster_in_both'])
        self.assertFalse(r['authority'] or r['qualification'] or r['new_families'])
        self.assertEqual((r['states'],r['filtered_states'],r['retained']),(576,288,16920))
        self.assertEqual(r,dict(route.summary(scores),lock=r['lock'],scores=r['scores']))
        paired = read(HOME/parent.ID/'scores.json')
        for name in SLOTS:
            samples = paired[name]['samples']
            for i,trip in enumerate(scores[name]['trips']):
                if trip['filtered']:
                    self.assertEqual(sum(t['retained'] for t in samples[i*18:(i+1)*18]),trip['retained'])


if __name__=='__main__':
    unittest.main()
