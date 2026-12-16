"""Check the exact ECM collection product and every synthetic single-pair collision."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
from test_lua_safety import LuaRuntime
import run_phase4_ecm_groups_v2 as study
from run_phase4_ecm_groups_v2 import HOME,ID,sha,read


class CollisionGroups(unittest.TestCase):
    def test_cover(self):
        labels = study.scene.expected()
        edges,left,right = study.partition(labels)
        self.assertEqual(len(edges),779)
        self.assertFalse(set(right)&{'Patient_Skin','cart_visual','TaskBead'})
        original = {tuple(sorted(pair)) for pair in edges}
        grouped = {tuple(sorted((a,b))) for a in left for b in right}
        self.assertTrue(grouped<=original)
        self.assertEqual(len(original-grouped),64)
        with self.assertRaises(ValueError):
            study.partition(labels+[list(reversed(edges[0]))])
        broken = [list(e) for e in edges]
        i = next(i for i,e in enumerate(broken) if tuple(sorted(e)) in grouped)
        broken[i] = [left[0],'different']
        with self.assertRaises(ValueError):
            study.partition(broken)

    def test_every_pair(self):
        edges,_,_ = study.partition(study.scene.expected())
        controller = (ROOT/'src/endoscope/rcm_controller.lua').read_text(encoding='ascii')
        start = controller.index('local function collisionFree(arm)')
        end = controller.index('function checkArmCollision',start)
        names = sorted(set(v for pair in edges for v in pair))
        content = ',\n'.join('{%s,%s,%s,%s}'%(names.index(a)+1,names.index(b)+1,json.dumps(a),json.dumps(b))
                             for a,b in edges)
        script = """
local sim={handle_single=0}
local collections={}
local nextId,stamp=1000,0
local bad1,bad2,inside,forceGroup
function sim.getSimulationTime() return 1 end
function sim.getSystemTime() stamp=stamp+.001; return stamp end
function sim.createCollection(mode)
    assert(mode==1)
    nextId=nextId+1
    collections[nextId]={}
    return nextId
end
function sim.addItemToCollection(c,kind,h,opts)
    assert(kind==0 and opts==0)
    table.insert(collections[c],h)
end
function sim.getCollectionObjects(c) return collections[c] end
local function hit(a,b)
    return (a==bad1 and b==bad2) or (a==bad2 and b==bad1)
end
function sim.checkCollision(h,k)
    if collections[h] then
        if forceGroup~=nil then return forceGroup end
        for _,a in ipairs(collections[h]) do
            for _,b in ipairs(collections[k]) do if hit(a,b) then return 1 end end
        end
        return 0
    end
    return hit(h,k) and 1 or 0
end
function sim.checkCollisionEx(h,k)
    assert(hit(h,k))
    return 1,{0,0,0,0,0,inside and .005 or .051}
end
local arm={arm='ecm',tool_shape='ecm_insertion_visual',rcm_world={0,0,0},
           port_radius_m=.01,collisionPairs={@PAIRS@}}
local arms={arm}
""".replace('@PAIRS@',content)+controller[start:end]+study.script()+"""
local function trial(allow)
    phase4GroupBegin(1,1)
    assert(collisionFree(arm)==allow)
    local r=phase4GroupEnd(1)[1]
    assert(r.native==allow and r.candidate==allow)
end
trial(true)
local port=0
for _,pair in ipairs(arm.collisionPairs) do
    bad1,bad2=pair[1],pair[2]
    inside=false
    trial(false)
    if pair[3]==arm.tool_shape and pair[4]=='Patient_Skin' then
        port=port+1
        inside=true
        trial(true)
    end
end
assert(port==1)
bad1,bad2,forceGroup=nil,nil,1
local function disagreement(approved)
    phase4GroupBegin(1,1)
    assert(not collisionFree(arm))
    local sample=phase4GroupEnd(1)[1]
    assert(sample.native==approved and sample.candidate~=approved)
end
disagreement(true)
bad1,bad2,forceGroup=collections[1001][1],collections[1002][1],0
disagreement(false)
collections[1001][1]=collections[1001][2]
assert(phase4GroupBegin(1,1).failure)
"""
        LuaRuntime().run(script)

    def test_assembled_scene(self):
        start = study.verify_inventory()
        proof = read(study.INVENTORY/'summary.json')
        self.assertEqual(proof['total'],2630)
        self.assertEqual(proof['sources']['base']['missing'],125)
        self.assertEqual(proof['sources']['instruments']['missing'],33)
        self.assertFalse(proof['authority'] or proof['qualification'])
        self.assertEqual(len(start['prior']),10)
        interrupted = read(HOME/study.scene.attempt.ID/'outcomes.json')
        self.assertEqual(interrupted,dict.fromkeys(study.SLOTS,'infrastructure_error'))
        with self.assertRaises(ValueError):
            study.partition(read(study.CONFIG)['labels'])
        with self.assertRaises(ValueError):
            study.partition(read(study.scene.attempt.CONFIG)['labels'])

    def test_controller_alone_cannot_meet_wall_budget(self):
        # This is an arithmetic bound on existing LIVE records. No probe timing is subtracted.
        audit = HOME/'phase4_joint_review_v1'/'audit'
        self.assertEqual(sha(audit/'summary.json'),'2027e9a48375deaab1675bff58691e2ec40a96e5219b242290e9290f85ea6c37')
        report = read(audit/'summary.json')
        self.assertEqual(sha(audit/'scores.json'),report['scores'])
        records = read(audit/'scores.json')
        self.assertEqual(list(records),study.SLOTS)
        remaining = []
        for case in records.values():
            for key in ('binding','second'):
                item = case[key]['timing']
                self.assertEqual(len(item['ecm_seconds']),2)
                elapsed = 1000.*sum(item['ecm_seconds'])
                self.assertEqual(elapsed,item['account_ms']['controller'])
                remaining.append(item['wall']-elapsed)
        self.assertEqual(len(remaining),8)
        self.assertGreater(min(remaining),200.)
        self.assertEqual([round(f(remaining),2) for f in (min,max)],[232.69,292.26])

    def test_published(self):
        folder = HOME/ID
        batch,lock,scores,report = (read(folder/(k+'.json')) for k in ('registration','lock','scores','summary'))
        self.assertEqual(sha(folder/'summary.json'),'105f391b3d6aedc2f9951a32db0a8dd5ba74c115f1f486298e2f3e38e58487b1')
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        self.assertEqual(sha(folder/'registration.json'),lock['registration.json'])
        self.assertEqual(sha(folder/'outcomes.json'),lock['outcomes.json'])
        self.assertEqual(sha(study.BASE/'registration.json'),study.PARENT)
        self.assertEqual(sha(study.BASE/'observer/summary.json'),study.PROOF)
        self.assertEqual(sha(study.BASE/'lock.json'),study.LOCK)
        for name,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        self.assertEqual(batch['comparison']['extension'],study.sha256(study.script().encode()).hexdigest())
        for k,v in study.summary(scores).items():
            self.assertEqual(report[k],v,k)
        self.assertEqual(report['states'],576)
        self.assertEqual(report['direct_pairs'],448704)
        self.assertTrue(report['physical'])
        self.assertFalse(report['qualification'] or report['authority'] or report['new_families'])
        for slot in scores.values():
            self.assertTrue(all(r['exact'] for r in slot['physical']['exact'].values()))
            self.assertTrue(all(slot['physical']['matching'].values()))
            for i,sample in enumerate(slot['samples']):
                self.assertEqual(sample['native_first'],i%2==0)
                self.assertAlmostEqual(sample['product']+sample['residual'],sample['grouped'])
                self.assertGreaterEqual(min(sample[k] for k in ('product','residual','native')),0.)
        changed = deepcopy(scores)
        changed[study.SLOTS[0]]['samples'].pop()
        with self.assertRaises(ValueError):
            study.summary(changed)
        first = scores[study.SLOTS[0]]
        first['physical']['passed'] = False
        self.assertFalse(study.summary(scores)['passed'])

    def test_pair_clocks(self):
        records = {k:dict(stations=[]) for k in study.ROLES}
        seq = 0
        for record in records.values():
            for _ in range(2):
                view = dict(samples=[],command_ns=45000000)
                record['stations'].append(view)
                for _ in range(9):
                    seq += 1
                    root = seq*.01
                    view['samples'].append(dict(ordinal=seq,native=True,candidate=True,hit=0,
                        clock=[root,root+.002,root+.004,root+(.003 if seq%2 else .001)]))
        self.assertEqual(len(study.measurements(records)),144)
        sample = view['samples'][-1]
        for field,value in (('hit',1),('native',False),('candidate',False),('ordinal',9),('clock',[2,3,4,3.2])):
            original = sample[field]
            sample[field] = value
            with self.assertRaises(ValueError):
                study.measurements(records)
            sample[field] = original


if __name__=='__main__':
    unittest.main()
