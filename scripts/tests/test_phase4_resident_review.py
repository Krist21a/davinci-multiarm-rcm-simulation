"""Same physical eye, different fixed render surfaces. Check timing and fail-closed bindings."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
from test_lua_safety import LuaRuntime
import run_phase4_resident_review as live
from run_phase4_resident_review import read,sha,grade


class ResidentReview(unittest.TestCase):
    def test_pose_and_clipping(self):
        pose = np.eye(3,4).ravel().tolist()
        proof = dict(head=7,surface=8,pose=pose,matrix=pose,near=.002,far=.30)
        live.validate(proof,7,8,pose)
        for change in (dict(head=8),dict(surface=7),dict(near=.0021),dict(far=.2),
                       dict(matrix=[0.]*12),dict(pose=pose[:-1]),dict(pose=[float('nan')]*12)):
            with self.assertRaises(ValueError):
                live.validate(dict(proof,**change),7,8,pose)
        with self.assertRaises(ValueError):
            live.validate(proof,7,8,[0.]*12)

    def test_scoped_adapter(self):
        def state():
            return (live.prior.OUT,live.prior.LUA,live.DUAL.script,live.AFTER.World,
                    live.AFTER.Reader,live.JOINT.VISIT)
        before = state()
        def worker(*args):
            self.assertEqual(state(),(live.OUT,live.LUA,live.script,live.World,live.Reader,live.visit))
            raise ValueError('injected')
        with patch.object(live.prior,'worker',worker),self.assertRaisesRegex(ValueError,'injected'):
            live.worker(None,None)
        self.assertEqual(before,state())
        self.assertEqual(live.script(),live.prior.script().split(b'local function readRole(')[0]
                         +live.SOURCE.read_bytes())

    def test_no_reused_exposures(self):
        lua = """
local sim={handle_world=-1,simulation_stopped=0,visionfloatparam_near_clipping=1,
    visionfloatparam_far_clipping=2,visionfloatparam_perspective_angle=3}
local serial,now,bad,imaged,count=0,0,'',{},0
local cameras={{640,480,math.rad(70),false},{512,512,0.546171362950893,true},
               {1728,1280,0.23692685602411964,true}}
function sim.getSimulationState() return 0 end
function sim.getSimulationTime() return now end
function sim.getSystemTime() return now end
function sim.getVisionSensorRes(h) return {cameras[h][1],cameras[h][2]} end
function sim.getObjectFloatParam(h,k)
    if k==1 then return .002 end
    if k==2 then return (bad=='far' and h~=1) and .2 or .30 end
    return cameras[h][3]
end
function sim.getObjectMatrix(h)
    local x=(h~=1 and (bad=='before' or (bad=='after' and #imaged>0))) and .001 or 0
    return {1,0,0,x,0,1,0,0,0,0,1,0}
end
function sim.getBoolProperty(h) return cameras[h][4] end
function sim.getObjectParent(h) return bad=='parent' and -1 or 1 end
function sim.getExplicitHandling(h) return bad=='automatic' and 0 or 1 end
function sim.getObjectInt32Param(h) return bad=='visible' and 1 or 0 end
function sim.handleVisionSensor(h)
    assert(h~=1)
    table.insert(imaged,h)
    if bad=='tick' then now=now+1 end
    return 0
end
local function image(h,n)
    local w,y=cameras[h][1],cameras[h][2]
    return setmetatable({},{__len=function() return w*y*n end}),{w,y}
end
function sim.getVisionSensorImg(h) return image(h,3) end
function sim.getVisionSensorDepth(h) return image(h,bad=='short' and 3 or 4) end
local function publish(a,b,r,d)
    count=count+1
    return bad~='nonce'
end
""" + live.script().decode('ascii') + """
assert(bindReviewTargets(1,2,3))
assert(not pcall(bindReviewTargets,1,2,3))
local function pair(seq)
    return residentCapture(1,now,string.rep('a',32),string.rep('b',32),seq)
end
serial,last,now=3,1,1
active={cam=1}
cameras[1]={working.width,working.height,working.angle,true}
bad='@FAULT@'
if bad~='' then
    assert(not pcall(pair,bad=='order' and 2 or 1))
    assert(not pcall(pair,1))
    assert(count==(bad=='nonce' and 1 or 0))
else
    for seq=1,4 do
        if seq==3 then
            serial,last,now=12,2,2
            active=nil
            cameras[1]={640,480,math.rad(70),false}
        end
        local r,w=pair(seq)
        assert(w.surface==2+(seq-1)%2 and r.sensor==1 and r.serial==seq and r.stamp==now)
    end
    assert(table.concat(imaged,',')=='2,3,2,3' and count==4)
    assert(not pcall(pair,4))
end
"""
        for fault in ('','before','after','far','parent','automatic','visible','tick','short','nonce','order'):
            with self.subTest(fault=fault):
                LuaRuntime().run(lua.replace('@FAULT@',fault))

    def test_registered_batch(self):
        folder = live.HOME/live.ID
        audit = folder/'audit'
        install = live.HOME/(live.ID+'_install')/'check.json'
        batch,raw = [read(folder/(k+'.json')) for k in ('registration','lock')]
        plan,lock,scores,report = [read(audit/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(audit/'summary.json'),'31959b0c6b64ca7eb32ac75e60e62335c3c26bd0437d19edc05ec2513d727c27')
        self.assertEqual(sha(install),'56fac18ff94b7a1b784b5249a51636fa9adbf52fc303be7bfaa46faf0a6706ea')
        self.assertTrue(read(install)['exited'])
        self.assertEqual(read(install)['start'],sha(folder/'registration.json'))
        self.assertEqual(read(install)['script'],raw['combined.lua'])
        self.assertEqual(live.sha256(live.script()).hexdigest(),batch['shutter'])
        self.assertEqual(batch['shutter'],raw['combined.lua'])
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(batch['explicit_ranges'],live.ranges.check_registration(live.SPEC))
        self.assertEqual(batch['prior_overlap'],live.ranges.quarantine())
        self.assertEqual(batch['binding'],read(live.SPEC))
        self.assertEqual(batch['binding'],plan['protocol'])
        self.assertEqual(batch['closed_stage']['seed_base'],4241004)
        self.assertEqual(batch['binding']['camera_probe'],sha(live.PROBE/'summary.json'))
        self.assertEqual(batch['binding']['control'],sha(live.BASE/'audit/summary.json'))
        self.assertEqual(plan['sources'],batch['acquisition_sources'])
        for key,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/key),pin,key)
        parent = read(live.BASE/'registration.json')
        for key in ('controllers','station','review','module'):
            self.assertEqual(batch[key],parent[key])
        for key,value in parent['binding'].items():
            if key not in ('id','seed_base'):
                self.assertEqual(batch['binding'][key],value,key)
        for k in ('registration.json','outcomes.json'):
            self.assertEqual(sha(folder/k),raw[k])
        self.assertEqual(sha(folder/'lock.json'),plan['lock'])
        self.assertEqual(sha(audit/'start.json'),lock['start'])
        self.assertEqual(report['physical'],plan['lock'])
        self.assertEqual(report['lock'],sha(audit/'lock.json'))
        self.assertEqual(report['scores'],sha(audit/'scores.json'))
        self.assertEqual(list(scores),live.SLOTS)
        for k,v in grade.surface.summarize(scores).items():
            self.assertEqual(report[k],v,k)
        self.assertEqual(live.statistics(scores,read(live.CLOCKS/'summary.json')),report['pipeline'])
        self.assertFalse(any(report[k] for k in ('qualification','new_families','cut_authority','advance_authority')))
        for slot in scores.values():
            for role,key in grade.ROLES:
                if not slot[key]:
                    continue
                t = slot[key]['timing']
                live.JOINT.assert_account(t)
                self.assertAlmostEqual(sum(t['detail_ms'].values()),t['wall'])
                targets = t['targets']
                self.assertEqual(len(targets['proofs']),2)
                for i,kind in enumerate(live.KINDS):
                    item = targets['proofs'][i]
                    self.assertEqual(item['kind'],kind)
                    self.assertEqual(item['serial'],i+(1 if role=='pair' else 3))
                    live.validate(item['proof'],targets['head'],targets['ids'][kind])
                self.assertEqual(len(t['station_reads']),5+int(slot[key]['accepted']))
            if slot.get('bite'):
                self.assertEqual(slot['support']['steps'],249)
                for arm in ('psm1','psm3'):
                    self.assertGreaterEqual(slot['support'][arm]['deepest_mm'],2.5)
        self.assertFalse(report['bite_passed'] or report['review_passed'] or report['passed'])
        self.assertEqual(report['pipeline']['timely'],0)
        self.assertEqual(report['pipeline']['matched'],7)
        self.assertEqual(report['pipeline']['render_targets'],14)
        self.assertEqual(report['verified'],3)
        self.assertEqual(report['arrived'],3)
        self.assertEqual(report['verified_bites'],3)
        self.assertEqual(report['second_verified'],3)
        self.assertEqual(report['retraced'],9)
        for name in live.SLOTS[:3]:
            slot = scores[name]
            self.assertLess(slot['opening']['tip_mm'],.05)
            self.assertLess(slot['arrival']['tip_mm'],.05)
            self.assertTrue(slot['bite']['exact_three'] and slot['bite']['passed'])
            self.assertEqual(slot['bite']['edges']['newly_dead_edges'],6)
            self.assertEqual(slot['second']['prefix'],3)
            self.assertTrue(slot['second']['matched'] and slot['second']['accepted'])
        failed = scores[live.SLOTS[-1]]
        self.assertFalse(failed['binding']['accepted'])
        self.assertTrue(failed['binding']['matched'])
        self.assertEqual(failed['binding']['reason'],'no_aperture')
        self.assertEqual(failed['binding']['narrow'],'UNCUT')
        self.assertIsNone(failed['bite'])
        self.assertIsNone(failed['second'])
        self.assertEqual(failed['closures'],0)
        self.assertEqual(failed['support']['steps'],144)


if __name__=='__main__':
    unittest.main()
