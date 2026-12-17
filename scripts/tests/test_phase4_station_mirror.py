"""Reject stale reads, script aliasing, missing visits and asymmetric timing comparisons."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
from test_lua_safety import LuaRuntime
import run_phase4_station_mirror as mirror
from run_phase4_station_mirror import HOME,ID,read,sha


class MirrorTest(unittest.TestCase):
    def test_transport_order(self):
        sim = Mock()
        req = dict(ctrl=101,cam=102,stamp=1.,nonce='a'*32,ids=[2,3,4],grip=list(range(6)),tips=[7,8,9])
        sim.callScriptFunction.return_value = 1,{'data':3}
        sim.getSimulationTime.return_value = 1.
        self.assertEqual(mirror.witness(sim,99,req,1),{'data':3})
        sim.callScriptFunction.assert_called_once_with('stationMirror',99,*req.values(),1)
        with self.assertRaises(ValueError):
            mirror.witness(sim,99,req,2)
        for clocks in ([.9],[1.,1.1]):
            sim.getSimulationTime.side_effect = clocks
            with self.assertRaises(ValueError):
                mirror.witness(sim,99,req,1)

    def test_readonly(self):
        before = """
local log={}
local stamp=3.5
local function mark(v)
    log[#log+1]=v
    return v
end
package.preload.sim=function()
    return {
        handle_world=-1,objintparam_visibility_layer=21,
        getSimulationTime=function() return stamp end,
        callScriptFunction=function(name,id,index)
            assert(id==99)
            if name=='phase4SkinCounts' then return mark('skin') end
            if name=='getWristState' then return mark('w'..index) end
            assert(name=='getRCMStats')
            return mark('stats')
        end,
        getObjectSpecialProperty=function(h) return mark('p'..h) end,
        getObjectInt32Param=function(h,k) assert(k==21) return mark('v'..h) end,
        getJointPosition=function(h) return mark('j'..h) end,
        getObjectMatrix=function(cam,k) assert(cam==98 and k==-1) return mark('camera') end
    }
end
"""
        after = """
local function sample(serial,token)
    return stationMirror(99,98,3.5,string.rep(token,32),{2,3,4},{1,2,3,4,5,6},{7,8,9},serial)
end
assert(mirrorReady())
local serial,row=sample(1,'a')
assert(not mirrorReady() and serial==1 and row.nonce==string.rep('a',32))
assert(table.concat(log,',')=='skin,p9,p8,p7,v9,v8,v7,j6,j5,j4,j3,j2,j1,w4,w3,w2,stats,camera')
assert(row.wrist[1]=='w2' and row.properties[1]=='p7' and row.joints[6]=='j6' and row.layer[1]=='v7')
assert(not pcall(sample,2,'a') and not pcall(sample,1,'b') and not pcall(sample,3,'c'))
stamp=4
assert(not pcall(sample,2,'d') and #log==18)
stamp=3.5
assert(sample(2,'b')==2 and #log==36)
"""
        LuaRuntime().run(before+mirror.LUA.read_text(encoding='ascii')+after)

    def test_costs(self):
        sample = [{'ns':{'ordinary':a,'mirror':b}} for a,b in ((8,2),(9,3),(8,4),(7,2))]
        self.assertTrue(mirror.stats(sample,4)['faster'])
        with self.assertRaises(ValueError):
            mirror.stats(sample,5)
        sample[0]['ns']['mirror'] = 100
        self.assertFalse(mirror.stats(sample,4)['faster'])

    def test_archive(self):
        folder = HOME/ID
        report,lock,rows,plan = [read(folder/(k+'.json')) for k in ('summary','lock','scores','registration')]
        self.assertEqual(sha(folder/'summary.json'),'41033e3ef2904cd30f32731304929627d1c944136b2f35312cd12c10c1227cef')
        self.assertEqual(report['scores'],sha(folder/'scores.json'))
        self.assertEqual(report['lock'],sha(folder/'lock.json'))
        self.assertEqual(lock['registration.json'],sha(folder/'registration.json'))
        self.assertEqual(lock['outcomes.json'],sha(folder/'outcomes.json'))
        self.assertEqual(read(folder/'outcomes.json'),dict.fromkeys(mirror.SLOTS,'completed'))
        self.assertEqual(plan['comparison']['controllers'],read(mirror.BASE/'registration.json')['comparison']['controllers'])
        for f,pin in plan['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/f),pin,f)
        self.assertEqual(report,dict(mirror.summarize(rows),lock=report['lock'],scores=report['scores']))
        self.assertTrue(report['physical'] and report['passed'])
        self.assertEqual((report['matched'],report['all']['wins'],report['states']),(64,64,576))
        self.assertFalse(any(report[k] for k in ('qualification','authority','cuts','images','new_families')))
        for view in ('work','review'):
            for first in ('ordinary','mirror'):
                group = report[view+'_'+first]
                self.assertTrue(group['faster'] and group['paired_median_ms']>0)
                self.assertEqual(group['n'],16)
        for field in ('scripts','serial','nonce','order','refs','stamp','ns'):
            bad = deepcopy(rows)
            a,b = bad[mirror.SLOTS[0]]['trips'][0]['checks']
            if field=='scripts':
                b[field] = [a[field][0]]*2
            elif field=='refs':
                b[field]['mirror'] = '0'*64
            elif field=='ns':
                b[field]['mirror'] = 0
            elif field=='stamp':
                b[field] += .01
            else:
                b[field] = a[field]
            with self.subTest(field=field),self.assertRaises(ValueError):
                mirror.summarize(bad)


if __name__=='__main__':
    unittest.main()
