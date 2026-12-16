"""Consecutive WORK exposures must restore the lens, reject drift and preserve every paired result."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/folder) for folder in ('tests','task','analysis','vision')]
from test_lua_safety import LuaRuntime
import run_phase4_retained_work as held
from run_phase4_retained_work import WORK,NORMAL,read,sha


def session(i):
    return dict(initial=NORMAL.copy() if i == 1 else WORK.copy(),
                final=NORMAL.copy() if i == 9 else WORK.copy(),
                seconds=dict.fromkeys(held.CLOCKS,0.))


class Consecutive(unittest.TestCase):
    def test_production_lua_closes_and_does_not_retry(self):
        before = """
local function exercise(fault)
    local serial,stamp,clock,renders,settings = 0,0,0,0,0
    local size,angle,omit = {640,480},math.rad(70),false
    local sim={
        visionfloatparam_perspective_angle=1,
        getVisionSensorRes=function() return size end,
        getObjectFloatParam=function() return angle end,
        getBoolProperty=function() return omit end,
        setBoolProperty=function(_,_,value) omit=value end,
        setObjectFloatParam=function(_,_,value) angle=value end,
        setIntArray2Property=function(_,_,value) size=value settings=settings+1 end,
        getSimulationTime=function() return stamp end,
        getSystemTime=function() clock=clock+.001 return clock end,
        handleVisionSensor=function()
            renders=renders+1
            if fault=='render' and renders==3 then error('no frame') end
            if fault=='clock' and renders==3 then stamp=stamp+.01 end
            return 1
        end,
    }
    local function localCameraRead(cam,name,nonce,n,w,h)
        if fault=='copy' and n==3 then error('no data') end
        assert(w==1152 and h==1088 and cam==21)
        serial=n
        return stamp,n
    end
"""
        after = """
    local function take(i)
        stamp=i
        return pcall(retainedWorkCapture,21,stamp,('a'):rep(32),('b'):rep(32),i,1152,1088)
    end
    for i=1,9 do
        if fault=='lens' and i==3 then size={320,200} end
        local ok,reply=take(i)
        if fault and i==3 then
            assert(not ok and not take(i+1))
            break
        end
        assert(ok and reply.shutter.serial==i and reply.shutter.stamp==stamp)
        assert(reply.session.initial.width==(i==1 and 640 or 1152))
        assert(reply.session.final.width==(i==9 and 640 or 1152))
        assert(reply.session.seconds.render>0 and settings==(i==9 and 2 or 1))
    end
    assert(settings==2 and size[1]==640 and size[2]==480 and angle==math.rad(70) and not omit)
    assert(releaseWorkLens() and settings==2)
    if not fault then assert(renders==9 and not take(10)) end
end
exercise(nil)
for _,mode in ipairs({'render','clock','copy','lens'}) do exercise(mode) end
"""
        LuaRuntime().run(before+held.LUA.read_text(encoding='ascii')+'\n'+after)

    def test_first_last_and_retained_readback(self):
        for i in range(1,10):
            held.validate_session(session(i),i)
            for key in ('initial','final'):
                obj = session(i)
                obj[key]['omit'] = not obj[key]['omit']
                with self.assertRaises(ValueError):
                    held.validate_session(obj,i)
        for i in (True,0,10):
            with self.assertRaises(ValueError):
                held.validate_session(session(i),i)
        for v in (-.01,math.nan,math.inf,True):
            wrong = session(3)
            wrong['seconds']['render'] = v
            with self.assertRaises(ValueError):
                held.validate_session(wrong,3)

    def test_receiver_stops_on_duplicate_stamp_and_bad_reply(self):
        class Fake:
            stamp = 1.
            misread = False
            def callScriptFunction(self,name,script,sensor,stamp,key,nonce,i,w,h):
                return dict(session=session(i),shutter=dict(before=WORK,during=WORK,after=WORK,
                            sensor=sensor,stamp=stamp,serial=i+int(self.misread)))
            def getSimulationTime(self):
                return self.stamp
        class Page:
            def __init__(self,w,h):
                self.count = w*h
            def request(self):
                return 'a'*32,'b'*32
            def receive(self):
                return range(self.count*3),range(self.count*4)
        self.enterContext(patch.object(held.local,'Buffer',Page))
        self.enterContext(patch.dict(held.shutter.VIEWS,work=held.window.VIEW))
        for issue in ('old','changed','bad','role'):
            sim = Fake()
            reader = held.Retained(sim,2)
            reader.capture(21,1.,'work')
            sim.misread = issue == 'bad'
            sim.stamp = 1. if issue == 'old' else 2.
            with self.assertRaises(ValueError):
                reader.capture(22 if issue == 'changed' else 21,sim.stamp,'review' if issue=='role' else 'work')
            self.assertTrue(reader.failed)
            self.assertEqual(reader.sequence,1)
            with self.assertRaises(ValueError):
                reader.capture(21,3.,'work')

    def test_integrity_of_real_pairs_and_original_timelimit(self):
        folder = held.HOME
        path = folder/'audit'
        audit_start = read(path/'start.json')
        result = read(path/'summary.json')
        lock = read(folder/'shadow-lock.json')
        self.assertEqual(sha(path/'summary.json'),'b9562f0ffd26199cd1c2e3d080945bb69e4d66f4852d816c9a9afb9d7d59ef76')
        self.assertEqual(sha(path/'start.json'),result['start'])
        self.assertEqual(sha(path/'scores.json'),result['scores'])
        self.assertEqual(sha(folder/'shadow-lock.json'),audit_start['lock'])
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'finish.json'),lock['capture'])
        self.assertEqual(sha(held.CONTROL/'summary.json'),audit_start['control'])
        self.assertEqual(sha(held.SPEC),audit_start['protocol'])
        self.assertEqual(sha(Path(held.__file__)),audit_start['analysis'])
        registration = read(folder/'start.json')
        self.assertEqual(registration['protocol'],read(held.SPEC))
        for name,pin in registration['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        data = read(path/'scores.json')
        sessions = {s:[r['session'] for r in data[s]['measurements']] for s in held.audit.SLOTS}
        for s in held.audit.SLOTS:
            for i,r in enumerate(data[s]['measurements'],1):
                self.assertEqual(lock['files'][s][r['key']],r['shadow'])
                held.validate_session(r['session'],i)
        full = read(held.audit.BASE/'scores.json')
        control = read(held.CONTROL/'scores.json')
        rebuilt = held.summarize(data,full,sessions,control)
        self.assertTrue(all(result[k] == v for k,v in rebuilt.items()))
        total = result['clocks']['total']
        self.assertEqual(result['timely'],total['within_100']==18 and result['in_memory']['within_100']==18)
        self.assertFalse(result['motion_authority'] or result['passed'] or result['timely'])
        self.assertEqual((result['retained']['exact'],result['spatial'],result['replayed']),(18,18,18))
        self.assertEqual(total['within_100'],13)
        self.assertTrue(result['settled'] and result['retained']['lower_median'])
        self.assertTrue(all(x>100 for x in result['retained']['first_ms']))
        if result['retained']['exact'] != 18 or total['within_100'] < 18:
            self.assertFalse(result['passed'])


    def test_comparison_checks_each_receipt(self):
        self.assertEqual(sha(held.SPEC),held.PIN)
        cfg = read(held.SPEC)
        self.assertEqual(sha(held.CONTROL/'summary.json'),cfg['window_summary'])
        baseline = read(held.CONTROL/'scores.json')
        records = {s:[session(i) for i in range(1,10)] for s in held.audit.SLOTS}
        paired = held.compare(baseline,baseline,records)
        self.assertEqual(paired['exact'],18)
        self.assertFalse(paired['lower_median'])
        for k in ('stamp','pixels','joints','candidate','reference'):
            bad = deepcopy(baseline)
            bad['view_5']['measurements'][1][k] = None
            self.assertEqual(held.compare(bad,baseline,records)['exact'],17)
        with self.assertRaises(ValueError):
            held.compare(baseline,baseline,dict(records,view_7=records['view_7'][:-1]))
