"""Paired camera restoration, immutable references and first-failure accounting."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn','tests')]
import run_phase4_hold_transport as live
from run_phase4_hold_transport import build,lens,read,sha
import phase4_hold_transport_audit as audit
from phase4_hold_session import Session


class PairedCamera(unittest.TestCase):
    def test_interrupt_and_restore_without_consuming_work(self):
        before = """
local function exercise(fault)
    local serial,stamp,clock,renders = 0,0,0,0
    local size,angle,omit = {640,480},math.rad(70),false
    local sim={
        visionfloatparam_perspective_angle=1,
        getVisionSensorRes=function() return size end,
        getObjectFloatParam=function() return angle end,
        getBoolProperty=function() return omit end,
        setBoolProperty=function(_,_,value) omit=value end,
        setObjectFloatParam=function(_,_,value) angle=value end,
        setIntArray2Property=function(_,_,value) size=value end,
        getSimulationTime=function() return stamp end,
        getSystemTime=function() clock=clock+.001 return clock end,
        handleVisionSensor=function()
            renders=renders+1
            if fault=='render' and renders==4 then error('no frame') end
            if fault=='clock' and renders==4 then stamp=stamp+.01 end
            return 1
        end,
        getVisionSensorImg=function() return ('a'):rep(1280*960*3),size end,
        getVisionSensorDepth=function(cam,opt)
            assert(opt==1)
            if fault=='short' and renders==4 then return 'bad',size end
            return ('b'):rep(1280*960*4),size
        end
    }
    local function publish(name,nonce,rgb,z)
        return not (fault=='copy' and renders==4)
    end
    local function localCameraRead(cam,name,nonce,n,w,h)
        assert(w==1152 and h==1088 and cam==21 and serial+1==n)
        serial=n
        return stamp,n
    end
"""
        after = """
    local key,nonce=('a'):rep(32),('b'):rep(32)
    for i=1,9 do
        stamp=i
        if i~=2 then
            local j=i==1 and 1 or i-1
            local ok,reply=pcall(holdWideCapture,21,stamp,key,nonce,j)
            if fault and i==3 then
                assert(not ok and same(lens(21),working) and serial==2)
                assert(not pcall(holdWideCapture,21,stamp,key,nonce,j))
                assert(not pcall(retainedWorkCapture,21,stamp,key,nonce,i,1152,1088))
                assert(releaseWorkLens())
                break
            end
            assert(ok and reply.serial==j and reply.work==i-1 and same(reply.during,hd))
            assert(same(reply.before,reply.after) and same(reply.after,i==1 and normal or working))
        end
        assert(retainedWorkCapture(21,stamp,key,nonce,i,1152,1088).shutter.serial==i)
    end
    assert(same(lens(21),normal))
    if not fault then assert(serial==9 and renders==17 and wideSerial==8) end
end
exercise(nil)
for _,mode in ipairs({'clock','render','short','copy'}) do exercise(mode) end
"""
        build.LuaRuntime().run(before+build.script().decode('ascii')+'\n'+after)

    def test_stale_wide_and_time(self):
        for i,tag in enumerate(live.ROLES,1):
            work = live.old.control.ORDER.index(tag)
            orig = lens.NORMAL if i==1 else lens.WORK
            reply = dict(stamp=4.,sensor=16,serial=i,work=work,before=orig.copy(),after=orig.copy(),
                         during=live.WIDE.copy(),seconds=dict.fromkeys(lens.CLOCKS,0.))
            live.validate(reply,16,4.,i,work)
            for k,v in (('stamp',5.),('sensor',18),('serial',i+1),('work',work+1),
                        ('before',live.WIDE),('during',lens.WORK),('after',live.WIDE),
                        ('seconds',dict(reply['seconds'],render=float('nan')))):
                with self.assertRaises(ValueError):
                    live.validate(dict(reply,**{k:v}),16,4.,i,work)
        camera = live.Paired(None,3)
        with self.assertRaisesRegex(ValueError,'unpaired'):
            camera.capture(16,1.,'work')
        with self.assertRaisesRegex(ValueError,'previous'):
            camera.wide(16,1.,'reference')

    def test_no_cross_reference_or_unbound_source(self):
        s = Session(None,None,None)
        a,b,c = [(np.array([v]),np.array([v])) for v in (1.,2.,3.)]
        with self.assertRaises(ValueError):
            s.observe(900.,[a,b])
        s.reference = 900.,a,None,None,None
        for f,request in ((899.,[a,b]),(900.,[c,b]),(900.,[(a[0],b[1]),b])):
            with self.assertRaises(ValueError):
                s.observe(f,request)
        replay = dict(ms=55.,ids=[dict(source='file',digest='crop',stamp=4.)],measurement='missing')
        live_result = dict(replay,ms=35.,ids=[dict(source='pixels',digest='crop',stamp=4.)])
        origins = [dict(digest='pixels')]
        self.assertTrue(audit.agrees(live_result,replay,origins))
        for key,value in (('stamp',4.01),('source','file'),('digest','foreign')):
            bad = deepcopy(live_result)
            bad['ids'][0][key] = value
            self.assertFalse(audit.agrees(bad,replay,origins))
        self.assertFalse(audit.agrees(dict(live_result,measurement='in_band'),replay,origins))

    def test_one_clock_and_no_recovery(self):
        frames,rows,grades = {},{},{}
        for tag in live.ROLES:
            ids = [dict(source=t,digest=t) for t in (['arrival',tag] if tag in live.ROLES[2:] else [tag])]
            event = dict(ids=ids,ms=51.,current=None)
            frames[tag] = dict(shutter=dict(seconds={}),sensor=0,stamp=0.,acquisition_ms=147.,elapsed_ms=200.,
                               digest=tag,live=event)
            rows[tag] = deepcopy(event)
            grades[tag] = dict(counted=tag!='reference')
        def grade():
            with (patch.object(audit,'read',side_effect=[{live.AUX:frames},dict(rows=rows)]),
                  patch.object(live,'validate'),patch.object(audit.offline,'inspect',
                  return_value=dict(good=True,action='in_band'))):
                return audit.one(live,'a',dict(rows=grades))
        self.assertTrue(grade()['complete'])
        frames['near']['elapsed_ms'] = 200.001
        result = grade()
        self.assertEqual(result['first_break'],'near')
        self.assertTrue(result['rows']['park']['timely'])
        self.assertFalse(result['rows']['park']['counted'])
        frames['near']['elapsed_ms'] = 197.
        with self.assertRaises(ValueError):
            grade()


class TransportEvidence(unittest.TestCase):
    def test_sealed_provenance_and_independent_recalculation(self):
        folder = live.HOME/live.ID
        spec = read(live.SPEC)
        self.assertEqual(sha(live.SPEC),live.PIN)
        start = read(folder/'registration.json')
        self.assertEqual(start['passive_hold'],spec)
        self.assertEqual(start['closed_stage']['seed_base'],spec['seed_base'])
        for k,v in start['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        binary = read(folder/'build/summary.json')
        self.assertEqual(binary['binary'],start['module'])
        self.assertEqual(sha(folder/'build/summary.json'),spec['build'])
        self.assertEqual(sha(folder/'build/start.json'),binary['start'])
        expected = [dict(width=w,height=h,bytes=7*w*h,exact=True,rejected=4) for w,h in build.SIZES]
        self.assertEqual(binary['cases'],expected)
        lock = read(folder/'lock.json')
        self.assertEqual(sha(folder/'registration.json'),lock['registration.json'])
        check = read(folder/'hold/start.json')
        self.assertEqual(sha(folder/'lock.json'),check['lock'])
        self.assertEqual(check['registration'],lock['registration.json'])
        self.assertEqual(sha(folder/'hold/start.json'),read(folder/'hold/lock.json')['start'])
        motion,hold,transport = [read(folder/d/'summary.json') for d in ('audit','hold','transport')]
        self.assertEqual(motion['start'],check['registration'])
        self.assertEqual(motion['lock'],check['lock'])
        self.assertEqual(hold['lock'],sha(folder/'hold/lock.json'))
        self.assertEqual(hold['motion_summary'],sha(folder/'audit/summary.json'))
        self.assertEqual(transport['replay'],sha(folder/'hold/summary.json'))
        def verify(directory,summary,fn,*args):
            path = folder/directory/'scores.json'
            self.assertEqual(summary['scores'],sha(path))
            records = read(path)
            for k,v in fn(*args,records).items():
                self.assertEqual(summary[k],v,k)
            return records
        verify('audit',motion,audit.offline.control.summarize)
        replay = verify('hold',hold,lambda rows:audit.offline.summarize(live,rows,motion))
        results = verify('transport',transport,lambda rows:audit.summarize(live,rows,hold))
        self.assertFalse(motion['cut_authority'] or motion['advance_authority'] or motion['closures'])
        self.assertFalse(transport['authority'] or transport['qualification'] or transport['new_families'])
        for name,rec in results.items():
            self.assertEqual(list(rec['rows']),list(replay[name]['rows']))
            chain,stop = True,None
            for tag,row in rec['rows'].items():
                self.assertIn(name+'/hold_'+tag+'.npz',lock)
                ref = replay[name]['rows'][tag]
                self.assertEqual(row['acquisition_ms'],ref['acquisition_ms'])
                self.assertEqual(row['timely'],row['ms']<=200.)
                self.assertGreaterEqual(row['ms']+1.e-6,row['acquisition_ms']+row['reader_ms'])
                if row['matched']:
                    self.assertEqual(row['action'],ref['action'])
                if tag!='reference':
                    chain = chain and row['matched'] and row['timely'] and ref['counted']
                    if not chain and stop is None:
                        stop = tag
                self.assertEqual(row['counted'],tag!='reference' and chain)
            self.assertEqual(rec['first_break'],stop)
            self.assertEqual(rec['complete'],chain and len(rec['rows'])==len(live.ROLES))


if __name__=='__main__':
    unittest.main()
