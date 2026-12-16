"""Exercise actual role shutter code and the frozen stop-by-stop calibration."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn','tests')]
import run_phase4_role_stream as live
from run_phase4_role_stream import build,camera,read,sha,SLOTS,ROLES
import phase4_role_stream as audit


class RoleCamera(unittest.TestCase):
    def test_all_lenses_and_failed_restoration_path(self):
        before = """
local function exercise(fault)
    local serial,stamp,t,renders = 0,0,0,0
    local size,angle,omit = {640,480},math.rad(70),false
    local function bytes(n)
        return setmetatable({}, {__len=function() return n end,__tostring=function() return 'ok' end})
    end
    local sim = {
        visionfloatparam_perspective_angle=1,
        getVisionSensorRes=function() return size end,
        getObjectFloatParam=function() return angle end,
        getBoolProperty=function() return omit end,
        setBoolProperty=function(_,_,v) omit=v end,
        setObjectFloatParam=function(_,_,v) angle=v end,
        setIntArray2Property=function(_,_,v) size=v end,
        getSimulationTime=function() return stamp end,
        getSystemTime=function() t=t+.001 return t end,
        handleVisionSensor=function()
            renders=renders+1
            if size[1]==2560 then
                if fault=='render' then error('missing') end
                if fault=='time' then stamp=stamp+.01 end
            end
            return 1
        end,
        getVisionSensorImg=function() return bytes(size[1]*size[2]*3),size end,
        getVisionSensorDepth=function(_,mode)
            assert(mode==1)
            if size[1]==2560 and fault=='short' then return 'bad',size end
            return bytes(size[1]*size[2]*4),size
        end
    }
    local function publish(_,_,rgb,z)
        return rgb=='ok' and z=='ok' and not (fault=='copy' and size[1]==2560)
    end
    local function localCameraRead(cam,name,nonce,n,w,h)
        assert(w==1152 and h==1088 and cam==21 and serial+1==n)
        serial=n
        return stamp,n
    end
"""
        after = """
    local key,nonce=('a'):rep(32),('b'):rep(32)
    local j=0
    for i=1,9 do
        stamp=i
        for k=1,(i==2 and 0 or i==3 and 3 or 1) do
            j=j+1
            if j==4 and fault=='skip' then j=5 end
            if j==4 and fault=='drift' then stamp=stamp+.01 end
            local ok,reply=pcall(roleCapture,21,stamp,key,nonce,j)
            if fault and i==3 and k==3 then
                assert(not ok and same(lens(21),working) and serial==2)
                assert(not pcall(roleCapture,21,stamp,key,nonce,4))
                assert(not pcall(retainedWorkCapture,21,stamp,key,nonce,i,1152,1088))
                assert(releaseWorkLens() and same(lens(21),normal))
                return
            end
            assert(ok and reply.serial==j and reply.work==i-1)
            assert(same(reply.during,j==4 and detail or wide))
            assert(same(reply.before,reply.after) and same(reply.after,i==1 and normal or working))
        end
        assert(retainedWorkCapture(21,stamp,key,nonce,i,1152,1088).shutter.serial==i)
    end
    assert(not fault and same(lens(21),normal) and serial==9 and renders==19 and extra==10)
end
exercise()
for _,fault in ipairs({'skip','drift','short','time','render','copy'}) do exercise(fault) end
"""
        build.base.LuaRuntime().run(before+build.script().decode('ascii')+'\n'+after)

    def test_role_lens_time_and_order(self):
        for i,(tag,index,kind) in enumerate(camera.KEYS,1):
            work = live.old.control.ORDER.index(tag)
            init = live.lens.NORMAL if i==1 else live.lens.WORK
            w,h,a = camera.VIEWS[kind]
            before = dict(width=w,height=h,angle=math.radians(a),omit=True)
            reply = dict(stamp=4.,sensor=16,serial=i,work=work,before=init.copy(),after=init.copy(),
                         during=before,seconds=dict.fromkeys(camera.CLOCKS,0.))
            camera.validate(reply,16,4.,i)
            for k,v in (('stamp',5.),('sensor',18),('serial',i+1),('work',work+1),
                        ('before',before),('during',init),('after',before),
                        ('seconds',dict(reply['seconds'],read=float('nan')))):
                with self.assertRaises(ValueError):
                    camera.validate(dict(reply,**{k:v}),16,4.,i)
        for i in (0,11,True):
            with self.assertRaises(ValueError):
                camera.validate(reply,16,4.,i)
        for key in ('work','narrow','time'):
            channel = camera.Reader(None,5)
            with self.assertRaises(ValueError):
                if key=='work':
                    channel.capture(21,1.,'work')
                else:
                    channel.auxiliary(21,-1. if key=='time' else 1.,'reference',1,
                                      'narrow' if key=='narrow' else 'wide')
            self.assertTrue(channel.failed)

    def test_original_depth_draw_orientation_and_digest(self):
        h,w = 17,23
        rng = np.random.default_rng(251)
        color = rng.integers(0,256,(h,w,3),dtype=np.uint8)
        meters = rng.uniform(.09,.23,(h,w)).astype(np.float32)
        meters[:2] = .30
        meters[:,5] = 0.
        raw = color.tobytes(),meters.tobytes()
        class Camera:
            def auxiliary(self,*_):
                return raw,{}
        class World:
            receiver = Camera()
            cam = 16
        for kind,index in (('wide',1),('narrow',2)):
            with patch.dict(camera.VIEWS,{kind:(w,h,20)}),patch.dict(camera.packet.VIEWS,{kind:(w,h,20)}):
                arr,m = camera.expose(World(),'arrival',index,kind,2.,93)
                seed = np.random.SeedSequence([93,index],spawn_key=(1,int(kind=='narrow')))
                old = camera.packet.packet(kind,camera.packet.sensor_arrays(
                        kind,*raw,np.random.default_rng(seed)))
                self.assertEqual(m['digest'],camera.sensor.optics.fingerprint(old))
                self.assertEqual(m['acquisition_ms'],sum(m['parts_ns'])*1.e-6)
                for a,b in zip(arr,old,strict=True):
                    self.assertFalse(a.flags.writeable)
                    self.assertEqual(a.tobytes(),b.tobytes())

    def test_exact_stop_calibration_and_module_evidence(self):
        root = live.HOME/live.ID
        cfg = read(live.SPEC)
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(sha(live.GRID),cfg['calibration'])
        self.assertEqual(live.CAL['source'],sha(live.HOME/live.prior.ID/'lock.json'))
        self.assertEqual(live.expected('stage'),live.expected('reference'))
        for tag in ROLES:
            expected = live.expected(tag)
            actual = live.sensor.validate_camera(expected)
            live.check_camera(actual,expected)
            self.assertTrue(live.prior.same_pose(actual,live.sensor.validate_camera(live.CAL['initial'])))
            changed = deepcopy(expected)
            changed['cam_t'][0] += 1.e-14
            with self.assertRaises(ValueError):
                live.check_camera(actual,changed)
        self.assertEqual(sha(root/'build/summary.json'),cfg['build'])
        report = read(root/'build/summary.json')
        self.assertEqual(report['start'],sha(root/'build/start.json'))
        self.assertEqual(report['cases'],[dict(width=w,height=h,bytes=7*w*h,exact=True,rejected=4)
                                         for w,h in build.SIZES])
        for k,v in read(root/'build/start.json')['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)


class RecordedStream(unittest.TestCase):
    def setUp(self):
        self.root = live.HOME/live.ID
        self.motion = read(self.root/'audit/summary.json')
        self.scores = read(self.root/'observer/scores.json')
        self.result = read(self.root/'observer/summary.json')
        self.cfg = read(live.SPEC)
        self.previous = read(live.REPLAY/'physical.json')['times']['narrow']['median_ms']

    def test_seals_motion_and_camera_decisions(self):
        root = self.root
        batch,files = read(root/'registration.json'),read(root/'lock.json')
        start,lock = read(root/'observer/start.json'),read(root/'observer/lock.json')
        self.assertEqual(start['plan'],self.cfg)
        self.assertEqual(batch['sweep'],self.cfg)
        self.assertEqual(batch['module'],read(root/'build/summary.json')['binary'])
        self.assertEqual(batch['acquisition_sources'],start['sources'])
        for k,v in start['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        self.assertEqual(files['registration.json'],sha(root/'registration.json'))
        self.assertEqual(start['registration'],files['registration.json'])
        self.assertEqual(start['lock'],sha(root/'lock.json'))
        self.assertEqual(lock['start'],sha(root/'observer/start.json'))
        self.assertEqual(list(lock['files']),[n+'.json' for n in SLOTS])
        self.assertEqual(self.result['lock'],sha(root/'observer/lock.json'))
        self.assertEqual(self.result['scores'],sha(root/'observer/scores.json'))
        self.assertEqual(self.result['motion'],sha(root/'audit/summary.json'))
        self.assertEqual(self.motion['start'],files['registration.json'])
        self.assertEqual(self.motion['lock'],start['lock'])
        self.assertEqual(self.motion['scores'],sha(root/'audit/scores.json'))
        work = read(root/'audit/scores.json')
        for k,v in audit.work.summarize(work).items():
            self.assertEqual(self.motion[k],v,k)
        self.assertFalse(self.motion['closures'] or self.motion['cut_authority'] or self.motion['advance_authority'])
        for name,series in self.scores.items():
            tags = [t for t in work[name]['observations'] if t in ROLES]
            for key in ('live','replay'):
                self.assertEqual(list(series[key]['rows']),tags)
                rec = series[key]['entry']
                if rec:
                    self.assertEqual(rec['combined'],rec['total_ms']<=200.)
                    self.assertEqual(rec['passed'],all(rec[k] for k in
                                                       ('wide_time','narrow_time','wide_ok','narrow_ok')))
            photos = {f'{name}/sweep/{i:02}_{t}_{k}.npz' for t,i,k in camera.KEYS if t in tags}
            self.assertEqual({k for k in files if k.startswith(name+'/sweep/')},photos)
            for tag,row in series['live']['rows'].items():
                self.assertEqual(list(row['exposures']),['hold','wide','narrow'] if tag=='arrival' else ['hold'])
                self.assertGreaterEqual(row['unassigned_ms'],0.)
                for shot in row['exposures'].values():
                    self.assertAlmostEqual(sum(shot['host'].values()),shot['ms'],places=6)
                    self.assertEqual(set(shot['sensor']),set(camera.CLOCKS))
                if row['matched']:
                    other = series['replay']['rows'][tag]
                    for k in ('action','error','mad','rows','staging'):
                        self.assertEqual(row[k],other[k])

    def test_recompute_denominators_and_independent_clocks(self):
        def grade():
            return audit.summarize(self.cfg,self.scores,self.motion,self.previous)
        for k,v in grade().items():
            self.assertEqual(self.result[k],v,k)
        self.assertFalse(self.result['qualification'] or self.result['authority'] or self.result['new_families'])
        row = self.scores[SLOTS[0]]['live']['rows']['reference']
        row['matched'] = False
        self.assertFalse(grade()['optical_ok'])
        row['exposures']['hold']['ms'] = 200.001
        self.assertFalse(grade()['acquisition_ok'])
        self.motion['passed'] = False
        self.assertFalse(grade()['work_ok'])
        with self.assertRaises(ValueError):
            audit.summarize(self.cfg,dict(reversed(self.scores.items())),self.motion,self.previous)


if __name__=='__main__':
    unittest.main()
