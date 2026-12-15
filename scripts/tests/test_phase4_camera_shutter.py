"""Exercise the two ends of the shutter on stubs, without opening the qualification dataset."""
import math
from pathlib import Path
import sys
from unittest.mock import patch
import unittest

from test_lua_safety import LuaRuntime

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import phase4_camera_shutter as shutter
import run_phase4_camera_shutter as bench
from run_phase4_camera_shutter import paired,packet,np


class Request:
    def __init__(self,reply=None,time=.25):
        self.reply,self.time = reply,time
        self.calls = 0

    def getSimulationTime(self):
        return self.time

    def callScriptFunction(self,name,script,sensor,stamp,key,nonce,number,w,h):
        self.calls += 1
        assert (name,script,key,nonce) == ('shutterCapture',5,'a'*32,'b'*32)
        prior = dict(width=12,height=8,angle=.32,omit=False)
        active = dict(width=w,height=h,angle=math.radians(w+1),omit=True)
        answer = dict(sensor=sensor,serial=number,stamp=stamp,before=prior,during=active,after=prior.copy())
        if self.reply:
            self.reply(answer)
        return answer


class Page:
    def __init__(self,w,h):
        self.n = w*h
        self.closed = False
        self.pending = False

    def request(self):
        assert not self.pending and not self.closed
        self.pending = True
        return 'a'*32,'b'*32

    def receive(self):
        assert self.pending
        self.pending = False
        return b'x'*(self.n*3),b'y'*(self.n*4)

    def close(self):
        self.closed = True


class SingleRender(unittest.TestCase):
    def test_actual_lua_on_stub_including_failed_cleanup(self):
        fixture = Path(__file__).with_name('phase4_camera_shutter_fixture.lua')
        text = shutter.local.LUA.read_text(encoding='ascii').replace('@MODULE@','test.dll')
        text += '\n'+shutter.LUA.read_text(encoding='ascii')
        LuaRuntime().run('local SHUTTER = [==[\n'+text+'\n]==]\n'+fixture.read_text(encoding='ascii'))

    def setUp(self):
        self.enterContext(patch.object(shutter.local,'Buffer',Page))
        self.enterContext(patch.object(shutter,'VIEWS',dict(work=(4,3,5),review=(8,6,9))))

    def test_reuse_only_the_buffer_never_a_frame(self):
        sim = Request()
        reader = shutter.Shutter(sim,5)
        for j,role in enumerate(('work','review','work'),1):
            sim.time = j/4
            pair,answer = reader.capture(9,sim.time,role)
            w,h,_ = shutter.VIEWS[role]
            self.assertEqual(tuple(map(len,pair)),(3*w*h,4*w*h))
            self.assertEqual(answer['serial'],j)
        pages = list(reader.buffers.values())
        self.assertEqual(len(pages),2)
        with self.assertRaises(ValueError):
            reader.capture(9,sim.time,'work')
        self.assertEqual(sim.calls,3)
        reader.close()
        self.assertTrue(all(p.closed for p in pages))
        with self.assertRaises(ValueError):
            reader.capture(9,1.,'work')

    def test_inconsistent_reply_latches_both_roles(self):
        changes = [lambda x:x.update(serial=True),lambda x:x.update(serial=2),
                   lambda x:x.update(sensor=7),lambda x:x.update(stamp=.27),
                   lambda x:x['during'].update(width=5),lambda x:x['after'].update(omit=True),
                   lambda x:x['before'].update(omit=0),lambda x:x['during'].update(omit=False),
                   lambda x:x['after'].update(angle=math.nan),lambda x:x['during'].update(angle=.32),
                   lambda x:x.update(unregistered=1),lambda x:x.pop('after')]
        for change in changes:
            sim = Request(change)
            reader = shutter.Shutter(sim,5)
            with self.assertRaises(ValueError):
                reader.capture(9,.25,'work')
            with self.assertRaises(ValueError):
                reader.capture(9,.50,'review')
            self.assertTrue(reader.failed)
            self.assertEqual((sim.calls,reader.sequence),(1,0))
            reader.close()

    def test_clock_drift_and_truncated_transfer(self):
        reader = shutter.Shutter(Request(time=.26),5)
        with self.assertRaises(ValueError):
            reader.capture(9,.25,'work')
        self.assertTrue(reader.failed)
        reader.close()
        reader = shutter.Shutter(Request(),5)
        with patch.object(Page,'receive',return_value=(b'abc',b'z')), self.assertRaises(ValueError):
            reader.capture(9,.25,'work')
        self.assertTrue(reader.failed)
        reader.close()


class Synthetic:
    """Tiny, changing buffer patterns. No scene, recorded image or estimator is loaded."""
    visionfloatparam_perspective_angle = 37
    def __init__(self):
        self.tick = 0
        self.renders = 0
        self.angle = .3
        self.omit = False
        self.size = [16,12]
        self.count = 0
        self.change = False

    def getSimulationTime(self):
        return self.tick*.05

    def step(self):
        self.tick += 1

    def setObjectPosition(self,shape,xyz):
        pass

    def getVisionSensorRes(self,sensor):
        return self.size.copy()

    def setIntArray2Property(self,sensor,key,pair):
        self.size = list(pair)

    def getObjectFloatParam(self,sensor,key):
        return self.angle

    def setObjectFloatParam(self,sensor,key,value):
        self.angle = value

    def getBoolProperty(self,sensor,key):
        return self.omit

    def setBoolProperty(self,sensor,key,value):
        self.omit = value

    def handleVisionSensor(self,sensor):
        assert self.omit
        self.renders += 1
        return self.count if self.tick%2 else (self.count,[])

    def callScriptFunction(self,method,script,sensor,*args):
        if method == 'shutterCapture':
            stamp,key,nonce,seq,w,h = args
            before = bench.lens(self,sensor)
            angle = packet.VIEWS['work' if w==16 else 'review'][2]
            active = dict(width=w,height=h,angle=math.radians(angle),omit=True)
            self.renders += 1
        else:
            assert method == 'localCameraRead'
            key,nonce,seq,w,h = args
            stamp = self.getSimulationTime()
        colour = (np.arange(3*w*h,dtype=np.uint8)+self.tick).tobytes()
        depth = np.linspace(.01,.2,w*h,dtype='<f4').tobytes()
        if method == 'shutterCapture' and self.change:
            colour = bytes([colour[0]^1])+colour[1:]
        block = shutter.local.SharedMemory(name='P4_RGBD_'+key)
        try:
            assert block.buf[:64] == (key+nonce).encode()
            block.buf[64:64+7*w*h] = colour+depth
            block.buf[:64] = (nonce+key).encode()
        finally:
            block.close()
        if method == 'localCameraRead':
            return stamp,seq
        return dict(sensor=sensor,stamp=stamp,serial=seq,before=before,during=active,after=before.copy())


class MatchedShutters(unittest.TestCase):
    def setUp(self):
        sizes = dict(work=(16,12,36),review=(20,16,20))
        self.enterContext(patch.dict(packet.VIEWS,sizes))
        self.enterContext(patch.dict(shutter.VIEWS,sizes))
        self.enterContext(patch.object(shutter.local,'SIZES',((16,12),(20,16))))
        self.sim = Synthetic()
        self.readers = dict(mapped=shutter.local.Camera(self.sim,3),shutter=shutter.Shutter(self.sim,4))
        for v in self.readers.values():
            self.addCleanup(v.close)

    def series(self):
        result = []
        for i in range(20):
            for role in ('work','review'):
                row = bench.position(self.sim,self.readers,8,3,role,i)
                self.assertTrue(shutter.matches(bench.lens(self.sim,3),paired.original(role,i)))
                # Never use wall timing from a stub to assert a speed improvement.
                for k,v in row['readings'].items():
                    v.update(sensor_ns=3 if k == 'mapped' else 2,host_ns=5 if k == 'mapped' else 4)
                result.append(row)
        return result

    def test_alternation_two_renders_and_gates(self):
        rows = self.series()
        self.assertEqual((self.sim.tick,self.sim.renders),(40,80))
        self.assertTrue(paired.summarize(rows)['passed'])
        for offset in range(4):
            starts = [next(iter(v['readings'])) for v in rows[offset::4]]
            self.assertEqual(starts.count('mapped'),5)
        for i,row in enumerate(rows[:10:2]):
            row['readings']['shutter']['host_ns'] = 6
            self.assertEqual(paired.summarize(rows)['passed'],i<4)

    def test_size_regime_clock_and_digest(self):
        from copy import deepcopy
        series = self.series()
        for edit in ('rng','native','noisy','stamp','sensor_ns','restored','serial','missing'):
            data = deepcopy(series)
            row = data[4]['readings']['mapped']
            if edit == 'missing':
                data.pop()
            elif edit == 'restored':
                row['restored']['angle'] = .1
            elif edit in ('serial','stamp'):
                row['reply'][edit] += 1
            elif edit == 'sensor_ns':
                row[edit] = row['host_ns']
            else:
                row[edit] = '0'*64
            with self.assertRaises(ValueError):
                paired.summarize(data)
        for row in series[::4]:
            row['readings']['shutter']['host_ns'] = 7
        self.assertFalse(paired.summarize(series)['views']['work']['host']['by_size']['same']['lower_median'])

    def test_failed_render_restores_every_setting(self):
        self.sim.count = -1
        with self.assertRaisesRegex(ValueError,'failed render'):
            bench.position(self.sim,self.readers,8,3,'review',0)
        self.assertTrue(shutter.matches(bench.lens(self.sim,3),paired.original('review',0)))
        self.assertEqual(self.readers['mapped'].sequence,0)

    def test_one_changed_byte_refuses_the_pair(self):
        self.sim.change = True
        with self.assertRaisesRegex(ValueError,'comparison failed'):
            bench.position(self.sim,self.readers,8,3,'work',0)

    def test_no_launch_while_qualification_active(self):
        schedule = 'a'*64
        events = []
        def event(action,phase,**fields):
            return dict(action=action,phase=phase,time_ns=len(events)+1,part='qualification',**fields)
        for name in ('verify','acquire','predict','audit'):
            events.append(event(name,'started'))
            with self.assertRaises(ValueError):
                paired.after_qualification(events,schedule)
            paired.after_qualification(events+[event(name,'error',code=1)],schedule)
            events.append(event(name,'finished',schedule=schedule))
            with self.assertRaises(ValueError):
                paired.after_qualification(events,schedule)
        events.append(event('gate','finished',receipt='b'*64))
        paired.after_qualification(events,schedule)
        with self.assertRaises(ValueError):
            paired.after_qualification(events,'c'*64)


class PublishedClocks(unittest.TestCase):
    def test_timing_floor_without_replaying_images(self):
        from hashlib import sha256
        import json
        cfg = json.loads(bench.SPEC.read_bytes())
        self.assertEqual(sha256(bench.SPEC.read_bytes()).hexdigest(),bench.PIN)
        self.assertEqual(cfg['cohort'],sha256(bench.SCHEDULE.read_bytes()).hexdigest())
        self.assertEqual((cfg['positions'],cfg['seed_base']),(paired.COUNT,paired.SEED))
        self.assertEqual(cfg['views'],{k:list(v) for k,v in packet.VIEWS.items()})
        self.assertEqual(packet.VIEWS,shutter.VIEWS)
        for study,name,count in [('mapped','measurements',16),('noise','clocks',8)]:
            folder = ROOT/'validation/task'/('phase4_'+study+'_work_v1')/'audit'
            summary,scores = [(folder/(k+'.json')).read_bytes() for k in ('summary','scores')]
            self.assertEqual(sha256(summary).hexdigest(),cfg[study])
            self.assertEqual(sha256(scores).hexdigest(),json.loads(summary)['scores'])
            rows = [r['host_ns'] for v in json.loads(scores).values() for r in v[name]]
            self.assertEqual(paired.host_budget(rows)['insufficient_even_if_free'],count)
            rows[-1]['total'] += 1
            with self.assertRaises(ValueError):
                paired.host_budget(rows)

    def test_live_supervisor_refused_before_importing_a_simulator_or_preparing_output(self):
        import json
        from hashlib import sha256
        from tempfile import TemporaryDirectory
        driver = Path(bench.__file__).with_name('run_phase4_projected_cohort.py')
        schedule = sha256(bench.SCHEDULE.read_bytes()).hexdigest()
        with TemporaryDirectory() as directory:
            log = Path(directory)/'events.jsonl'
            start = dict(schedule=schedule,driver=sha256(driver.read_bytes()).hexdigest())
            log.with_name('start.json').write_text(json.dumps(start),encoding='utf8')
            events = [dict(part='qualification',action='verify',phase='started',time_ns=1),
                      dict(part='qualification',action='verify',phase='finished',time_ns=2,schedule=schedule),
                      dict(part='qualification',action='acquire',phase='started',time_ns=3)]
            log.write_text('\n'.join(map(json.dumps,events)),encoding='utf8')
            with patch.object(bench,'EVENTS',log), self.assertRaisesRegex(ValueError,'qualification is still active'):
                bench.run(None)
            self.assertEqual(len(list(Path(directory).iterdir())),2)


if __name__ == '__main__':
    unittest.main()
