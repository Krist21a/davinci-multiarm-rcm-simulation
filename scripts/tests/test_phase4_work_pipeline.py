"""Small numerical fixtures only. No simulator, optical models or stored images."""
from hashlib import sha256
import math
from pathlib import Path
import sys
from threading import Event, current_thread, main_thread
from types import SimpleNamespace as Namespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import phase4_work_pipeline as host

W,H = 53,37


def buffers():
    color = np.arange(3*H*W,dtype=np.uint8).tobytes()
    values = [-np.inf,-.01,-0.,0.,1.e-6,.014,.15,.296,.299998,.299999,.30,np.inf,np.nan]
    meters = np.resize(np.array(values,dtype='<f4'),(H,W))
    return color,meters.tobytes()


def fingerprint(arrays):
    return sha256(b''.join(x.tobytes(order='C') for x in arrays)).hexdigest()


class Fixture:
    def __init__(self,seed=123):
        self.raw = buffers()
        self.rng = np.random.default_rng(seed)
        self.stamp = .25
        self.joints = np.zeros(6)
        self.jaws = np.zeros(2)
        self.port = Namespace(q=lambda:self.joints,grip=lambda:self.jaws,closed=lambda:True,
                              safe=lambda:True,closures=0)
        self.plan = dict(views=dict(ecm_work=np.eye(3)))
        self.reader = Namespace(stamp=-1.,failed=False,sim=self,sequence=0,capture=self.capture)
        self.w = Namespace(markers=False,receiver=self.reader,sim=self,cam=5,view=6,
                           far=.30,target_of=lambda k:np.eye(3))
        self.stream = Namespace(stamp=-np.inf,seen=set())
        self.camera = Namespace(failed=False)
        self.events = []
        self.after = lambda:None
        self.fault = lambda record:None

    def getSimulationTime(self):
        return self.stamp

    def capture(self,sensor,stamp,role):
        assert current_thread() is main_thread() and role == 'work'
        self.events.append('shutter')
        self.reader.sequence += 1
        self.reader.stamp = stamp
        lens = dict(width=W,height=H,angle=math.radians(36),omit=True)
        reply = dict(before=lens.copy(),during=lens.copy(),after=lens.copy(),sensor=sensor,
                     stamp=stamp,serial=self.reader.sequence)
        self.after()
        return self.raw,reply

    def stationary(self,sim,port,stamp,q,jaws):
        assert current_thread() is main_thread()
        self.events.append('sync')
        if (stamp != sim.getSimulationTime() or not np.array_equal(q,port.q())
                or not np.array_equal(jaws,port.grip()) or not port.closed() or port.closures):
            raise ValueError('moving')
        return stamp

    def infer(self,stream,camera,arrays,token,stamp,q):
        assert current_thread() is main_thread() and not q.flags.writeable
        assert not camera.failed and all(x.flags.c_contiguous and not x.flags.writeable for x in arrays)
        self.events.append('infer')
        if token != fingerprint(arrays) or token in stream.seen or stamp <= stream.stamp:
            raise ValueError('invalid binding')
        stream.stamp = stamp
        stream.seen.add(token)
        ns = dict(sensors=100,original=100,assisted=100,wall=300)
        timing = dict(image=token,pixels=token,stamp=stamp,ns=ns,edge_ms=.00005,blade_ms=.0001)
        record = dict(timing=timing,photo=dict(digest=token))
        self.fault(record)
        return record

    def run(self):
        return host.measure(self,self.rng,self.stream,self.camera,self)


class Pipeline(unittest.TestCase):
    def setUp(self):
        for module in (host.shutter,host.packet):
            self.enterContext(patch.dict(module.VIEWS,work=(W,H,36)))

    def assert_latched(self,f,exception=ValueError):
        with self.assertRaises(exception):
            f.run()
        self.assertTrue(f.reader.failed and f.camera.failed)
        count = len(f.events)
        f.stamp += 1
        with self.assertRaises(ValueError):
            f.run()
        self.assertEqual(count,len(f.events))

    def test_bytes_masks_rows_and_next_rng_state(self):
        for seed in (0,3,215,4149600):
            f = Fixture(seed)
            control = np.random.default_rng(seed)
            for index in range(4):
                f.stamp += .25
                want = host.packet.packet('work',host.packet.sensor_arrays('work',*f.raw,control))
                arrays,stamp,q,jaws,record = f.run()
                self.assertEqual([a.tobytes() for a in arrays],[a.tobytes() for a in want])
                self.assertEqual(f.rng.bit_generator.state,control.bit_generator.state)
                self.assertEqual(record['photo']['digest'],fingerprint(want))
                self.assertEqual((record['shutter']['serial'],stamp),(index+1,f.stamp))
                self.assertEqual(f.events[-4:],['shutter','sync','infer','sync'])
                self.assertFalse(any(np.shares_memory(a,b) for a,b in ((q,f.joints),(jaws,f.jaws))))

    def test_hash_overlaps_sync_and_finishes_before_reader(self):
        f = Fixture()
        entered,permit,done = Event(),Event(),Event()
        sync,original = f.stationary,host.suffix
        def blocked(*args):
            self.assertIsNot(current_thread(),main_thread())
            entered.set()
            self.assertTrue(permit.wait(3))
            value = original(*args)
            done.set()
            return value
        def stationary(*args):
            self.assertTrue(entered.wait(3))
            permit.set()
            return sync(*args)
        f.stationary = stationary
        f.fault = lambda _:self.assertTrue(done.is_set())
        with patch.object(host,'suffix',blocked):
            f.run()

    def test_clock_includes_first_draw_join_and_final_guard(self):
        f = Fixture()
        samples = [0,10,20_000_010,30_000_010,40_000_010,50_000_010,99_999_990,100_000_001]
        with patch.object(host,'perf_counter_ns',side_effect=samples):
            record = f.run()[-1]
        ns,timing = record['host_ns'],record['timing']
        self.assertEqual(ns['total'],100_000_001)
        for changed in (dict(ns,sync=0),dict(ns,binding=1),dict(ns,total=100_000_000)):
            with self.assertRaises(ValueError):
                host.validate_clock(changed,timing)
        for bad in (dict(timing,blade_ms=.01),dict(timing,ns=dict(timing['ns'],wall=301))):
            with self.assertRaises(ValueError):
                host.validate_clock(ns,bad)

    def test_refuse_before_drawing_or_rendering(self):
        faults = [lambda f:setattr(f.w,'markers',True),lambda f:setattr(f.w,'far',.6),
                  lambda f:setattr(f.reader,'sim',None),lambda f:setattr(f.port,'closures',1),
                  lambda f:setattr(f.port,'closed',lambda:False),lambda f:setattr(f.port,'safe',lambda:False),
                  lambda f:setattr(f.w,'target_of',lambda k:np.zeros(3)),lambda f:setattr(f,'stamp',np.nan),
                  lambda f:setattr(f.stream,'stamp',.25),lambda f:setattr(f.reader,'stamp',.26),
                  lambda f:f.joints.fill(np.inf),lambda f:f.jaws.fill(np.nan)]
        for fault in faults:
            f = Fixture()
            state = f.rng.bit_generator.state
            fault(f)
            self.assert_latched(f)
            self.assertEqual(f.events,[])
            self.assertEqual(f.rng.bit_generator.state,state)

    def test_no_partial_or_mutable_frame(self):
        a,b = buffers()
        for raw in ((a[:-1],b),(a,b[4:]),(bytearray(a),b),(a,bytearray(b)),(a,bytes(len(b)))):
            f = Fixture()
            f.raw = raw
            self.assert_latched(f)
            self.assertNotIn('infer',f.events)

    def test_change_before_or_after_inference(self):
        for fault in (lambda f:f.joints.fill(.05),lambda f:f.jaws.fill(.02),
                      lambda f:setattr(f,'stamp',.5),lambda f:setattr(f.port,'closures',1)):
            f = Fixture()
            f.after = lambda:fault(f)
            self.assert_latched(f)
            self.assertNotIn('infer',f.events)
            f = Fixture()
            f.fault = lambda record:fault(f)
            self.assert_latched(f)
            self.assertEqual(f.events[-2:],['infer','sync'])

    def test_stale_image_serial_clock_or_reader_digest(self):
        for mutate in (lambda r:r['photo'].update(digest='0'*64),
                       lambda r:r['timing'].update(pixels='1'*64),
                       lambda r:r['timing'].update(stamp=.28),
                       lambda r:setattr(f.reader,'sequence',3)):
            f = Fixture()
            f.fault = mutate
            self.assert_latched(f)
        f = Fixture()
        f.run()
        f.stamp += .25
        f.rng = np.random.default_rng(123)
        self.assert_latched(f)

    def test_no_crossed_camera_or_changed_view(self):
        for fault in (lambda f:setattr(f.w,'cam',4),lambda f:setattr(f.w,'markers',True),
                      lambda f:setattr(f.w,'receiver',Namespace(failed=True))):
            f = Fixture()
            f.after = lambda:fault(f)
            self.assert_latched(f)
            self.assertNotIn('infer',f.events)
        for change in (lambda r:r.update(serial=2),lambda r:r.update(sensor=3),
                       lambda r:r['during'].update(angle=math.radians(20))):
            f = Fixture()
            acquire = f.reader.capture
            def wrong(*args):
                raw,reply = acquire(*args)
                change(reply)
                return raw,reply
            f.reader.capture = wrong
            self.assert_latched(f)
            self.assertNotIn('infer',f.events)

    def test_worker_failure_drained_and_rejected(self):
        for name in ('prefix','suffix'):
            f = Fixture()
            threads = []
            def fail(*args):
                threads.append(current_thread())
                raise RuntimeError('worker')
            with patch.object(host,name,fail):
                self.assert_latched(f,RuntimeError)
            self.assertNotIn('infer',f.events)
            self.assertEqual(len(threads),1)
            self.assertFalse(threads[0].is_alive())


if __name__ == '__main__':
    unittest.main()
