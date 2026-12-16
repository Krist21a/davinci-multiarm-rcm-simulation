"""Exact fixed-role image transport on the same ECM as the retained WORK lens."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import math
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from run_phase4_hold_transport import ROLES,first,old,packet,lens,check
import phase4_fixed_response as response
import phase4_station_observe as sensor
import verify_phase4_role_camera as build

KEYS = tuple((t,i,k) for t in ROLES for i,k in
             ([(1,'wide'),(2,'wide'),(2,'narrow')] if t=='arrival' else [(1,'wide')]))
CLOCKS = ('prepare','render','read','transfer','finish')
VIEWS = dict(wide=(1280,960,70),narrow=(2560,1920,20))


def validate(reply,cam,stamp,num):
    check(type(num) is int and 1<=num<=len(KEYS),'invalid role serial')
    tag,_,kind = KEYS[num-1]
    w,h,deg = VIEWS[kind]
    initial = lens.NORMAL if num==1 else lens.WORK
    check(type(reply) is dict
          and set(reply)=={'sensor','stamp','serial','work','before','during','after','seconds'}
          and all(type(reply[k]) is int for k in ('sensor','serial','work'))
          and reply['sensor']==cam and type(reply['stamp']) in (int,float) and reply['stamp']==stamp
          and reply['serial']==num and reply['work']==old.control.ORDER.index(tag)
          and first.shutter.matches(reply['before'],initial) and first.shutter.matches(reply['before'],reply['after'])
          and first.shutter.matches(reply['during'],dict(width=w,height=h,angle=math.radians(deg),omit=True))
          and set(reply['seconds'])==set(CLOCKS)
          and all(type(v) in (int,float) and math.isfinite(v) and v>=0. for v in reply['seconds'].values()),
          'invalid role capture')


class Reader(lens.Retained):
    count = 0
    last_role = -1.

    def auxiliary(self,cam,stamp,tag,index,kind):
        check(not self.failed,'previous failure')
        self.failed = True
        check(self.count<len(KEYS) and KEYS[self.count]==(tag,index,kind)
              and type(cam) is int and cam>=0 and self.sensor in (None,cam)
              and type(stamp) in (int,float) and math.isfinite(stamp) and stamp>=0. and stamp>self.stamp
              and (stamp==self.last_role if index==2 else stamp>self.last_role)
              and self.sequence==old.control.ORDER.index(tag),'unpaired auxiliary request')
        self.sensor = cam
        w,h,_ = VIEWS[kind]
        if kind not in self.buffers:
            with patch.object(first.local,'SIZES',build.SIZES):
                self.buffers[kind] = first.local.Buffer(w,h)
        page = self.buffers[kind]
        key,nonce = page.request()
        seq = self.count+1
        reply = self.sim.callScriptFunction('roleCapture',self.script,cam,stamp,key,nonce,seq)
        validate(reply,cam,stamp,seq)
        raw = page.receive()
        check(len(raw[0])==3*w*h and len(raw[1])==4*w*h and self.sim.getSimulationTime()==stamp,
              'camera moved or short image')
        self.last_role,self.count,self.failed = stamp,seq,False
        return raw,reply

    def capture(self,cam,stamp,role):
        order = old.control.ORDER
        if self.sequence>=len(order) or self.count!=sum(order.index(t)<=self.sequence for t,_,_ in KEYS) or (
                order[self.sequence] in ROLES and self.last_role!=stamp):
            self.failed = True
            raise ValueError('unpaired WORK exposure')
        return super().capture(cam,stamp,role)


def prefix(kind,raw):
    w,h,_ = VIEWS[kind]
    rgb = first.host.readonly(np.frombuffer(raw,np.uint8).reshape(h,w,3)[::-1])
    return rgb,sha256(memoryview(rgb).cast('B'))


def expose(w,tag,index,kind,stamp,seed):
    start = perf_counter_ns()
    noise = [ROLES.index(tag),('wide','narrow').index(kind)]
    with ThreadPoolExecutor(max_workers=1) as pool:
        rng = np.random.default_rng(np.random.SeedSequence([seed,index],spawn_key=noise))
        draw = first.host.Draw(pool,rng,kind)
        requested = perf_counter_ns()
        raw,receipt = w.receiver.auxiliary(w.cam,stamp,tag,index,kind)
        sent = perf_counter_ns()
        a = pool.submit(prefix,kind,raw[0])
        _,z,valid = packet.sensor_arrays(kind,*raw,draw)
        z,valid = first.host.readonly(z),first.host.readonly(valid)
        check(draw.used,'missing sensor draw')
        pending = pool.submit(first.host.suffix,a,z,valid)
        decoded = perf_counter_ns()
        arrays = packet.packet(kind,(a.result()[0],z,valid))
        rgb,digest = pending.result()
        check(rgb is arrays[0] and all(not p.flags.writeable for p in arrays),'changed packet')
    end = perf_counter_ns()
    times = (start,requested,sent,decoded,end)
    return arrays,dict(file=f'{index:02}_{tag}_{kind}.npz',noise=noise,digest=digest,shutter=receipt,
                       acquisition_ms=(end-start)*1.e-6,parts_ns=[b-a for a,b in zip(times,times[1:])])


def read_entry(pipe,narrow,meta,wide,detail):
    start = perf_counter_ns()
    mapped = response.mapped(wide[0]),wide[1]
    token = sensor.optics.fingerprint(mapped)
    prep = (perf_counter_ns()-start)*1.e-6
    result = sensor.read_pair(pipe,narrow,(meta,mapped),detail)
    result.update(input_sha=token,prep_ms=prep,wide_ms=result['wide_ms']+prep,total_ms=result['total_ms']+prep,
                  full_ms=(perf_counter_ns()-start)*1.e-6)
    return result
