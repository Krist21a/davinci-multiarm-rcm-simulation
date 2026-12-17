"""Each post-review WORK exposure starts and ends on the normal lens, as in the V9 shutter."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import phase4_resume_view as base
from phase4_resume_view import clock,check,s,script,seal,MODE,WORKER,conditions,SCENARIOS,World,camera

NORMAL = s.lens.NORMAL
WORK = s.lens.WORK


def state(sim,h):
    width,height = sim.getVisionSensorRes(h)
    return dict(width=width,height=height,angle=sim.getObjectFloatParam(h,sim.visionfloatparam_perspective_angle),
                omit=sim.getBoolProperty(h,'omitPacket1'))


def same(lens,wanted):
    return (set(lens)==set(wanted) and all(lens[k]==wanted[k] for k in ('width','height','omit'))
            and abs(lens['angle']-wanted['angle'])<1.e-6)


def validate(record,stamp):
    check(record['stamp']==stamp and record['restored'] and same(record['initial'],NORMAL)
          and same(record['during'],WORK) and same(record['final'],record['initial']),
          'invalid WORK round trip')


@contextmanager
def window(sim,h,record):
    initial = state(sim,h)
    stamp = sim.getSimulationTime()
    check(not record and same(initial,NORMAL),'unexpected initial camera')
    record.update(initial=initial,stamp=stamp,restored=False)
    param = sim.visionfloatparam_perspective_angle
    try:
        sim.setObjectFloatParam(h,param,WORK['angle'])
        sim.setIntArray2Property(h,'resolution',[WORK['width'],WORK['height']])
        sim.setBoolProperty(h,'omitPacket1',True)
        record['during'] = state(sim,h)
        check(same(record['during'],WORK) and sim.getSimulationTime()==stamp,'wrong native window')
        yield
    finally:
        sim.setBoolProperty(h,'omitPacket1',initial['omit'])
        sim.setObjectFloatParam(h,param,initial['angle'])
        sim.setIntArray2Property(h,'resolution',[initial['width'],initial['height']])
        final = state(sim,h)
        check(same(final,initial) and sim.getSimulationTime()==stamp,'unrestored native window')
        record.update(final=final,restored=True)


def install(sim,cam,script_handle):
    handles = base.install(sim,cam,script_handle)
    for i in range(2):
        record = {}
        with window(sim,cam,record),patch.dict(camera.packet.VIEWS,work=s.lens.window.VIEW):
            rendered = sim.handleVisionSensor(cam)
            count = rendered[0] if isinstance(rendered,(tuple,list)) else rendered
            rgb,size = sim.getVisionSensorImg(cam)
            depth,shape = sim.getVisionSensorDepth(cam,1)
            check(type(count) in (int,float) and count>=0 and tuple(size)==tuple(shape)==s.lens.window.VIEW[:2],
                  'short native WORK transport')
            arrays = camera.packet.sensor_arrays('work',bytes(rgb),bytes(depth),np.random.default_rng(i))
            check(arrays[0].shape==(1088,1152,3) and arrays[1].shape==arrays[2].shape==(1088,1152)
                  and np.array_equal(arrays[1]>0.,arrays[2]),'wrong native WORK layout')
        validate(record,sim.getSimulationTime())
    return handles


class Trial(base.Trial):
    def reacquire(self,key,i):
        at = self.field_state()
        d,w = self.data,self.w
        records = d['resume'].setdefault('lenses',[])
        check(len(records)+1==i and same(d['second_park']['lens']['final'],NORMAL),'wrong restart order')
        record = {}
        records.append(record)
        with window(w.sim,w.cam,record):
            super().reacquire(key,i)
        validate(record,at.stamp)
        check(self.field_state()==at and same(record['during'],d['second_park']['shutter']['during']),
              'changed recovery lens or time')


def worker(out,lua,port,jobs):
    with patch.object(base,'Trial',Trial):
        return base.worker(out,lua,port,jobs)
