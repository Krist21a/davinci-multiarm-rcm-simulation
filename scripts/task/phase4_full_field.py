"""Use full native optics on the same physical surface only after a closed five-row review."""
from contextlib import contextmanager
from math import radians
from unittest.mock import patch

import phase4_view_session as previous
from phase4_view_session import (camera,fixture,scene,check,script,seal,MODE,native,s,World,
                                 conditions,SCENARIOS,HOME,OFFSET)

REVIEW = (512,512,0.546171362950893)
FIELD = (*camera.SIZE,radians(70.))
INSTALL = s.resident.install


def lens(sim,h):
    return (*sim.getVisionSensorRes(h),sim.getObjectFloatParam(h,sim.visionfloatparam_perspective_angle))


def matches(actual,desired):
    return len(actual)==3 and tuple(actual[:2])==desired[:2] and abs(actual[2]-desired[2])<1.e-6


@contextmanager
def full(sim,h,record):
    start = sim.getSimulationTime()
    original = lens(sim,h)
    check(not record and matches(original,REVIEW),'unexpected parked review surface')
    record.update(start=start,original=list(original),restored=False)
    def set_lens(params):
        sim.setIntArray2Property(h,'resolution',list(params[:2]))
        sim.setObjectFloatParam(h,sim.visionfloatparam_perspective_angle,params[2])
    try:
        set_lens(FIELD)
        record['wide'] = list(lens(sim,h))
        check(matches(record['wide'],FIELD) and sim.getSimulationTime()==start,'missing full field')
        yield
    finally:
        set_lens(original)
        record['final'] = list(lens(sim,h))
        check(matches(record['final'],original) and sim.getSimulationTime()==start,'review lens restore failed')
        record['restored'] = True


def install(sim,cam,script_handle):
    handles = INSTALL(sim,cam,script_handle)
    h = handles['wide']
    with full(sim,h,{}):
        check(sim.getObjectParent(h)==cam and sim.getExplicitHandling(h)==1 and
              sim.getObjectInt32Param(h,sim.objintparam_visibility_layer)==0 and
              sim.getSimulationState()==sim.simulation_stopped,'unregistered full-field surface')
    return handles


class Trial(previous.Trial):
    def observe_wide(self,eye,key):
        # The registered paired detector completes first and is no longer active during this shutter.
        at = self.field_state()
        w,d = self.w,self.data
        review = d['third']['frames']['wide']['shutter']['during']
        check(matches((review['width'],review['height'],review['angle']),REVIEW)
              and eye.surface==d['third']['render_targets']['wide']==w.receiver.targets['wide']
              and w.receiver.count==6 and w.receiver.sequence==20,'unbound optical switch')
        record = {}
        d['field'].setdefault('lens',[]).append(record)
        with full(w.sim,eye.surface,record):
            super().observe_wide(eye,key)
        check(at==self.field_state(),'motion during full-field switch')


def worker(out,lua,port,jobs):
    with patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World):
        return native.worker(out,lua,port,jobs)
