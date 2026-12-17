"""Bind the packet decoder to the measured full sensor just inside each new view exposure."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import phase4_full_field as base
from phase4_full_field import (previous,camera,fixture,scene,check,script,seal,MODE,native,s,World,
                               conditions,SCENARIOS,HOME,OFFSET,FIELD,REVIEW,full)

NATIVE = (*camera.SIZE,70)


@contextmanager
def format_wide():
    # The registered 512-pixel wide review must retain its own packet dimensions outside this call.
    with patch.dict(camera.packet.VIEWS,wide=NATIVE):
        yield


def check_render(sim,h):
    """One stopped-scene transport check. No image is cached or passed to a reader."""
    with full(sim,h,{}),format_wide():
        result = sim.handleVisionSensor(h)
        count = result[0] if isinstance(result,(tuple,list)) else result
        check(type(count) in (int,float) and count>=0,'missing explicit render')
        rgb,shape = sim.getVisionSensorImg(h)
        depth,shape2 = sim.getVisionSensorDepth(h,1)
        check(tuple(shape)==tuple(shape2)==camera.SIZE,'short full-field image')
        check(camera.packet.FAR==.3 and camera.packet.SIGMA==.0005,'changed depth model')
        check(camera.packet.VIEWS['wide']==NATIVE,'wrong decoder field')
        packet = camera.packet.sensor_arrays('wide',bytes(rgb),bytes(depth),np.random.default_rng(0))
        # The stopped camera can be looking at background. Cover every pixel even when no tool is present.
        check(packet[0].shape==(960,1280,3) and packet[1].shape==packet[2].shape==(960,1280)
              and np.array_equal(packet[1]>0.,packet[2]),'different sensor layout')


def install(sim,cam,script_handle):
    handles = base.install(sim,cam,script_handle)
    with patch.dict(camera.packet.VIEWS,wide=s.resident.VIEWS['wide']):
        prior = tuple(camera.packet.VIEWS['wide'])
        check(prior[:2]==REVIEW[:2],'wrong initial review decoder')
        check_render(sim,handles['wide'])
        check(tuple(camera.packet.VIEWS['wide'])==prior,'failed to restore review format')
    return handles


class Trial(base.Trial):
    def observe_wide(self,eye,key):
        before = tuple(camera.packet.VIEWS['wide'])
        check(before[:2]==REVIEW[:2],'unexpected live review format')
        with format_wide():
            super().observe_wide(eye,key)
        check(tuple(camera.packet.VIEWS['wide'])==before,'unrestored packet decoder')


def worker(out,lua,port,jobs):
    with patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World):
        return native.worker(out,lua,port,jobs)
