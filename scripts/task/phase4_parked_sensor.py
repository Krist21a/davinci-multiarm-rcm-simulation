"""Diagnostic native WORK exposures on the idle child sensor, never on the main camera."""
import math
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from phase4_full_field import REVIEW,lens,matches
from phase4_view_shutter import packet,optics,assess,require
import phase4_work_window as crop

NATIVE = (1920,1440,36.)
WINDOW = crop.VIEW


def witness(sim,h,head):
    require(h!=head and sim.getObjectParent(h)==head and sim.getExplicitHandling(h)==1
            and sim.getObjectInt32Param(h,sim.objintparam_visibility_layer)==0
            and sim.getBoolProperty(h,'omitPacket1') and
            np.allclose(sim.getObjectMatrix(h,-1),sim.getObjectMatrix(head,-1),rtol=0.,atol=1.e-12),
            'unbound render surface')
    return dict(head=head,target=h,pose=list(sim.getObjectMatrix(head,-1)),
                stamp=sim.getSimulationTime(),lens=list(lens(sim,h)),
                near=sim.getObjectFloatParam(h,sim.visionfloatparam_near_clipping),
                far=sim.getObjectFloatParam(h,sim.visionfloatparam_far_clipping))


def render(sim,h,head,view,entropy,*,stopped=False):
    """Capture one noisy triplet and restore REVIEW on every path, including render failure."""
    require(type(view) is tuple and view in (NATIVE,WINDOW)
            and type(entropy) is list and len(entropy)==3 and
            all(type(x) is int and x>=0 for x in entropy) and packet.SIGMA==.0005 and packet.FAR==.30,
            'invalid diagnostic')
    initial = witness(sim,h,head)
    require(matches(initial['lens'],REVIEW) and
            stopped==(sim.getSimulationState()==sim.simulation_stopped),'wrong starting state')
    if not stopped:
        require(abs(initial['near']-.002)<1.e-7 and abs(initial['far']-.30)<1.e-7,
                'wrong live clipping')
    original = initial['lens']
    key = sim.visionfloatparam_perspective_angle
    def apply(wanted):
        sim.setIntArray2Property(h,'resolution',list(wanted[:2]))
        sim.setObjectFloatParam(h,key,wanted[2])
    start = perf_counter_ns()
    try:
        expected = (*view[:2],math.radians(view[2]))
        apply(expected)
        during = witness(sim,h,head)
        require(matches(during['lens'],expected) and dict(during,lens=original)==initial,'wrong lens')
        result = sim.handleVisionSensor(h)
        code = result[0] if isinstance(result,(tuple,list)) else result
        require(type(code) in (int,float) and code>=0,'render failed')
        rgb,size = sim.getVisionSensorImg(h)
        z,size2 = sim.getVisionSensorDepth(h,1)
        require(tuple(size)==tuple(size2)==view[:2] and witness(sim,h,head)==during,
                'short or drifting exposure')
        stream = 1936 if view==NATIVE else 1122
        rng = np.random.default_rng(np.random.SeedSequence(entropy,spawn_key=(stream,)))
        with patch.dict(packet.VIEWS,work=view):
            raw = packet.sensor_arrays('work',bytes(rgb),bytes(z),rng)
            # An empty stopped scene may see only background. Never send it to a reader.
            frames = None if stopped else packet.packet('work',raw)
        count = int(raw[2].sum())
        require(raw[0].shape==(*view[1::-1],3) and raw[1].shape==raw[2].shape==view[1::-1]
                and np.array_equal(raw[1]>0.,raw[2]),'invalid sensor output')
    finally:
        apply(original)
        final = witness(sim,h,head)
        require(final==initial and (sim.getSimulationState()==sim.simulation_stopped)==stopped,
                'failed to restore sensor')
    if frames is not None:
        for a in frames:
            a.flags.writeable = False
    proof = dict(initial=initial,during=during,final=final,entropy=entropy,stream=stream,
                 valid=count,stopped=stopped,clock=assess(True,(perf_counter_ns()-start)*1.e-6),
                 digest=None if frames is None else optics.fingerprint(frames))
    return frames,proof
