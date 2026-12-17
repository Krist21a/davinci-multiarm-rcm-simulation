"""Full-field WORK observations at the guarded second return. No motion or fixture access."""
from dataclasses import asdict
from math import radians
from time import perf_counter_ns

import numpy as np

import phase4_camera_packet as packet
import phase4_view_feedback as feedback
from phase4_view_feedback import require,validate,SIZE
from phase4_stationary_clock import assess
import phase4_narrow_observer as optics


def check_proof(proof,instant,surface):
    validate(instant)
    require(type(surface) is int and surface>=0 and surface!=instant.sensor
            and proof['target']==surface and proof['sensor']==instant.sensor
            and proof['parent']==instant.sensor and proof['stamp']==instant.stamp
            and proof['explicit']==1 and proof['layer']==0
            and tuple(proof['size'])==SIZE and abs(proof['angle']-radians(70))<1.e-6
            and abs(proof['near']-.002)<1.e-7 and abs(proof['far']-.30)<1.e-7,
            'wrong wide sensor, lens or time')
    head = feedback.vector(proof['head'],(12,)).reshape(3,4)
    target = feedback.vector(proof['matrix'],(12,)).reshape(3,4)
    R = head[:,:3]
    require(np.allclose(head,target,atol=1.e-12,rtol=0.) and np.linalg.det(R)>0.
            and np.allclose(R.T@R,np.eye(3),rtol=0.,atol=1.e-7),'uncalibrated wide view')
    return R,head[:,3]


def witness(sim,instant,h):
    cam = instant.sensor
    info = dict(target=h,sensor=cam,parent=sim.getObjectParent(h),stamp=sim.getSimulationTime(),
                explicit=sim.getExplicitHandling(h),layer=sim.getObjectInt32Param(h,sim.objintparam_visibility_layer),
                size=list(sim.getVisionSensorRes(h)),angle=sim.getObjectFloatParam(h,sim.visionfloatparam_perspective_angle),
                near=sim.getObjectFloatParam(h,sim.visionfloatparam_near_clipping),
                far=sim.getObjectFloatParam(h,sim.visionfloatparam_far_clipping),
                head=list(sim.getObjectMatrix(cam,-1)),matrix=list(sim.getObjectMatrix(h,-1)))
    check_proof(info,instant,h)
    return info


class Wide:
    """One reference and up to four new exposures. A rejected shutter cannot be used again."""
    def __init__(self,sim,surface,snapshot,seed):
        self.sim,self.surface,self.snapshot = sim,surface,snapshot
        require(type(seed) is int and seed>=0,'missing camera seed')
        self.seed = seed
        self.previous = None
        self.failed = False
        self.seen = set()

    def expose(self,at):
        valid,self.failed = not self.failed,True
        serial = len(self.seen)
        validate(at)
        prior = self.previous
        require(valid and serial<=4 and at==self.snapshot() and
                (prior is None and at.tick==353 and at.epoch==0 and
                 np.allclose(at.ecm,(3.,0.,.08),atol=1.e-7,rtol=0.) or
                 prior is not None and at.sensor==prior.sensor and at.tick>prior.tick and at.stamp>prior.stamp
                 and abs(at.stamp-prior.stamp-.05*(at.tick-prior.tick))<1.e-7
                 and at.epoch==prior.epoch+int(at.ecm!=prior.ecm)),
                'repeated or stale work shutter')
        sim,h = self.sim,self.surface
        before = witness(sim,at,h)
        start = perf_counter_ns()
        rendered = sim.handleVisionSensor(h)
        count = rendered[0] if isinstance(rendered,(tuple,list)) else rendered
        require(type(count) in (int,float) and count>=0,'failed wide render')
        rgb,shape = sim.getVisionSensorImg(h)
        depth,shape2 = sim.getVisionSensorDepth(h,1)
        require(tuple(shape)==tuple(shape2)==SIZE and tuple(packet.VIEWS.get('wide',()))==(*SIZE,70)
                and packet.SIGMA==.0005 and packet.FAR==.30,'wrong full field or noise model')
        # Separate from all parked review and near camera draws. Preserve native top-down RGB.
        entropy = [self.seed,353,serial]
        rng = np.random.default_rng(np.random.SeedSequence(entropy,spawn_key=(70,)))
        frames = packet.packet('wide',packet.sensor_arrays('wide',bytes(rgb),bytes(depth),rng))
        for array in frames:
            array.flags.writeable = False
        digest = optics.fingerprint(frames)
        clock = assess(True,(perf_counter_ns()-start)*1.e-6)
        after = witness(sim,at,h)
        require(after==before and at==self.snapshot() and digest not in self.seen,
                'stale image or changed camera')
        self.seen.add(digest)
        self.previous,self.failed = at,False
        return frames,dict(serial=serial,instant=asdict(at),before=before,after=after,
                           entropy=entropy,digest=digest,clock=clock)
