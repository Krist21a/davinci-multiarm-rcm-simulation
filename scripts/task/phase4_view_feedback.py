"""Optical camera requests for a closed, stationary second return in the stepped simulator."""
from dataclasses import dataclass
from math import isfinite,tan,radians

import numpy as np

import s2c_markerless_view_v2 as view
from phase4_recovery_hold import require,digest,number,assess

SIZE = (1280,960)
FOCAL = 640./tan(radians(35.))


def vector(value,shape):
    x = np.array(value,float,copy=True)
    require(x.shape==shape and np.isfinite(x).all(),'invalid measurement')
    return x


def camera(q):
    yaw,pitch,depth = vector(q,(3,))
    require(-2.<=yaw<=4.5 and -1.5<=pitch<=4.5 and abs(depth-.08)<1.e-7,'outside camera envelope')
    return np.array([yaw,pitch,depth])


@dataclass(frozen=True)
class Exposure:
    stamp: float
    tick: int
    epoch: int
    sensor: int
    ecm: tuple
    closed: bool
    parked: bool
    closures: int


def validate(at):
    require(type(at) is Exposure and at.closed is True and at.parked is True and at.closures==2
            and number(at.stamp) and at.stamp>=0. and all(type(x) is int and x>=0 for x in
            (at.tick,at.epoch,at.sensor)) and type(at.ecm) is tuple,'invalid camera checkpoint')
    return camera(at.ecm)


def check_pixels(x,shape):
    points = vector(x,shape)
    require(np.all(points>=0.) and np.all(points<np.asarray(SIZE)),'rays outside image')
    return points


def check_view(obs):
    require(obs and tuple(obs['shape'])==SIZE and number(obs['depth']) and obs['depth']>0.,
            'missing wide view')
    center = check_pixels(obs['center'],(2,))
    for name in ('bank_bounds','bounds'):
        lo,hi = check_pixels(obs[name],(2,2))
        require(np.all(lo<=center) and np.all(center<=hi),'invalid optical bounds')
    if obs['tool_uv'] is not None:
        check_pixels(obs['tool_uv'],(4,2))
    for a,b,z in obs['objects']:
        lo,hi = check_pixels([a,b],(2,2))
        require(number(z) and 0.<z<.55*obs['depth'] and np.all(lo<=hi),'invalid foreground')
    return center


class Feedback:
    """At most three one-use requests, followed by a fresh wide confirmation. No cutter interface."""
    def __init__(self,rig,reference,token,at):
        self.rig = {k:vector(rig[k],(3,)) for k in ('axis_home','transverse_x','transverse_y','rcm_world')}
        self.anchor = check_view(reference)
        q = validate(at)
        require(np.allclose(q,(3.,0.,.08),rtol=0.,atol=1.e-7) and digest(token)
                and reference['tool_uv'] is not None and not reference['objects'],'invalid anchor')
        self.offsets = check_pixels(reference['tool_uv'],(4,2))-self.anchor
        self.seen = {token}
        self.last = at
        self.pending = None
        self.initial = None
        self.moves = 0
        self.done = self.stopped = self.recalled = False

    def begin(self,at):
        """The host records a fresh closed checkpoint after any independently applied stimulus."""
        valid,self.stopped = not self.stopped,True
        validate(at)
        moved = at.ecm!=self.last.ecm
        require(valid and len(self.seen)==1 and self.initial is None and at.sensor==self.last.sensor
                and at.tick>=self.last.tick and at.stamp>=self.last.stamp
                and (not moved or at.tick>self.last.tick and at.stamp>self.last.stamp)
                and at.epoch==self.last.epoch+int(moved),'invalid closed handoff')
        self.last = self.initial = at
        self.stopped = False

    def read(self,token,obs,R,t,before,after,ms):
        valid,self.stopped = not self.stopped,True
        q = validate(before)
        require(valid and self.initial is not None and self.pending is None and before==after
                and before.sensor==self.last.sensor and before.tick>self.last.tick
                and before.stamp>self.last.stamp and before.epoch==self.last.epoch
                and before.ecm==self.last.ecm and digest(token) and token not in self.seen,
                'stale or unverified camera observation')
        check_view(obs)
        R,t = vector(R,(3,3)),vector(t,(3,))
        require(np.linalg.det(R)>0. and np.allclose(R.T@R,np.eye(3),atol=1.e-7,rtol=0.),
                'uncalibrated camera')
        current = obs['tool_uv'] is not None
        require(current or not self.recalled and self.offsets is not None,'missing fresh tool')
        distance = view.clearance(obs,self.offsets)
        require(distance is None or isfinite(distance),'invalid clearance')
        step,offsets = view.steer(obs,self.offsets,self.anchor,q,R,t,FOCAL,self.rig)
        result = dict(digest=token,clearance_px=distance,current=current,request=step,clock=assess(True,ms))
        self.last = before
        self.seen.add(token)
        if step is None:
            require(current and (distance is None or distance>=view.CLEARANCE_PX),'no current clearance')
            self.done = True
            return dict(result,transition='VIEW_CONFIRMED')
        delta = vector(step['delta_deg'],(2,))
        require(self.moves<3 and 0.<np.linalg.norm(delta)<=view.MAX_STEP_DEG+1.e-9,'camera budget')
        q[:2] += delta
        target = tuple(map(float,camera(q)))
        self.pending = token,target
        self.offsets = offsets if current else None
        self.recalled |= not current
        self.stopped = False
        return dict(result,transition='MOVE_CAMERA',target=list(target))

    def execute(self,request,at,move):
        valid,self.stopped = not self.stopped,True
        require(valid and self.pending is not None and at==self.last and request['transition']=='MOVE_CAMERA'
                and self.pending==(request['digest'],tuple(request['target'])),'expired camera request')
        (_,target),self.pending = self.pending,None
        end = move(target,at)
        q = validate(end)
        require(end.sensor==at.sensor and end.epoch==at.epoch+1 and end.tick>at.tick and end.stamp>at.stamp
                and np.allclose(q,target,atol=1.e-7,rtol=0.),'unconfirmed camera motion')
        self.last = end
        self.moves += 1
        self.stopped = False
        return end
