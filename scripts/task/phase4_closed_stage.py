"""One closed move to a visual setback in a simulation. No simulator, support labels or cut API."""
from copy import deepcopy
import math
import numpy as np

import phase4_optical_reach as geo

ORDER = ('reference','stage','arrival','confirm')
check = geo.check


def timed(ms):
    check(type(ms) in (float,int) and math.isfinite(ms) and 0.<=ms<=200.,'late or missing observation')


def shift(reference,observed):
    """Use exposed skin spans solely as a veto. They do not measure grip depth or hidden width."""
    a,b = [1000.*geo.array(x,(2,6,3)) for x in (reference,observed)]
    left,right = [np.linalg.norm(x[0]-x[1],axis=1) for x in (a,b)]
    check(np.min([left,right])>=8. and np.max([left,right])<=18.,'implausible exposed skin')
    change = left-right
    median = float(np.median(change))
    mad = float(np.median(abs(change-median)))
    worst = float(np.max(np.linalg.norm(a-b,axis=2)))
    check(abs(median)<=.12 and mad<=.15 and worst<=.40,'visible support drift')
    return dict(median_mm=median,mad_mm=mad,worst_mm=worst)


def distance(a,b):
    return float(1000.*np.linalg.norm(a-b))


def direction_error(a,b):
    return float(np.rad2deg(np.arccos(np.clip(a@b,-1.,1.))))


def stage_pose(model,limits,q,point,u,v):
    """Respect the calibrated lateral hinge offset when aligning the pivot-to-tip segment."""
    pivot = model.blade_local()[0][0]
    angle = np.arctan2(pivot[0],-pivot[2])
    c,s = np.cos(angle),np.sin(angle)
    z,x = c*v-s*u,-c*u-s*v
    solved = geo.tool_pose.solve(model.pose,q,limits,point,z,x,yaw_col=0,
                                 tol_p=geo.POSITION_M,tol_axis=geo.ANGLE_RAD)
    target = geo.array(solved['q'],(6,))
    pose = model.pose(target)
    check(solved['converged'] and geo.in_limits(target,limits,3.)
          and not np.allclose(target,q,atol=1.e-6,rtol=0.)
          and distance(pose[:,3],point)<.001 and solved['pos_err_m']<geo.POSITION_M
          and max(solved['axis_err_rad'],solved['yaw_axis_err_rad'])<geo.ANGLE_RAD
          and max(np.linalg.norm(pose[:,2]-z),np.linalg.norm(pose[:,0]-x))<geo.ANGLE_RAD,
          'bounded staging IK failed')
    return target


class Sequence:
    """No retries. A fresh encoder readback and final elapsed time consume each pending result once."""
    def __init__(self,model,limits,extrinsics):
        self.model,self.limits = model,limits
        self.R = geo.orthogonal(extrinsics['cam_R']).copy()
        self.t = geo.array(extrinsics['cam_t'],(3,)).copy()
        self.index = 0
        self.stamp = -1.
        self.seen = set()
        self.stopped = False
        self.pending = None
        self.target = None

    def observe(self,tag,stamp,q,digest,call):
        if self.stopped or self.pending is not None:
            self.pending = None
            self.stopped = True
            raise ValueError('closed stage sequence')
        self.stopped = True
        check(self.index<len(ORDER) and tag==ORDER[self.index] and type(stamp) in (float,int)
              and math.isfinite(stamp) and stamp>=0. and stamp>self.stamp,'stale stage')
        if self.index:
            steps = (stamp-self.stamp)/.05
            check(abs(steps-(15 if tag=='arrival' else 1))<1.e-6,'unverified dwell')
        q = geo.array(q,(6,)).copy()
        timed(call['ms'])
        row = call['result']
        check(isinstance(digest,str) and len(digest)==64 and all(k in '0123456789abcdef' for k in digest)
              and digest not in self.seen and row['digest']==digest and row['bound'] is True
              and call['late'] is False and row.get('observed') is True,'unavailable entry surface')
        check(row['samples']>=24 and 10.5<row['length_mm']<12. and row.get('jaw')!='open',
              'unsupported exposure')
        u,v = [self.R@geo.array(row[k],(3,)) for k in ('u','v')]
        geo.orthogonal([u,v,np.cross(u,v)])
        front = geo.array(row['front_m'],(3,))
        check(.10<front[2]<.16,'entry outside calibrated depth')
        point = self.R@front+self.t
        setback = point-.005*v
        if self.index==0:
            self.reference = deepcopy(row['borders'])
            self.first = (point,setback,u,v,q)
        p0,s0,u0,v0,q0 = self.first
        drift = shift(self.reference,row['borders'])
        check(max(distance(point,p0),distance(setback,s0))<=.40
              and max(direction_error(u,u0),direction_error(v,v0))<=5.,'moving surface')
        result = dict(row0=point.tolist(),entrance=setback.tolist(),u=u.tolist(),v=v.tolist(),drift=drift)
        candidate = None
        if tag in ORDER[:2]:
            check(np.array_equal(q,q0),'unexpected ready motion')
            if tag=='stage':
                candidate = stage_pose(self.model,self.limits,q,setback,u,v)
                result['goal_q'] = candidate.tolist()
        else:
            check(self.target is not None and np.allclose(q,self.target,rtol=0.,atol=1.e-6)
                  and row.get('jaw')=='closed' and row.get('tip_m') is not None,'no closed tip at goal')
            tip = self.R@geo.array(row['tip_m'],(3,))+self.t
            pose = self.model.pose(q)
            axes = geo.aligned_basis(self.model,pose)
            a,b = distance(tip,pose[:,3]),distance(tip,setback)
            check(max(a,b,distance(pose[:,3],setback))<=.40
                  and max(direction_error(axes[0],u),direction_error(axes[1],v))<=5.,
                  'optical arrival mismatch')
            result.update(tip=tip.tolist(),encoder_gap_mm=a,visual_gap_mm=b)
        self.pending = (stamp,q,candidate)
        self.seen.add(digest)
        return result

    def consume(self,stamp,q,closed,elapsed_ms):
        pending,self.pending = self.pending,None
        self.stopped = True
        check(pending is not None and closed is True and stamp==pending[0] and np.array_equal(q,pending[1]),
              'expired staging decision')
        timed(elapsed_ms)
        self.index += 1
        self.stamp = stamp
        self.stopped = self.index==len(ORDER)
        if pending[2] is not None:
            self.target = pending[2].copy()
            return self.target.copy()
        return None

    @property
    def confirmed(self):
        return self.index==len(ORDER) and self.stopped and self.pending is None
