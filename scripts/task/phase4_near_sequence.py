"""One closed approach and return. Only optical measurements, calibration and encoders enter."""
import math

import numpy as np

import phase4_closed_stage as stage
from phase4_closed_stage import geo,check,distance,direction_error,timed,shift
import phase4_closed_alignment as alignment

ORDER = stage.ORDER+('near','verify','park')
STEPS = (128,129,144,145,160,161,176)


def maximum(pivot,axis,d):
    """Farthest projection of a rotating segment, in the closed tip frame, in metres."""
    p = geo.array(pivot,(3,))
    a = geo.array(axis,(3,))
    check(abs(np.linalg.norm(a)-1.)<1.e-6,'invalid hinge')
    a = a/np.linalg.norm(a)
    along = a*(a@(-p))
    # The maximum on a straight segment occurs at one of its two ends.
    c = float((-p-along)@d)
    s = float(np.cross(a,-p)@d)
    t = math.atan2(s,c)
    peak = max(c,c*math.cos(.5)+s*math.sin(.5))
    if 0.<t<.5:
        peak = math.hypot(c,s)
    return max(0.,float(p@d),float((p+along)@d)+peak)


def clearance(model,pose,front,v):
    """Minimum free distance to the local plane over both arcs. No aperture command."""
    blades = model.blade_local()
    check(len(blades)==2 and abs(np.linalg.norm(v)-1.)<1.e-6,'missing blade geometry')
    d = geo.orthogonal(pose[:,:3]).T@v
    peak = max(maximum(p,a,d) for p,a in blades)
    return float(1000.*((front-pose[:,3])@v-peak))


def geometry(model,pose,front,u,v):
    result = alignment.axes(pose,front,u,v)
    gap = clearance(model,pose,front,v)
    return dict(result,clearance_mm=gap,ok=result['ok'] and gap>=.40)


def approach(model,limits,q,front,u,v):
    try:
        result = alignment.project('planar',model,limits,q,front,u,v)
    except alignment.frozen.Stop as exc:
        raise ValueError('planar solve refused') from exc
    target = geo.array(result['q'],(6,))
    info = geometry(model,model.pose(target),front,u,v)
    check(result['visible']['ok'] and info['ok'],'proposed near alignment outside bounds')
    return target,info


class Sequence:
    """Pass the first four shots through the locked stage controller, then verify each stop."""
    def __init__(self,model,limits,station):
        self.base = stage.Sequence(model,limits,station)
        self.index = 0
        self.stopped = False
        self.pending = None
        self.near = None
        self.aligned = False

    def observe(self,tag,stamp,q,digest,call):
        if self.stopped or self.pending is not None:
            self.pending = None
            self.stopped = True
            raise ValueError('near sequence stopped')
        self.stopped = True
        check(self.index<len(ORDER) and tag==ORDER[self.index],'unexpected exposure')
        base = self.base
        q = geo.array(q,(6,)).copy()
        candidate = None
        if tag in stage.ORDER:
            result = base.observe(tag,stamp,q,digest,call)
            if tag in ('arrival','confirm'):
                check(call['result'].get('state')=='remote','unexpected staging range')
            if tag=='confirm':
                front,u,v = (np.asarray(result[k]) for k in ('row0','u','v'))
                candidate,info = approach(base.model,base.limits,q,front,u,v)
                result.update(goal_q=candidate.tolist(),proposal=info)
        else:
            check(base.confirmed and self.near is not None and type(stamp) in (float,int)
                  and math.isfinite(stamp) and abs((stamp-self.stamp)/.05-
                      (STEPS[self.index]-STEPS[self.index-1]))<1.e-6,'unverified near dwell')
            timed(call['ms'])
            row = call['result']
            park = tag=='park'
            check(isinstance(digest,str) and len(digest)==64 and all(k in '0123456789abcdef' for k in digest)
                  and digest not in base.seen and row['digest']==digest and row['bound'] is True
                  and call['late'] is False and row.get('observed') is True and row.get('jaw')=='closed'
                  and row.get('state')==('remote' if park else 'near') and row.get('tip_m') is not None
                  and row['samples']>=24 and 10.5<row['length_mm']<12.,'unavailable closed view')
            expected = base.target if park else self.near
            check(np.allclose(q,expected,rtol=0.,atol=1.e-6) and geo.in_limits(q,base.limits,3.),
                  'unexpected joint position')
            u,v = (base.R@geo.array(row[k],(3,)) for k in ('u','v'))
            geo.orthogonal([u,v,np.cross(u,v)])
            wall = geo.array(row['front_m'],(3,))
            check(.10<wall[2]<.16,'invalid front depth')
            front = base.R@wall+base.t
            tip = base.R@geo.array(row['tip_m'],(3,))+base.t
            drift = shift(base.reference,row['borders'])
            p0,s0,u0,v0,_ = base.first
            check(max(distance(front,p0),distance(front-.005*v,s0))<=.40
                  and max(direction_error(u,u0),direction_error(v,v0))<=5.,'moving surface')
            pose = base.model.pose(q)
            point = front-(.005 if park else .001)*v
            a,b = distance(tip,pose[:,3]),distance(tip,point)
            check(max(a,b,distance(pose[:,3],point))<=.40,'tip mismatch')
            result = dict(row0=front.tolist(),entrance=point.tolist(),u=u.tolist(),v=v.tolist(),
                          tip=tip.tolist(),encoder_gap_mm=a,visual_gap_mm=b,drift=drift)
            if park:
                axes = geo.aligned_basis(base.model,pose)
                check(self.aligned and max(direction_error(axes[0],u),direction_error(axes[1],v))<=5.,
                      'unverified staging return')
            else:
                optical = pose.copy()
                optical[:,3] = tip
                for key,view in (('encoder',pose),('optical',optical)):
                    result[key] = geometry(base.model,view,front,u,v)
                    check(result[key]['ok'],key+' alignment refused')
                if tag=='verify':
                    candidate = base.target.copy()
                    result['goal_q'] = candidate.tolist()
            base.seen.add(digest)
        self.pending = (tag,stamp,q,candidate)
        return result

    def consume(self,stamp,q,closed,elapsed_ms):
        pending,self.pending = self.pending,None
        self.stopped = True
        check(pending is not None and closed is True and stamp==pending[1] and np.array_equal(q,pending[2]),
              'expired alignment')
        timed(elapsed_ms)
        tag,_,_,candidate = pending
        if tag in stage.ORDER:
            command = self.base.consume(stamp,q,closed,elapsed_ms)
            if tag=='stage':
                candidate = command
            if tag=='confirm':
                check(self.base.confirmed and candidate is not None,'incomplete staging')
                self.near = candidate.copy()
        if tag=='verify':
            self.aligned = True
        self.index += 1
        self.stamp = stamp
        self.stopped = self.index==len(ORDER)
        return None if candidate is None else candidate.copy()

    @property
    def confirmed(self):
        return self.aligned and self.index==len(ORDER) and self.stopped and self.pending is None
