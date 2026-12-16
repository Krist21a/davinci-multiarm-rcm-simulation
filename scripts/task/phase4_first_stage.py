"""Closed staging only. Nothing in this module sends a stroke or changes a jaw."""
import math

import numpy as np

import phase4_bisector as previous
from phase4_bisector import geo,check,geometry,alignment,orientation,stage
from phase4_near_sequence import timed,shift,distance,direction_error
from phase4_visual_projection import segment,kinematics

ORDER = previous.ORDER[:-1]+('adjusted','settled','park')
STEPS = previous.STEPS[:-1]+(176,177,192)
CLOSE = ORDER[4:8]
ADJUSTED = CLOSE[2:]
MOVES = ('stage','confirm','verify','settled')
DWELLS = ('stage','confirm','verify','settled')


def landmark(row,R,t,model,front,u,v):
    """Convert only the measured point. Never infer a station from command history."""
    obs = row.get('detail')
    check(obs and obs['jaw']=='closed' and obs['uncut_hypothesis'] is True
          and obs['mode']=='measured','no current landmark')
    mark,chart = obs['landmark'],obs['chart']
    check(type(mark['prefix']) is int and mark['prefix']==0 and mark['cross_checked'] is False
          and 0.<=chart['depth_check_mm']<=.25 and .15<chart['half_mm']<.45
          and chart['samples']>=500,'invalid entrance hypothesis')
    measured = geo.orthogonal(chart['axes'])@R.T
    tip = geo.array(obs['tip_m'],(3,))
    aim = geo.array(mark['point_m'],(3,))
    far = R@geo.array(chart['far_m'],(3,))+t
    check(np.allclose(measured[:2],[u,v],rtol=0.,atol=1.e-9)
          and np.array_equal(tip,row['tip_m']) and np.array_equal(obs['front_m'],row['front_m'])
          and np.linalg.norm(tip+geo.array(mark['displacement_m'],(3,))-aim)<1.e-9,
          'inconsistent station observations')
    pitch = float((far-front)@v)/13.
    x,z = orientation(model,u,v)
    line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
    check(.0007<pitch<.0011 and line@v>.009 and (R@(aim-tip))@v>0.,'implausible projected target')
    delta = .5*(2.5*pitch-.0001)*float(line@u)/float(line@v)
    return R@aim+t+delta*u,x,z


def project(model,limits,q,goal,x,z,front,u,v,held):
    current = model.pose(q)
    if held:
        start_q = q
        start = current[:,3]
        delta = goal-start
        length = np.linalg.norm(delta)
        check(delta@v>.0002 and length>.0002,'backwards reach')
        loss = max(0.,float(length)-(.003-2.*geo.POSITION_M))
        check(loss<=.00015,'terminal shortening exceeded')
        end = goal-loss*delta/length
        loss *= 1000.
    else:
        start,end,loss = segment(front,v,goal,.003)
        start_q = kinematics.solve(model,limits,q,start,x,z)
    pose = model.pose(start_q)
    motion = distance(current[:,3],pose[:,3])
    check(motion<=.40 and geometry(model,pose,front,u,v)['ok']
          and alignment(model,pose,front,u,v)['admissible'],'infeasible closed start')
    end_q = kinematics.solve(model,limits,start_q,end,x,z)
    terminal = model.pose(end_q)
    length = distance(terminal[:,3],pose[:,3])
    check(.20<=length<=3. and (terminal[:,3]-pose[:,3])@v>0.
          and (terminal[:,3]-goal)@v<geo.POSITION_M and alignment(model,terminal,front,u,v)['admissible'],
          'infeasible projected stroke')
    return dict(start_q=start_q.tolist(),hypothetical_q=end_q.tolist(),target_m=goal.tolist(),
                closed_mm=motion,travel_mm=length,loss_mm=loss)


class Sequence:
    def __init__(self,model,limits,station):
        self.prefix = previous.Sequence(model,limits,station)
        self.base = self.prefix.base
        self.index = 0
        self.stamp = -1.
        self.stopped = self.aligned = self.complete = False
        self.pending = self.adjustment = self.target = None

    def observe(self,tag,stamp,q,digest,call):
        try:
            check(not self.stopped and self.pending is None and self.index<len(ORDER)
                  and tag==ORDER[self.index],'unexpected first-stage frame')
            self.stopped = True
            q = geo.array(q,(6,)).copy()
            if tag in stage.ORDER:
                record = self.prefix.observe(tag,stamp,q,digest,call)
                command = None
            else:
                record,command = self.local(tag,stamp,q,digest,call)
                if command is not None:
                    record['goal_q'] = command.tolist()
            self.pending = (tag,stamp,q,command)
            return record
        except Exception:
            self.stopped = True
            self.pending = None
            raise

    def local(self,tag,stamp,q,digest,call):
        base = self.base
        check(base.confirmed and self.prefix.near is not None and type(stamp) in (float,int)
              and math.isfinite(stamp) and abs((stamp-self.stamp)/.05-
                  (STEPS[self.index]-STEPS[self.index-1]))<1.e-6,'stale near frame')
        timed(call['ms'])
        row = call['result']
        park = tag=='park'
        check(isinstance(digest,str) and len(digest)==64 and all(c in '0123456789abcdef' for c in digest)
              and digest not in base.seen and row['digest']==digest and row['bound'] is True
              and call['late'] is False and row.get('observed') is True and row.get('jaw')=='closed'
              and row.get('state')==('remote' if park else 'near') and row.get('tip_m') is not None
              and row['samples']>=24 and 10.5<row['length_mm']<12.,'unavailable closed view')
        held = tag in ADJUSTED
        expected = base.target if park else self.adjustment if held else self.prefix.near
        check(expected is not None and np.allclose(q,expected,rtol=0.,atol=1.e-6)
              and geo.in_limits(q,base.limits,3.),'unexpected arm position')
        R,t = base.R,base.t
        u,v = (R@geo.array(row[k],(3,)) for k in ('u','v'))
        geo.orthogonal([u,v,np.cross(u,v)])
        chord = geo.array(row['chord'],(2,3))
        geo.orthogonal([*chord,np.cross(*chord)])
        diff = [direction_error(R@a,b) for a,b in zip(chord,(u,v),strict=True)]
        check(max(diff)<=2. and 0.<=row['depth_check_mm']<=.25 and .15<row['half_mm']<.45,
              'edge disagreement')
        wall = geo.array(row['front_m'],(3,))
        check(.10<wall[2]<.16,'invalid front depth')
        front = R@wall+t
        tip = R@geo.array(row['tip_m'],(3,))+t
        drift = shift(base.reference,row['borders'])
        p0,s0,u0,v0,_ = base.first
        check(max(distance(front,p0),distance(front-.005*v,s0))<=.40
              and max(direction_error(u,u0),direction_error(v,v0))<=5.,'moving surface')
        model = base.model
        pose = model.pose(q)
        point = front-(.005 if park else .001)*v
        a,b = distance(tip,pose[:,3]),distance(tip,point)
        check(max(a,b,distance(pose[:,3],point))<=.40,'tip mismatch')
        result = dict(row0=front.tolist(),entrance=point.tolist(),u=u.tolist(),v=v.tolist(),
                      tip=tip.tolist(),encoder_gap_mm=a,visual_gap_mm=b,drift=drift,disagreement_deg=diff)
        if park:
            axes = geo.aligned_basis(model,pose)
            check(self.aligned and max(direction_error(axes[0],u),direction_error(axes[1],v))<=5.,
                  'unverified return')
            candidate = None
        else:
            image = pose.copy()
            image[:,3] = tip
            for key,angle,part in (('encoder','fk_angles',pose),('optical','image_angles',image)):
                result[key] = geometry(model,part,front,u,v)
                result[angle] = alignment(model,part,front,u,v)
                check(result[key]['ok'] and result[angle]['admissible'],key+' alignment refused')
            goal,x,z = landmark(row,R,t,model,front,u,v)
            if tag=='near':
                self.target = goal.copy()
            change = distance(goal,self.target)
            check(change<=.05,'observed target moved')
            result['change_mm'] = change
            proposal = project(model,base.limits,q,goal,x,z,front,u,v,held)
            result['projection'] = proposal
            candidate = None
            if tag=='verify':
                candidate = geo.array(proposal['start_q'],(6,)).copy()
            if tag=='settled':
                candidate = base.target.copy()
        base.seen.add(digest)
        return result,candidate

    def consume(self,stamp,q,closed,elapsed_ms):
        pending,self.pending = self.pending,None
        self.stopped = True
        check(pending is not None and closed is True and stamp==pending[1] and np.array_equal(q,pending[2]),
              'expired observation')
        timed(elapsed_ms)
        tag,_,_,command = pending
        if tag in stage.ORDER:
            command = self.prefix.consume(stamp,q,closed,elapsed_ms)
        if tag=='verify':
            self.adjustment = command.copy()
        if tag=='settled':
            self.aligned = True
        check((command is not None)==(tag in MOVES),'unexpected closed-stage motion')
        self.index += 1
        self.stamp = stamp
        self.stopped = self.complete = self.index==len(ORDER)
        return None if command is None else command.copy()

    @property
    def confirmed(self):
        return self.complete and self.aligned and self.stopped and self.pending is None
