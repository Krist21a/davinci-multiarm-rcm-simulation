"""Guarded redistribution inside an already authorized bilateral waypoint in simulation."""
from dataclasses import replace

import numpy as np

import phase4_smooth_support as smooth
from phase4_smooth_support import drive,check,INCREMENT


def allocate(step):
    """One row per two-tick transaction, left then right. Preserve the original summed travel."""
    deltas = smooth.increments(step)
    equal = tuple((v,v) for v in deltas)
    if step<=0. or len(deltas)!=3:
        return equal
    delta = deltas[0]
    high = min(1.5*delta,INCREMENT)
    if high-delta<=1.e-15:
        return equal
    low = 2.*delta-high
    schedule = ((low,high),(delta,delta),(high,low))
    check(all(0.<v<=INCREMENT for pair in schedule for v in pair)
          and all(abs(sum(col)-step)<1.e-15 for col in zip(*schedule,strict=True))
          and all(abs(sum(pair)-2.*delta)<1.e-15 for pair in schedule),'unbalanced support allocation')
    return schedule


def positions(initial,u,travel):
    check(len(travel)==2,'incomplete target')
    return np.stack([drive.targets(initial,u,v)[i] for i,v in enumerate(travel)])


def readback(initial,u,travel,actual):
    goal = positions(initial,u,travel)
    pose = np.asarray(actual,float)
    check(pose.shape==(2,3,4) and np.isfinite(pose).all(),'invalid grasper pose')
    residual = np.linalg.norm(pose[:,:,3]-goal,axis=1)
    check((residual<=1.e-5).all() and (np.sum(pose[:,:,1:3]*initial[:,:,1:3],axis=1)>.9999).all(),
          'independent support pose readback failed')
    return dict(distance_mm=(1000.*residual).tolist(),
                displacement_mm=(1000.*((pose[:,:,3]-initial[:,:,3])@u)*[-1.,1.]).tolist())


def transaction(motor,travel,pair,instant):
    """Solve both poses first, send atomically with respect to physics, read both before and after."""
    valid,motor.failed = not motor.failed,True
    check(valid and motor.snapshot()==instant and instant.closed is instant.parked is True
          and instant.closures==2 and instant.sensor==motor.start.sensor
          and len(pair)==2 and all(0.<v<=INCREMENT for v in pair),'expired or unbounded support pair')
    w,initial,u = motor.w,motor.initial,motor.u
    before = drive.frames(w)
    readback(initial,u,travel,before)
    target = tuple(x+y for x,y in zip(travel,pair,strict=True))
    goal = positions(initial,u,target)
    solutions = []
    for i,arm in enumerate(drive.ARMS):
        q = drive.joint_solution(w,arm,goal[i],initial[i,:,2],initial[i,:,1])
        check(q.shape==(6,) and np.isfinite(q).all(),'unreachable independent pose')
        solutions.append(q.tolist())
    check(motor.snapshot()==instant and np.array_equal(drive.frames(w),before),'changed during solve')
    rows = []
    for i,arm in enumerate(drive.ARMS):
        row = dict(kind=arm,step_m=pair[i],closures=2,closed=True,accepted=False,readback=False,
                   start=instant.tick,q=solutions[i])
        rows.append(row)
        motor.events.append(row)
        check(motor.send(arm,solutions[i],instant) is True and motor.snapshot()==instant,'support command refused')
        row['accepted'] = True
    readback(initial,u,target,drive.frames(w))
    w.steps(2)
    end = motor.snapshot()
    check(type(end) is drive.Instant and end.closed is end.parked is True and end.closures==2
          and end.sensor==instant.sensor and end.epoch==instant.epoch+1 and end.tick==instant.tick+2
          and abs(end.stamp-instant.stamp-.1)<1.e-7,'unconfirmed independent actuator step')
    proof = readback(initial,u,target,drive.frames(w))
    for i,row in enumerate(rows):
        row.update(end=end.tick,readback=True,net_mm=proof['displacement_mm'][i],
                   residual_mm=proof['distance_mm'][i])
    motor.failed = False
    return target


class Ramp(smooth.Ramp):
    def _pair(self,step,instant):
        schedule = allocate(step)
        if all(a==b for a,b in schedule):
            return super()._pair(step,instant)
        valid,self.failed = not self.failed,True
        motor = self.motor
        check(valid and self.snapshot()==instant and self.trial.commands*2==len(self.events)
              and abs(motor.total-self.total)<1.e-12 and self.injected and not motor.failed
              and step>0. and self.recovered+step<=.0015+1.e-15,'invalid independent request')
        start = len(motor.events)
        rows = [dict(kind=arm,step_m=step,closures=2,closed=True,accepted=False,readback=False,
                     start=instant.tick,first=start) for arm in drive.ARMS]
        self.events.extend(rows)
        target = self.total+step
        travel = (motor.total,)*2
        for pair in schedule:
            physical = self.trial.physical()
            check(replace(physical,epoch=instant.epoch)==self.snapshot(),'stale actuator instant')
            travel = transaction(motor,travel,pair,physical)
        end = self.trial.physical()
        proof = drive.readback(self.initial,self.u,target,drive.frames(self.w))
        check(not motor.failed and all(abs(q-target)<1.e-12 for q in travel)
              and end.tick==instant.tick+2*len(schedule) and len(motor.events)==start+6,
              'unverified independent waypoint')
        for j,row in enumerate(rows):
            row.update(end=end.tick,last=len(motor.events),accepted=True,readback=True,
                       net_mm=proof['displacement_mm'][j],residual_mm=proof['distance_mm'][j])
        motor.total = self.total = target
        self.trial.commands += 1
        self.failed = False
        return self.snapshot()
