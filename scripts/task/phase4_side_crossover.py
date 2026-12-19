"""Crossover fixture with matched clocks, swapped sides and two incomplete returns."""
from unittest.mock import patch

import numpy as np

import phase4_shaft_crossover as reader
import phase4_side_return as prior
from phase4_side_return import (KEYS,ARMS,STEP,drive,s,native,World,script,seal,MODE,fixture,
                                check,camera,HOME,install,feedback,goals)

TICKS = (353,354,366,374,382)
# Chosen side, cumulative outward substeps at each subsequent observation.
ORDERS = ((1,2,6),(0,4,6),(1,0,3),(0,3,3))


def trajectory(order):
    check(tuple(order) in ORDERS,'unregistered challenge')
    index,mid,end = order
    counts = list(range(1,7))
    for initial,final in ((0,mid),(mid,end)):
        counts.extend(6-min(initial+i,final) for i in range(1,5))
    for n in counts:
        travel = [0.,0.]
        travel[index] = n*STEP
        yield index,travel


def optical(frames,u):
    with patch.object(prior,'reader',reader):
        return prior.optical(frames,u)


class Trial(prior.Trial):
    def passive(self,i,a):
        with patch.object(prior,'reader',reader):
            super().passive(i,a)

    def change(self,initial,u,old,travel,index):
        w,d = self.w,self.data
        a = self.snapshot()
        j = len(d['recovery']['events'])
        plan = list(trajectory(d['recovery']['order']))
        check(a.epoch==j and a.tick==354+2*j and w.next_arm==0 and w.receiver.sequence==20
              and 0<=j<len(plan) and (index,travel)==plan[j]
              and old==(plan[j-1][1] if j else [0.,0.])
              and old[1-index]==travel[1-index] and abs(old[index]-travel[index])<=abs(STEP)+1.e-15,
              'unbound unilateral stimulus')
        before = drive.frames(w)
        feedback(initial,u,old,before)
        positions = goals(initial,u,travel)
        arms = s.arms(w)
        q = [arms[arm]['q'] for arm in ARMS]
        if travel!=old:
            q[index] = drive.joint_solution(w,ARMS[index],positions[index],initial[index,:,2],
                                            initial[index,:,1]).tolist()
        check(np.shape(q)==(2,6) and np.isfinite(q).all() and self.snapshot()==a
              and s.arms(w)==arms and np.array_equal(drive.frames(w),before),'changed during solve')
        record = dict(start=a.tick,index=index,target_m=travel,q=q,accepted=[],readback=False)
        d['recovery']['events'].append(record)
        for i,arm in enumerate(ARMS):
            check(w.support(arm,q[i],a) is True and self.snapshot()==a,'native fixture rejected')
            record['accepted'].append(arm)
        feedback(initial,u,travel,drive.frames(w))
        w.steps(2)
        b = self.snapshot()
        check(b.epoch==a.epoch+1 and b.tick==a.tick+2 and b.sensor==a.sensor and w.next_arm==0
              and abs(b.stamp-a.stamp-.1)<1.e-7,'incomplete actuator step')
        proof = feedback(initial,u,travel,drive.frames(w))
        record.update(readback=True,end=b.tick,proof=proof)

    def challenge(self):
        w,d = self.w,self.data
        point = fixture.checkpoint(d)
        check(self.ensure(2,0,0,0)==d['third']['guards'][-1]['arms']
              and self.open_interlock.veto.phase=='advance','changed checkpoint')
        self.open_interlock.veto.phase = 'stopped'
        w.locked = True
        self.phase('support_rehearsal')
        order = ORDERS[list(self.batch['cases']).index(w.args.challenge)]
        field = d['field'] = dict(frames=[],passive=[],complete=False)
        rec = d['recovery'] = dict(checkpoint=point,order=list(order),complete=False,events=[])
        sensor = camera.Wide(w.sim,w.receiver.targets['wide'],self.field_state,d['seed'])
        initial = drive.frames(w)
        u = np.array(w.u,copy=True)
        rec.update(initial=initial.tolist(),axis=u.tolist())
        travel = [0.,0.]
        feedback(initial,u,travel,initial)

        def expose(i):
            a = self.field_state()
            check(a.tick==TICKS[i] and w.epoch==(0,0,6,10,14)[i] and len(sensor.seen)==i,'mistimed image')
            self.observe_wide(sensor,KEYS[i])
            check(sensor.previous==a==self.field_state() and not sensor.failed,'changed during exposure')
            if i>=2:
                self.passive(i,a)
        try:
            expose(0)
            w.steps(1)
            expose(1)
            for j,(index,target) in enumerate(trajectory(order),1):
                self.change(initial,u,travel,target,index)
                travel = target
                if j in (6,10,14):
                    expose(TICKS.index(354+2*j))
            w.steps(1)
            feedback(initial,u,travel,drive.frames(w))
            check(len(sensor.seen)==5 and field['frames']==list(KEYS) and w.epoch==14,'missing observation')
            self.sample('visual_field',True)
            rec['complete'] = field['complete'] = True
        finally:
            rec.update(steps=len(self.raw),epoch=w.epoch)


def worker(out,lua,port,jobs):
    with patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World):
        return native.worker(out,lua,port,jobs)
