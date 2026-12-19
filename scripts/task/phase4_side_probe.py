"""Isolated unilateral relaxation fixture. No vision, recovery, third cut or release."""
from unittest.mock import patch
import numpy as np

import phase4_full_packet as wide
from phase4_full_packet import camera,install,HOME
import phase4_relax_session as relax
from phase4_relax_session import drive,s,native,World,script,seal,MODE,fixture,check

ARMS = drive.ARMS
KEYS = ('field_reference','field_1','field_2','field_3','field_4')
TICKS = (353,354,366,378,379)
ORDERS = ((0,1),(1,0),(0,1),(1,0))
STEP = -.00005


def trajectory(order):
    check(tuple(order) in ORDERS,'invalid alternation')
    counts = [0,0]
    for arm in order:
        for _ in range(6):
            counts[arm] += 1
            yield arm,[n*STEP for n in counts]


def goals(initial,u,travel):
    check(len(travel)==2 and all(drive.number(x) and 6*STEP<=x<=0. for x in travel),'fixture bounds')
    return np.stack([drive.targets(initial,u,d)[i] for i,d in enumerate(travel)])


def feedback(initial,u,travel,actual):
    """Use the same fixed-origin and attitude tolerances as the bilateral drive."""
    xyz = goals(initial,u,travel)
    m = np.asarray(actual,float)
    check(m.shape==(2,3,4) and np.isfinite(m).all(),'invalid arm pose')
    distance = np.linalg.norm(m[:,:,3]-xyz,axis=1)
    check((distance<=1.e-5).all() and (np.sum(m[:,:,1:3]*initial[:,:,1:3],axis=1)>.9999).all(),
          'changed support position or attitude')
    return dict(distance_mm=(1000.*distance).tolist(),
                displacement_mm=(1000.*((m[:,:,3]-initial[:,:,3])@u)*[-1.,1.]).tolist())


class Trial(relax.Trial,wide.Trial):
    def field_state(self):
        w = self.w
        a = self.snapshot()
        q = tuple(w.target_of(w.view))
        check(q==HOME and w.next_arm==0 and w.receiver.sequence==20,'wrong stationary framing')
        return camera.feedback.Exposure(a.stamp,a.tick,0,a.sensor,q,True,True,2)

    def change(self,initial,u,old,travel,index):
        w,d = self.w,self.data
        a = self.snapshot()
        j = len(d['recovery']['events'])
        check(a.epoch==j and a.tick==354+2*j and w.next_arm==0 and w.receiver.sequence==20
              and np.allclose(np.subtract(travel,old),np.eye(2)[index]*STEP,rtol=0.,atol=1.e-15),
              'unbound unilateral stimulus')
        before = drive.frames(w)
        feedback(initial,u,old,before)
        positions = goals(initial,u,travel)
        arms = s.arms(w)
        q = [arms[arm]['q'] for arm in ARMS]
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
        field = d['field'] = dict(frames=[],complete=False)
        rec = d['recovery'] = dict(checkpoint=point,order=list(order),complete=False,events=[])
        sensor = camera.Wide(w.sim,w.receiver.targets['wide'],self.field_state,d['seed'])
        initial = drive.frames(w)
        u = np.array(w.u,copy=True)
        rec.update(initial=initial.tolist(),axis=u.tolist())
        travel = [0.,0.]
        feedback(initial,u,travel,initial)

        def expose(i):
            a = self.field_state()
            check(a.tick==TICKS[i] and w.epoch==(0,0,6,12,12)[i] and len(sensor.seen)==i,'mistimed image')
            self.observe_wide(sensor,KEYS[i])
            check(sensor.previous==a==self.field_state() and not sensor.failed,'changed during exposure')
        try:
            expose(0)
            w.steps(1)
            expose(1)
            for j,(index,target) in enumerate(trajectory(order),1):
                self.change(initial,u,travel,target,index)
                travel = target
                if j%6==0:
                    expose(1+j//6)
            w.steps(1)
            expose(4)
            feedback(initial,u,travel,drive.frames(w))
            check(len(sensor.seen)==5 and field['frames']==list(KEYS) and w.epoch==12,'missing observation')
            self.sample('visual_field',True)
            rec['complete'] = field['complete'] = True
        finally:
            rec.update(steps=len(self.raw),epoch=w.epoch)


def worker(out,lua,port,jobs):
    with patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World):
        return native.worker(out,lua,port,jobs)
