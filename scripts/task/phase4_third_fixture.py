"""Prescribed support exposure only after a complete V16 third park and optical review."""
from dataclasses import dataclass
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_resume_lens as lens
from phase4_resume_lens import base,s,check
from phase4_support_resume import capture
import phase4_support_ramp as drive

ORDERS = ('hold','left_out','right_out','both_out')
ARMS = drive.ARMS
STEP = .000025
START = 463
END = 475
KEY = 'third_fixture'


def distances(order,n):
    check(order in ORDERS and type(n) is int and 0<=n<=6,'invalid fixture index')
    return [STEP*n if order in ('both_out',side+'_out') else 0. for side in ('left','right')]


def targets(initial,u,travel):
    check(any(travel==distances(o,i) for o in ORDERS for i in range(7)),'invalid travel')
    return np.stack([drive.targets(initial,u,v)[i] for i,v in enumerate(travel)])


def feedback(initial,u,travel,actual):
    desired = targets(initial,u,travel)
    x = np.asarray(actual,float)
    check(x.shape==(2,3,4) and np.isfinite(x).all(),'bad feedback')
    error = np.linalg.norm(x[:,:,3]-desired,axis=1)
    check((error<=1.e-5).all() and (np.sum(x[:,:,1:3]*initial[:,:,1:3],axis=1)>.9999).all(),
          'incorrect fixture readback')
    return dict(distance_mm=(1000.*error).tolist(),
                displacement_mm=(1000.*((x[:,:,3]-initial[:,:,3])@u)*[-1.,1.]).tolist())


@dataclass(frozen=True)
class Instant:
    stamp: float
    tick: int
    update: int
    sensor: int


class World(base.World):
    testing = False
    update = 0
    pending = 0
    fixture_command = None

    def support(self,arm,q,a):
        check(self.testing and self.locked and self.pending in (0,1) and arm==ARMS[self.pending]
              and self.position==25 and self.spent and self.bitten and self.advanced
              and self.active is self.ticket is self.armed_verb is self.camera_ticket is None
              and self.authorization is self.next_permit is self.permit is self.adjustment is self.authorizer is None
              and self.truth.strict and not self.markers and not self.receiver.failed and self.receiver.count==8
              and self.receiver.sequence==28 and self.sim.getSimulationTime()==a.stamp and a.sensor==self.cam
              and 0<=self.update==a.update<6 and a.tick==START+2*a.update and self.fixture_command is not None
              and self.fixture_command[self.pending]==q and np.shape(q)==(6,) and np.isfinite(q).all(),
              'unbound third-park motion')
        self.pending += 1
        ok = s.sync.monitor.Synchronous.call(self,'setToolPose',self.index[arm],*map(float,q))
        return bool(ok is True and np.allclose(self._tool_q(arm)[0],q,atol=1.e-6,rtol=0.))

    def steps(self,n):
        if not self.testing:
            return super().steps(n)
        check(self.locked and self.pending==2 and n==2 and self.update<6 and self.fixture_command is not None,
              'incomplete support transaction')
        super().steps(n)
        self.update += 1
        self.pending = 0
        self.fixture_command = None


class Trial(lens.Trial):
    def handoff(self,data):
        data.update(cycles={},released=False)
        try:
            s.prior.Trial.handoff(self,data)
        except s.paired.fsm.Stop as exc:
            raise ValueError(str(exc)) from exc
        check(data['closed'] and data['closures']==3 and not data['ready'] and not data['returned']
              and not data['released'] and data['fixture']['complete'],'unfinished fixture')
        data.update(mode=base.MODE,state='THIRD_FIXTURE_CLOSED')

    def close_once(self):
        s.tracked.Trial.close_once(self)
        d = self.data
        self.phase('second_review')
        d['measured_progress'] = self.current_work()
        with patch.dict(s.first.host.packet.VIEWS,s.core.entry.camera.VIEWS):
            s.visit(self,d['measured_progress'],2)
            self.challenge()
            self.stroke(2)
            self.calibrate()

    def snapshot(self):
        w,p,d = self.w,self.port,self.data
        pair = d['fourth']
        old = pair['guards'][-1]['arms']
        now = s.arms(w)
        stamp = w.sim.getSimulationTime()
        veto = self.open_interlock.veto
        check(w.locked and w.testing and w.position==25 and w.ticket is None and not w.receiver.failed
              and w.truth.strict and not w.markers and w.receiver.count==8 and w.cam==pair['sensor']
              and w.on_step==self.watch and w.far==.30 and p.closures==3 and p.closed() and p.safe()
              and veto.phase=='stopped' and list(veto.last.token)==pair['token']==[3,29] and pair['accepted']
              and w.receiver.sequence==28 and w.receiver.stamp==pair['stamp']
              and np.allclose(w.target_of(w.view),self.batch['binding']['camera'],rtol=0.,atol=1.e-7)
              and abs(stamp-pair['stamp']-.05*(len(self.raw)-START))<1.e-7 and now['psm2']==old['psm2']
              and all(now[arm][k]==old[arm][k] for arm in ARMS for k in ('jaw','joints'))
              and len(self.raw)==START+w.update*2,'changed camera, jaws or closed cutter')
        s.at(w.camera(),self.batch['station'])
        return Instant(stamp,len(self.raw),w.update,w.cam)

    def calibrate(self):
        w,d = self.w,self.data
        check(self.ensure(3,0,0,0)==d['fourth']['guards'][-1]['arms'] and len(self.raw)==START
              and self.open_interlock.veto.phase=='advance' and w.update==w.pending==0 and not w.locked,
              'not at verified third park')
        self.open_interlock.veto.phase = 'stopped'
        w.locked = w.testing = True
        self.phase('closed_third_fixture')
        order = ORDERS[list(self.batch['cases']).index(w.args.challenge)]
        initial,u = drive.frames(w),np.array(w.u,copy=True)
        rec = d['fixture'] = dict(order=order,events=[],initial=initial.tolist(),axis=u.tolist(),
                                 complete=False,authority=False)
        for j in range(6):
            a = self.snapshot()
            check(w.fixture_command is None and not w.pending and a.update==j,'unexpected update')
            old,travel = distances(order,j),distances(order,j+1)
            before = drive.frames(w)
            feedback(initial,u,old,before)
            xyz = targets(initial,u,travel)
            pose = s.arms(w)
            q = [drive.joint_solution(w,arm,xyz[i],initial[i,:,2],initial[i,:,1]).tolist()
                 if travel[i] else pose[arm]['q'] for i,arm in enumerate(ARMS)]
            check(self.snapshot()==a and s.arms(w)==pose and np.array_equal(drive.frames(w),before)
                  and np.shape(q)==(2,6) and np.isfinite(q).all(),'changed during solve')
            row = dict(start=a.tick,target_m=travel,before=pose,q=q,accepted=[],readback=False)
            rec['events'].append(row)
            w.fixture_command = q
            for i,arm in enumerate(ARMS):
                check(w.support(arm,q[i],a) and self.snapshot()==a,'fixture rejected')
                row['accepted'].append(arm)
            feedback(initial,u,travel,drive.frames(w))
            w.steps(2)
            b = self.snapshot()
            check(b.update==j+1 and b.tick==a.tick+2 and abs(b.stamp-a.stamp-.1)<1.e-7 and not w.pending,
                  'unfinished step')
            row.update(readback=True,after=s.arms(w),end=b.tick,
                       proof=feedback(initial,u,travel,drive.frames(w)))
        at = self.snapshot()
        check(at.tick==END and KEY not in self.open_images and KEY not in d,'invalid exposure')
        started = perf_counter_ns()
        pose = s.arms(w)
        pixels,shot,proof = capture(w.sim,w.cam,at.stamp,1,d['seed'])
        self.open_images[KEY] = pixels
        digest = s.live.source.sensor.optics.fingerprint(pixels)
        d[KEY] = dict(stamp=at.stamp,steps=at.tick,digest=digest,lens=proof,shutter=shot,arms=pose,
                      capture_ms=(perf_counter_ns()-started)*1.e-6)
        check(self.snapshot()==at and s.arms(w)==pose and digest!=d['third_park']['digest'],
              'changed during passive exposure')
        self.sample('third_fixture_closed',True)
        check(self.snapshot()==at,'continued motion')
        rec.update(complete=True)
