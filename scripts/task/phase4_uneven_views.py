"""Two synchronized stationary pairs after a registered asymmetric fixture. No third bite."""
from dataclasses import asdict

import numpy as np

import phase4_split_recovery as split
from phase4_split_recovery import bridge,camera,check
import phase4_relax_session as closed
from phase4_right_lead import drive,readback,positions


def schedule(levels):
    check(len(levels)==2 and max(levels)==1500 and min(levels) in (1000,1200),'unknown fixture')
    return [tuple(-x*1.e-6*(i+1)/30. for x in levels) for i in range(30)]


class Trial(split.Trial):
    # End the rehearsal with two closures. A support reading cannot initiate any motion.
    handoff = closed.Trial.handoff
    close_once = closed.Trial.close_once

    def change(self,initial,u,path,i):
        w,d = self.w,self.data
        a = self.physical()
        rec = d['recovery']
        old = path[i-1] if i else (0.,0.)
        goal = path[i]
        check(a.tick==353+2*i and a.epoch==i==len(rec['events']) and w.next_arm==0
              and path==schedule(rec['levels_um']) and not rec['observed'] and
              all(0.<p-q<=.00005+1.e-15 for p,q in zip(old,goal,strict=True)),'stale fixture step')
        before = drive.frames(w)
        readback(initial,u,old,before)
        points = positions(initial,u,goal)
        q = [drive.joint_solution(w,arm,points[j],initial[j,:,2],initial[j,:,1]).tolist()
             for j,arm in enumerate(drive.ARMS)]
        check(np.shape(q)==(2,6) and np.isfinite(q).all() and self.physical()==a
              and np.array_equal(drive.frames(w),before),'unverified paired solution')
        event = dict(start=a.tick,target_m=list(goal),accepted=[],readback=False,q=q)
        rec['events'].append(event)
        for j,arm in enumerate(drive.ARMS):
            check(w.support(arm,q[j],a) is True and self.physical()==a,'support refused')
            event['accepted'].append(arm)
        readback(initial,u,goal,drive.frames(w))
        w.steps(2)
        b = self.physical()
        check(b.tick==a.tick+2 and b.epoch==a.epoch+1 and w.next_arm==0 and b.sensor==a.sensor
              and abs(b.stamp-a.stamp-.1)<1.e-7,'unconfirmed fixture movement')
        event.update(end=b.tick,readback=True,proof=readback(initial,u,goal,drive.frames(w)))

    def stationary(self,j):
        w,d = self.w,self.data
        w.steps(1)
        key = 'recovery_'+str(j)
        now = self.physical()
        arms = bridge.arms(w)
        check(now.tick==414+j and now.epoch==30 and w.next_arm==0 and key not in d
              and key not in self.open_images and j==len(d['recovery']['observed']),'unexpected exposure')
        pixels,shot,lens = bridge.capture(w.sim,w.cam,now.stamp,j+1,d['seed'])
        digest = camera.optics.fingerprint(pixels)
        check(now==self.physical() and bridge.arms(w)==arms,'moving exposure')
        self.open_images[key] = pixels
        d[key] = dict(before=asdict(now),after=asdict(self.physical()),stamp=now.stamp,steps=now.tick,
                      arms=arms,digest=digest,lens=lens,shutter=shot,main_serial=w.receiver.sequence)
        d['recovery']['observed'].append(key)
        self.capture_wide(j+1,key)
        check(now==self.physical() and bridge.arms(w)==arms,'motion between synchronized views')
        print('stationary',key,now.tick,flush=True)

    def challenge(self):
        w,d = self.w,self.data
        point = bridge.fixture.checkpoint(d)
        check(self.ensure(2,0,0,0)==d['third']['guards'][-1]['arms']
              and self.open_interlock.veto.phase=='advance','changed checkpoint')
        w.locked = True
        self.phase('support_rehearsal')
        cfg = self.batch['binding']['uneven']
        levels = cfg['levels_um'][w.args.challenge]
        path = schedule(levels)
        initial,u = drive.frames(w),np.array(w.u,copy=True)
        rec = d['recovery'] = dict(checkpoint=point,levels_um=levels,initial=initial.tolist(),
                                    axis=u.tolist(),observed=[],events=[],complete=False)
        try:
            self.auxiliary = camera.Wide(w.sim,w.receiver.targets['wide'],self.fixed_view,d['seed'])
            self.capture_wide(0,'second_park')
            for i in range(30):
                self.change(initial,u,path,i)
            for j in range(2):
                self.stationary(j)
            check(len(self.auxiliary.seen)==3 and d['recovery_0']['arms']==d['recovery_1']['arms']
                  and self.physical().tick==415,'incomplete stationary pair')
            readback(initial,u,path[-1],drive.frames(w))
            self.sample('visual_field',True)
            rec['complete'] = True
        finally:
            rec.update(steps=len(self.raw),epoch=w.epoch)
            self.open_interlock.veto.phase = 'stopped'
