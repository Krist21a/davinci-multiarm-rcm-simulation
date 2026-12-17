"""Live second-return rehearsal in a disposable markerless P1 simulation."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_joint_restage as native
from phase4_joint_restage import session as s,script,seal,MODE,check
import phase4_recovery_hold as optical
import phase4_support_ramp as drive

fixture = drive.fixture


def conditions(batch):
    jobs = {v.slot:v for v in fixture.schedule(batch) if v.repeat==1}
    result = [jobs[key] for key in batch['binding']['relax_protocol']['slots']]
    check([c.probe for c in result]==list(batch['cases']) and
          [c.scenario for c in result]==['nominal','relax_large']*2,'changed rehearsal conditions')
    return {c.probe:c for c in result}


class World(s.World):
    locked = False
    epoch = 0
    next_arm = 0

    def call(self,name,*args):
        if self.locked:
            check(name not in ('setToolPose','setRCMTarget','setGrip','setToolTarget','homeRCM'),
                  'ordinary motion disabled during support recovery')
        return super().call(name,*args)

    def steps(self,n):
        if not self.locked:
            return super().steps(n)
        check((self.next_arm,n) in ((0,1),(2,2)),'incomplete bilateral transaction')
        super().steps(n)
        if n==2:
            self.next_arm = 0
            self.epoch += 1

    def support(self,arm,q,instant):
        check(self.locked and self.next_arm in (0,1) and arm==drive.ARMS[self.next_arm]
              and self.position==15 and self.spent and self.bitten and self.advanced
              and self.active is self.ticket is self.armed_verb is self.camera_ticket is None
              and self.authorization is self.next_permit is self.permit is self.adjustment is self.authorizer is None
              and self.truth.strict and not self.markers and not self.receiver.failed
              and self.receiver.count==6 and 20<=self.receiver.sequence<=28
              and self.sim.getSimulationTime()==instant.stamp and instant.epoch==self.epoch
              and instant.parked and instant.closed and instant.closures==2 and instant.sensor==self.cam
              and np.shape(q)==(6,) and np.isfinite(q).all(),'unbound support move')
        self.next_arm += 1
        # Same native setToolPose collision/RCM gate as a chain move. No simulation step here.
        ok = s.sync.monitor.Synchronous.call(self,'setToolPose',self.index[arm],*map(float,q))
        return bool(ok is True and np.allclose(self._tool_q(arm)[0],q,atol=1.e-6,rtol=0.))


class Trial(native.prior.Trial):
    def handoff(self,data):
        data.update(cycles={},released=False)
        try:
            s.prior.Trial.handoff(self,data)
        except s.paired.fsm.Stop as exc:
            raise ValueError(str(exc)) from exc
        check(data['recovery']['complete'] and data['closed'] and data['closures']==2
              and not data['ready'] and not data['returned'],'incomplete closed exercise')
        data.update(mode=MODE,state='SUPPORT_CONFIRMED_CLOSED')

    def snapshot(self):
        w,p,d = self.w,self.port,self.data
        pair = d['third']
        prev = pair['guards'][-1]['arms']
        now = s.arms(w)
        stamp = w.sim.getSimulationTime()
        check(w.locked and w.position==15 and w.ticket is None and not w.receiver.failed
              and w.truth.strict and not w.markers and w.receiver.count==6 and w.cam==pair['sensor']
              and w.on_step==self.watch and w.far==.30 and p.closures==2 and p.closed()
              and self.open_interlock.veto.phase=='stopped' and p.safe()
              and np.allclose(w.target_of(w.view),self.batch['binding']['camera'],rtol=0.,atol=1.e-7)
              and abs(stamp-pair['stamp']-.05*(len(self.raw)-353))<1.e-7 and now['psm2']==prev['psm2']
              and all(now[a][k]==prev[a][k] for a in drive.ARMS for k in ('jaw','joints')),
              'support posture or camera changed')
        s.at(w.camera(),self.batch['station'])
        return optical.Instant(w.epoch,len(self.raw),stamp,w.cam,True,True,2)

    def measure_recovery(self,i,policy):
        w,d = self.w,self.data
        w.steps(1)
        before = self.snapshot()
        pose = s.arms(w)
        key = 'recovery_'+str(i)
        start = perf_counter_ns()
        check(0<=i<8 and w.receiver.sequence==20+i and key not in d,'wrong recovery exposure')
        with ThreadPoolExecutor(max_workers=1) as pool:
            draw = s.first.host.Draw(pool,self.park_rng,'work')
            raw,shutter = w.receiver.capture(w.cam,before.stamp,'work')
            a,z,valid,pending = s.first.host.convert(pool,raw,draw)
            rgb,digest = pending.result()
            arrays = s.first.host.packet.packet('work',(rgb,z,valid))
            check(a.result()[0] is rgb and all(not x.flags.writeable for x in arrays),'mutable image')
        self.open_images[key] = arrays
        row = d[key] = dict(before=asdict(before),stamp=before.stamp,shutter=shutter,arms=pose,
                            digest=digest,consumed=False,lens=w.receiver.session)
        d['recovery']['observed'].append(key)
        try:
            check(digest==s.live.source.sensor.optics.fingerprint(arrays) and w.receiver.sequence==21+i,
                  'different recovery capture')
            _,event = s.live.measurement(self.ask_hold,self.reference,arrays)
            row['event'] = event
            anchor = d['hold']['arrival']
            check(all(event['reply'][k]==anchor['reply'][k] for k in ('facts','points','measurement'))
                  and s.arms(w)==pose,'different anchor or moving tools')
            after = self.snapshot()
            row['after'] = asdict(after)
            answer = policy.consume(event,before,after)
            row.update(consumed=True,decision=answer)
            print('optical hold',i,answer['transition'],round(answer['e_out_mm'],3),flush=True)
            return answer
        finally:
            row['timing'] = s.live.clock.assess(row['consumed'],(perf_counter_ns()-start)*1.e-6)

    def challenge(self):
        w,d = self.w,self.data
        point = fixture.checkpoint(d)
        check(self.ensure(2,0,0,0)==d['third']['guards'][-1]['arms']
              and self.open_interlock.veto.phase=='advance','changed checkpoint')
        self.open_interlock.veto.phase = 'stopped'
        w.locked = True
        self.phase('support_rehearsal')
        rec = d['recovery'] = dict(checkpoint=point,observed=[],complete=False)
        ramp = drive.Ramp(self,self.snapshot,w.support)
        rec.update(events=ramp.events,initial=ramp.initial.tolist(),axis=ramp.u.tolist())
        condition = conditions(self.batch)[w.args.challenge]
        try:
            if fixture.recipe(condition):
                ramp.relax(condition)
            fixture.receipt(condition,ramp.events)
            rec['fixture_end'] = len(ramp.events)
            initial = self.snapshot()
            rec['initial_view'] = asdict(initial)
            policy = optical.Recovery(d['hold']['arrival']['ids'][0],initial)
            for i in range(8):
                answer = self.measure_recovery(i,policy)
                if answer['transition']=='RECOVER_TENSION':
                    policy.execute(answer,self.snapshot(),ramp.recover)
                elif policy.done:
                    break
            check(policy.done and self.snapshot()==policy.last and not ramp.failed and w.next_arm==0,
                  'incomplete recovery')
            self.sample('visual_recovered',True)
            rec.update(complete=True,requests=policy.updates,travel_m=policy.travel)
        finally:
            rec.update(steps=len(self.raw),epoch=w.epoch,failed=ramp.failed)

    def close_once(self):
        s.tracked.Trial.close_once(self)
        d = self.data
        self.phase('second_review')
        d['measured_progress'] = self.current_work()
        with patch.dict(s.first.host.packet.VIEWS,s.core.entry.camera.VIEWS):
            s.visit(self,d['measured_progress'],2)
            self.challenge()


def worker(out,lua,port,jobs):
    with patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World):
        return native.worker(out,lua,port,jobs)
