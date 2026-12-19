"""Stationary scissors at the V16 third approach. Disturb only the two graspers, then stop."""
from time import perf_counter_ns

import numpy as np

import phase4_third_crossover as wide
from phase4_third_fixture import Instant,drive,s,base,capture,check,ARMS,STEP,lens
from phase4_third_crossover import fixture

ORDERS = ('hold','right_out','both_in','translate_right')
SIGNS = ((0,0),(0,1),(-1,-1),(-1,1))
START,END = 390,402
TICKS = (START,396,END)
HD = ('third_stage','stage_mid','stage_end')
WIDE = tuple(k+'_wide' for k in HD)


def distances(order,n):
    check(order in ORDERS and type(n) is int and 0<=n<=6,'invalid stage motion')
    return [STEP*n*i for i in SIGNS[ORDERS.index(order)]]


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


class World(fixture.World):
    testing = False
    update = 0
    pending = 0
    fixture_command = None

    def support(self,arm,q,a):
        check(self.testing and self.locked and self.pending in (0,1) and arm==ARMS[self.pending]
              and self.position==17 and self.spent and self.bitten and self.advanced
              and self.active is self.ticket is self.armed_verb is self.camera_ticket is None
              and self.authorization is self.next_permit is self.permit is self.adjustment is self.authorizer is None
              and self.truth.strict and not self.markers and not self.receiver.failed and self.receiver.count==6
              and self.receiver.sequence==23 and self.sim.getSimulationTime()==a.stamp and a.sensor==self.cam
              and 0<=self.update==a.update<6 and a.tick==START+2*a.update and self.fixture_command is not None
              and self.fixture_command[self.pending]==q and np.shape(q)==(6,) and np.isfinite(q).all(),
              'unbound third-stage motion')
        self.pending += 1
        ok = s.sync.monitor.Synchronous.call(self,'setToolPose',self.index[arm],*map(float,q))
        return bool(ok is True and np.allclose(self._tool_q(arm)[0],q,atol=1.e-6,rtol=0.))


class Trial(fixture.Trial):
    def handoff(self,data):
        data.update(cycles={},released=False)
        try:
            s.prior.Trial.handoff(self,data)
        except s.paired.fsm.Stop as exc:
            raise ValueError(str(exc)) from exc
        check(data['closed'] and data['closures']==2 and not data['ready'] and not data['returned']
              and not data['released'] and data['fixture']['complete'],'unfinished fixture')
        data.update(mode=base.MODE,state='STAGE_FIXTURE_CLOSED')

    def stroke(self,n):
        # Stop at the last accepted closed approach, before the opening proof is constructed.
        w,d = self.w,self.data
        check(n==2 and not d['cycles'],'repeated approach')
        cycle = d['cycles']['2'] = dict(actions=[],images={},hold={},gauge=[])
        model,limits,protocol = s.first.reach.constants()
        pose = self.batch['station']
        settings = self.batch['binding']['settings']
        self.phase('approach_3')
        cycle['approach'] = s.chain.approach(d,n,pose,model,limits)
        self.execute(n,0)
        self.observe_chain(n,0,model)
        w.steps(1)
        self.observe_chain(n,1,model)
        cycle['near'] = s.chain.near(d,n,pose,model,limits,protocol,settings)
        self.execute(n,1)
        self.observe_chain(n,2,model)

    def snapshot(self):
        w,p,d = self.w,self.port,self.data
        pair = d['third']
        old = d['cycles']['2']['actions'][-1]['after']
        now = s.arms(w)
        stamp = w.sim.getSimulationTime()
        veto = self.open_interlock.veto
        check(w.locked and w.testing and w.position==17 and w.ticket is None and not w.receiver.failed
              and w.truth.strict and not w.markers and w.receiver.count==6 and w.cam==pair['sensor']
              and w.on_step==self.watch and w.far==.30 and p.closures==2 and p.closed() and p.safe()
              and veto.phase=='stopped' and list(veto.last.token)==pair['token']==[2,21] and pair['accepted']
              and w.receiver.sequence==23 and d['third_stage']['consumed'] and w.receiver.stamp==d['third_stage']['stamp']
              and np.allclose(w.target_of(w.view),self.batch['binding']['camera'],rtol=0.,atol=1.e-7)
              and abs(stamp-d['third_stage']['stamp']-.05*(len(self.raw)-START))<1.e-7 and now['psm2']==old['psm2']
              and all(now[arm][k]==old[arm][k] for arm in ARMS for k in ('jaw','joints'))
              and len(self.raw)==START+w.update*2,'changed camera, jaws or closed cutter')
        s.at(w.camera(),self.batch['station'])
        return Instant(stamp,len(self.raw),w.update,w.cam)

    def view_at(self,i):
        w,d = self.w,self.data
        tag,key = HD[i],WIDE[i]
        at = self.snapshot()
        pose = s.arms(w)
        check(at.tick==TICKS[i] and at.update==3*i and not w.pending and w.fixture_command is None
              and [k for k in WIDE if k in d or k in self.open_images]==list(WIDE[:i]),'unpaired stage view')
        if i:
            check(tag not in self.open_images and tag not in d,'repeated stage view')
            started = perf_counter_ns()
            pixels,shot,proof = capture(w.sim,w.cam,at.stamp,5+i,d['seed'])
            self.open_images[tag] = pixels
            digest = s.live.source.sensor.optics.fingerprint(pixels)
            d[tag] = dict(stamp=at.stamp,steps=at.tick,digest=digest,lens=proof,shutter=shot,arms=pose,
                          capture_ms=(perf_counter_ns()-started)*1.e-6)
        check(at==self.snapshot() and d[tag]['steps']==at.tick and d[tag]['stamp']==at.stamp and
              s.arms(w)==pose and tag in self.open_images,'unstable HD capture')
        frames,record = wide.capture(w.sim,w.receiver.targets['wide'],d['third'],at.stamp,d['seed'],i)
        self.open_images[key] = frames
        d[key] = dict(record,steps=at.tick,stamp=at.stamp,anchor=tag,paired=d[tag]['digest'],closures=2)
        check(at==self.snapshot() and s.arms(w)==pose and len({d[k]['digest'] for k in
              HD[:i+1]+WIDE[:i+1]})==2*(i+1),'unstable or repeated stage pair')

    def calibrate(self):
        w,d = self.w,self.data
        check(self.ensure(2,31,3,2)==d['cycles']['2']['actions'][-1]['after'] and len(self.raw)==START
              and self.open_interlock.veto.phase=='advance' and w.update==w.pending==0 and not w.locked
              and d['third_stage']['consumed'] and 'reserve' not in d['cycles']['2'],'not at closed stage')
        self.open_interlock.veto.phase = 'stopped'
        w.locked = w.testing = True
        self.phase('closed_stage_fixture')
        self.view_at(0)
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
            if j in (2,5):
                self.view_at((j+1)//3)
        at = self.snapshot()
        check(at.tick==END and len(rec['events'])==6,'incomplete stage')
        self.sample('stage_fixture_closed',True)
        check(self.snapshot()==at,'continued motion')
        rec.update(complete=True)
