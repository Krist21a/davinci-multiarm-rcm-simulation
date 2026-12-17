"""Full-field fixture rehearsal at the closed second return in a disposable P1 simulation."""
from unittest.mock import patch

import phase4_joint_restage as native
from phase4_joint_restage import session as s,script,seal,MODE,check
import phase4_view_fixture as scene
import phase4_view_shutter as camera
from phase4_view_fixture import fixture

SCENARIOS = ('occlusion_fixed','occlusion_moving','view_bias','nominal')
HOME = (3.,0.,.08)
OFFSET = tuple(a+b for a,b in zip(HOME,fixture.BIAS,strict=True))


def conditions(batch):
    """The fixed obstacle uses the 0.5 mm development mount. These are not Q6 slots."""
    cases = list(batch['cases'])
    bands = [batch['probes'][name]['band'] for name in cases]
    check(bands==[.0005,.0001,.0015,None] and batch['binding']['field_protocol']['scenarios']==list(SCENARIOS)
          and tuple(batch['binding']['camera'])==HOME,'changed camera exercise')
    return {name:fixture.Condition('field'+str(i),1,SCENARIOS[i],bands[i],name)
            for i,name in enumerate(cases)}


class World(s.World):
    locked = False
    epoch = 0

    def call(self,name,*args):
        if self.locked:
            check(name not in ('setToolPose','setRCMTarget','setGrip','setToolTarget','homeRCM'),
                  'ordinary motion disabled at camera checkpoint')
        return super().call(name,*args)

    def change(self,target,instant):
        """Only a fixture offset and its inverse. No translation of any tool."""
        camera.validate(instant)
        check(self.locked and self.epoch in (0,1) and self.epoch==instant.epoch
              and target==(OFFSET,HOME)[self.epoch] and instant.ecm==(HOME,OFFSET)[self.epoch]
              and self.position==15 and self.spent and self.bitten and self.advanced
              and self.active is self.ticket is self.armed_verb is self.camera_ticket is None
              and self.authorization is self.next_permit is self.permit is self.adjustment is self.authorizer is None
              and self.truth.strict and not self.markers and not self.receiver.failed
              and self.receiver.count==6 and self.receiver.sequence==20 and instant.sensor==self.cam
              and self.sim.getSimulationTime()==instant.stamp and tuple(self.target_of(self.view))==instant.ecm,
              'unbound camera change')
        args = (self.index[self.view],*target)
        check(s.sync.monitor.Synchronous.call(self,'setRCMTarget',*args) is True
              and tuple(self.target_of(self.view))==target,'native camera command refused')
        self.epoch += 1
        self.steps(1)


class Trial(native.prior.Trial):
    def handoff(self,data):
        data.update(cycles={},released=False)
        try:
            s.prior.Trial.handoff(self,data)
        except s.paired.fsm.Stop as exc:
            raise ValueError(str(exc)) from exc
        check(data['field']['complete'] and data['closed'] and data['closures']==2
              and not data['ready'] and not data['returned'],'incomplete closed exercise')
        data.update(mode=MODE,state='WIDE_OBSERVED_CLOSED')

    def field_state(self):
        w,p,d = self.w,self.port,self.data
        pair = d['third']
        stamp = w.sim.getSimulationTime()
        q = tuple(w.target_of(w.view))
        check(w.locked and w.position==15 and w.ticket is None and not w.receiver.failed
              and w.truth.strict and not w.markers and w.receiver.count==6 and w.receiver.sequence==20
              and w.cam==pair['sensor'] and w.on_step==self.watch and w.far==.30 and p.closures==2
              and p.closed() and p.safe() and self.open_interlock.veto.phase=='stopped'
              and q==(HOME,OFFSET,HOME)[w.epoch] and s.arms(w)==pair['guards'][-1]['arms']
              and abs(stamp-pair['stamp']-.05*(len(self.raw)-353))<1.e-7,'unexpected camera or arm state')
        if q==HOME:
            s.at(w.camera(),self.batch['station'])
        return camera.feedback.Exposure(stamp,len(self.raw),w.epoch,w.cam,q,True,True,2)

    def observe_wide(self,eye,key):
        at = self.field_state()
        frames,row = eye.expose(at)
        check(key not in self.data and key not in self.open_images,'duplicate full field')
        self.open_images[key] = frames
        self.data[key] = row
        self.data['field']['frames'].append(key)
        print('field',key,at.tick,at.ecm,flush=True)

    def challenge(self):
        w,d = self.w,self.data
        point = fixture.checkpoint(d)
        check(self.ensure(2,0,0,0)==d['third']['guards'][-1]['arms']
              and self.open_interlock.veto.phase=='advance','changed checkpoint')
        self.open_interlock.veto.phase = 'stopped'
        w.locked = True
        self.phase('field_rehearsal')
        rec = d['field'] = dict(checkpoint=point,frames=[],moves=[],positions=[],complete=False)
        eye = camera.Wide(w.sim,w.receiver.targets['wide'],self.field_state,d['seed'])
        self.observe_wide(eye,'field_reference')
        condition = conditions(self.batch)[w.args.challenge]
        obstacle = None

        def change(goal):
            before = self.field_state()
            record = dict(start=before.tick,before=list(before.ecm),target=list(goal),accepted=False)
            rec['moves'].append(record)
            w.change(goal,before)
            after = self.field_state()
            check(after.epoch==before.epoch+1 and after.tick==before.tick+1 and after.ecm==goal,
                  'unverified camera arrival')
            record.update(end=after.tick,after=list(after.ecm),accepted=True)

        if condition.scenario.startswith('occlusion_'):
            obstacle = scene.Obstacle(self,condition,self.field_state)
            rec['obstacle'] = obstacle.install()
        elif condition.scenario=='view_bias':
            change(OFFSET)
        for i in (1,2):
            w.steps(1)
            if obstacle:
                rec['positions'].append(obstacle.before_work())
            self.observe_wide(eye,'field_'+str(i))
        if condition.scenario=='view_bias':
            change(HOME)
        final = self.field_state()
        check(final.ecm==HOME and not eye.failed and len(eye.seen)==3,'unrestored camera or missing field')
        self.sample('visual_field',True)
        rec.update(complete=True,steps=final.tick)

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
