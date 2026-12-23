"""One third stroke after a confirmed image-directed camera change. No terminal authority."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

import phase4_field_stage as stage
import phase4_resume_timeline as timeline
from phase4_field_stage import (old,control,s,check,eyes,support,paired,camera,HOME,NOISE,KEYS,TAGS,STAGE,
                               RENDER,full_wall,near,staged,adapt,axis,factory)
from phase4_resume_timeline import chain,progress

NAMES = chain.tags(2)[4:]
STEPS = (391,406,459,460)
BASE = 356
STREAM = 355


def reserve(veto,placed,far,model):
    proof = placed['staged']['proof']
    check(placed['decision']['issued'] and placed['decision']['supported'] and not placed['open_authority']
          and placed['staged']['reason'] is None and proof and list(placed['hold'])==list(STAGE)
          and all(e['timing']['functional'] for e in placed['hold'].values())
          and placed['witnesses']==list(stage.WITNESSES)
          and proof['ids'][:4]==[placed['images'][k]['result']['digest'] for k in stage.SHOTS]
          and proof['end_q']==placed['decision']['candidate']['candidates'][-1]['hypothetical_q']
          and veto.phase=='advance' and veto.last.status=='BELOW_CERT' and veto.last.closures==2
          and veto.last.prefix==5 and veto.last.token==(2,21),'invalid open handoff')
    return progress.reserve(veto,proof,[placed['images'][k] for k in STAGE],
                            [placed['rows'][k] for k in STAGE],far,model)


def inspect(row,frame,proof,i,far,model):
    check(i in range(4) and row['steps']==STEPS[i] and row['shutter']['serial']==25+i
          and row['shutter']['stamp']==row['stamp'] and row['digest']!=row['work_digest']
          and row['digest']==frame['result']['digest'] and row['epoch']==far['shutter']['epoch'],
          'changed stroke image')
    # Exactly three physical steps separate the parked review and the selected approach.
    with patch.object(timeline,'PAUSE',BASE-353):
        return timeline.inspect(row,frame,proof,2,i+4,far,model)


def optics(tag,row,serial,far):
    head = tag['initial']
    check(head==tag['final']==dict(tag['during'],lens=head['lens']) and not tag['stopped']
          and paired.sensor.matches(head['lens'],paired.sensor.REVIEW)
          and paired.sensor.matches(tag['during']['lens'],(*old.NATIVE[:2],np.deg2rad(old.NATIVE[2])))
          and head['head']==row['shutter']['sensor']==far['shutter']['sensor']
          and head['target']==far['shutter']['surface'] and head['stamp']==row['stamp']
          and tag['entropy'][1:]==[STREAM,serial] and tag['stream']==1936
          and tag['digest']==row['digest'] and abs(head['near']-.002)<1.e-7 and abs(head['far']-.3)<1.e-7
          and np.allclose(np.asarray(head['pose']).reshape(3,4),np.column_stack((far['cam_R'],far['cam_t'])),
                          rtol=0.,atol=1.e-7),'unbound blade view')


class World(stage.World):
    def return_closed(self,stamp):
        check(self.position==23 and self.locked and self.ticket is self.transfer is self.adjustment_ticket is None
              and self.used and self.epoch==1 and self.expected!=HOME and self.expected[2]==HOME[2]
              and self.spent and self.bitten and self.advanced and self.truth.strict and not self.markers
              and self.active is self.permit is self.authorizer is self.armed_verb is self.authorization is None
              and self.next_permit is self.adjustment is self.camera_ticket is None and
              self.receiver.count==6 and self.receiver.sequence==28 and not self.receiver.failed
              and self.receiver.stamp==stamp==self.sim.getSimulationTime()
              and tuple(self.target_of(self.view))==self.expected,'unverified camera return')
        args = (self.index[self.view],*HOME)
        check(s.sync.monitor.Synchronous.call(self,'setRCMTarget',*args) is True
              and tuple(self.target_of(self.view))==HOME,'incomplete return')
        self.expected = HOME
        self.epoch += 1
        self.steps(1)


class Trial(stage.Trial):
    monitoring_bite = False

    def handoff(self,data):
        data.update(cycles={},released=False)
        try:
            s.prior.Trial.handoff(self,data)
        except s.paired.fsm.Stop as exc:
            raise ValueError(str(exc)) from exc
        done = data.get('camera_stroke')
        check(data['field']['complete'] and data['approach']['complete'] and data['closed']
              and data['closures']==2+int(bool(done)) and (not done or done['complete'])
              and not data['ready'] and not data['returned'] and self.w.expected==HOME and self.w.locked
              and self.open_interlock.veto.phase=='stopped','incomplete shutter or stroke')
        data.update(mode=stage.old.step.MODE,state='THIRD_CAMERA_REVIEWED')

    def watch(self):
        if not self.monitoring_bite:
            return super().watch()
        old.isolated.Trial.watch(self)
        w,p = self.w,self.port
        check(18<=w.position<=23 and w.ticket is None and w.receiver.count==6 and
              w.receiver.sequence in range(24,29) and w.truth.strict and not w.markers,'unexpected transition')
        self.data['camera_stroke']['trace'].append(dict(step=len(self.raw),stamp=w.sim.getSimulationTime(),
                q=p.q().tolist(),jaws=p.grip().tolist(),ecm=list(w.target_of(w.view)),
                serial=w.receiver.sequence,position=w.position))

    def state_at(self,tick,position,serial,ecm):
        w,p,d = self.w,self.port,self.data
        a = s.arms(w)
        check(w.locked and w.position==position and w.on_step==self.watch and self.monitoring_bite
              and w.ticket is w.transfer is w.adjustment_ticket is w.armed_verb is None
              and w.cam==d['third']['sensor'] and w.far==.30 and not w.markers and w.truth.strict
              and w.spent and w.bitten and w.advanced and not w.receiver.failed and w.receiver.count==6
              and w.receiver.sequence==serial and tuple(w.target_of(w.view))==w.expected==ecm
              and p.safe() and p.closed()==(position not in (18,19)) and p.closures==2+int(position>=20)
              and len(self.raw)==tick and abs(w.sim.getSimulationTime()-d['third']['stamp']-.05*(tick-353))<1.e-7
              and all(a[x]==d['third']['guards'][-1]['arms'][x] for x in s.first.cut.SIDES),
              'unconfirmed aperture, camera or support')
        s.live.first_review.grade.static(self.r['plain'],w.audit_plain())
        return a

    def command_after_stage(self,i,at):
        w,p,d = self.w,self.port,self.data
        cycle = d['camera_stroke']
        delta,j,duration,verb = chain.ACTIONS[i]
        start = BASE+delta
        stamp = w.sim.getSimulationTime()
        before = self.state_at(start,15+i,20+j,at.ecm)
        prior = cycle['actions'][-1] if cycle['actions'] else d['placement']['action']
        veto = self.open_interlock.veto
        plan,token = cycle['proof'],cycle['reserve']
        check(i in range(2,8) and len(cycle['actions'])==i-2 and before==prior['after']
              and veto.phase=='review' and veto.last.prefix==5 and veto.last.closures==2
              and token['start_q']==plan['q'] and token['end_q']==plan['end_q']
              and token['token']==list(veto.last.token) and len(cycle['hold'])==j-4
              and all(e['timing']['functional'] for e in cycle['hold'].values()),'stale decision')
        if i<=4:
            row = d[stage.WITNESSES[-1]] if i==2 else d[NAMES[i-3]]
            check(row['stamp']==stamp==w.receiver.stamp and row['steps']==start and row['shutter']['serial']==20+j
                  and np.array_equal(p.q(),row['q']) and np.array_equal(p.grip(),row['jaws'])
                  and (token['stamp']==stamp if i==2 else row['consumed'] and
                       row['decision']['digest']==row['digest']),'expired shutter')
        value = chain.motion(cycle,i)
        name = 'setToolPose' if verb is None else 'setGrip'
        args = (w.index[w.cutter],*(map(float,value) if verb is None else [value]))
        self.phase('camera_stroke_'+str(i))
        action = dict(position=15+i,start=stamp,serial=20+j,before=before,name=name,value=value)
        cycle['actions'].append(action)
        w.issue(15+i,name,args)
        w.locked = False
        try:
            if verb is None:
                s.first.cut.Trial.move(self,np.asarray(value),i!=3)
            else:
                s.first.cut.Trial.scissors(self,verb==.5)
        finally:
            w.locked = True
            w.ticket = None
            action.update(after=s.arms(w),steps=len(self.raw),end=w.sim.getSimulationTime())
        check(self.state_at(start+duration,16+i,20+j,at.ecm)==action['after']
              and (verb is None or np.array_equal(before['psm2']['q'],p.q())),'unverified stroke command')
        self.sample('visual_step_3_'+str(i),True)

    def after_image(self,reader,at,obstacle,i):
        w,p,d = self.w,self.port,self.data
        cycle = d['camera_stroke']
        key = NAMES[i]
        pos,serial,tick = (18,19,23,23)[i],25+i,STEPS[i]
        before = self.state_at(tick,pos,serial-1,at.ecm)
        stamp = w.sim.getSimulationTime()
        check(key not in d and key not in self.open_images and before==cycle['actions'][-1]['after']
              and len(cycle['hold'])==i and w.receiver.stamp<stamp,'invalid image request')
        if obstacle is not None:
            check(obstacle.serial==7+i and obstacle.properties()==d['field']['obstacle']['properties'],
                  'changed optical disturbance')
            obstacle.serial += 1
            if obstacle.condition.scenario=='occlusion_moving':
                obstacle.offset(8+i)
            point = obstacle.positions[-1]
            actual = w.sim.getObjectPosition(obstacle.obstacle,-1)
            check(np.allclose(point['position'],actual,atol=1.e-7,rtol=0.),'unbound obstruction')
            cycle['positions'].append(dict(point,serial=8+i,stamp=stamp))
        with ThreadPoolExecutor(max_workers=1) as pool:
            draw = s.first.host.Draw(pool,self.park_rng,'work')
            raw,shutter = w.receiver.capture(w.cam,stamp,'work')
            copied,z,valid,pending = s.first.host.convert(pool,raw,draw)
            rgb,digest = pending.result()
            work = s.first.host.packet.packet('work',(rgb,z,valid))
            check(copied.result()[0] is rgb and digest==camera.optics.fingerprint(work)
                  and all(not x.flags.writeable for x in work),'invalid resident image')
        window = key+'_work'
        self.open_images[window] = work
        d[window] = dict(stamp=stamp,steps=tick,digest=digest,shutter=shutter,lens=w.receiver.session)
        surface = w.receiver.targets['wide']
        arrays,receipt = RENDER(w.sim,surface,at.sensor,old.NATIVE,[d['seed'],STREAM,8+i])
        self.open_images[key] = arrays
        row = d[key] = dict(steps=tick,stamp=stamp,shutter=shutter,q=p.q().tolist(),jaws=p.grip().tolist(),
                             digest=receipt['digest'],work_digest=digest,epoch=at.epoch,native=receipt,consumed=False)
        far = d['recheck']['rows'][KEYS[-1]]
        optics(receipt,row,8+i,far)
        reader.reset()
        image = cycle['images'][key] = eyes.capture(reader,arrays)
        previous = ('second_open',NAMES[0],'second_park',NAMES[2])[i]
        _,current,event = support.read(self.ask_hold,self.reference,self.history.frames[previous],work,True)
        self.history.frames[key] = current
        cycle['hold'][key] = event
        ref = d['hold']['arrival']
        check(event['ids']==[ref['ids'][0],support.source.sensor.optics.fingerprint(current)]
              and all(event['reply'][k]==ref['reply'][k] for k in ('facts','points','measurement'))
              and row['digest']==image['result']['digest'] and self.state_at(tick,pos,serial,at.ecm)==before
              and stamp==w.sim.getSimulationTime(),'unbound support or shutter')
        try:
            check(event['timing']['functional'],'support refused at '+key)
            row['decision'] = inspect(row,image,cycle['proof'],i,far,s.first.reach.constants()[0])
            row['consumed'] = True
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            row['reason'] = str(exc)
        print('stroke image',key,row['consumed'],row.get('reason'),flush=True)
        self.sample('visual_'+key,True)
        if i<2:
            check(row['consumed'],row.get('reason','unverified open view'))

    def third(self,at,obstacle,reader):
        w,d = self.w,self.data
        placed,rec = d['placement'],d['approach']
        before = self.held(388,at.ecm)
        check(w.position==17 and w.receiver.sequence==24 and w.receiver.stamp==w.sim.getSimulationTime()
              and before==placed['action']['after'] and len(rec['trace'])==32
              and all(placed['rows'][k]['consumed'] for k in STAGE)
              and not d.get('camera_stroke'),'unbound staged jaw')
        token = reserve(self.open_interlock.veto,placed,d['recheck']['rows'][KEYS[-1]],s.first.reach.constants()[0])
        rec.update(complete=True,steps=388)
        placed.update(complete=True,steps=388)
        self.log_transfer = False
        self.monitoring_bite = True
        cycle = d['camera_stroke'] = dict(approach=rec['choice']['selected'],reserve=token,
            proof=placed['staged']['proof'],actions=[],trace=[],positions=[],hold={},images={},complete=False)
        for i in range(2,8):
            self.command_after_stage(i,at)
            if i in (2,3):
                self.after_image(reader,at,obstacle,i-2)
        check(w.position==23 and self.port.closed() and self.port.closures==3
              and np.allclose(self.port.q(),cycle['approach']['start_q'],atol=1.e-6,rtol=0.),
              'not back at second park')
        self.after_image(reader,at,obstacle,2)
        w.steps(1)
        self.after_image(reader,at,obstacle,3)
        accepted = all(d[k]['consumed'] for k in NAMES)
        before = self.state_at(460,23,28,at.ecm)
        self.open_interlock.veto.phase = 'stopped'
        if at.ecm!=HOME:
            stamp = w.sim.getSimulationTime()
            w.return_closed(stamp)
            check(self.state_at(461,23,28,HOME)==before,'arm moved during camera return')
            cycle['restore'] = dict(start=stamp,end=w.sim.getSimulationTime(),target=list(HOME),from_ecm=list(at.ecm))
        s.at(w.camera(),self.batch['station'])
        self.sample('visual_camera_bite_end',True)
        cycle.update(confirmed=accepted,steps=len(self.raw),complete=True)
        self.monitoring_bite = False
        print('third observation pair',accepted,flush=True)

    def approach(self,worker,at,obstacle):
        w,d = self.w,self.data
        rec = d['approach']
        stage = d['placement'] = dict(action=None,images={},rows={},positions=[],hold={},witnesses=[],
                                       complete=False,open_authority=False,staged=None)
        with full_wall.channel(*s.first.archive.constants()) as wall:
            self.advance(at)
            self.phase('closed_arrival_review')
            for i,key in enumerate(TAGS):
                if i:
                    w.steps(1)
                super().acquire_near(worker,at,obstacle,i)
                wall.reset()
                photo = stage['images'][key] = eyes.capture(wall,self.open_images[key+'_native'])
                check(photo['result']['digest']==rec['rows'][key]['digest'],'unbound wall')
                self.witness(at,i)
            origin = self.batch['station']
            uncut = d['observations']['settled']
            ref = axis.direction.adjustment.reference.reference(uncut,origin)
            far = d['recheck']['rows'][KEYS[-1]]
            constants = s.first.reach.constants()
            rec['near'] = near(rec['choice']['selected'],rec['images'],rec['rows'],far,ref,
                               *constants,self.batch['binding']['settings'])
            rec['supported'] = all(e['timing']['functional'] for e in rec['hold'].values())
            windows = {k:self.open_images[k+'_window'] for k in TAGS}
            stage['reverse'] = control.reverse(rec['rows'],*rec['hold'].values(),windows,self.ask_hold,self.reference)
            decision = stage['decision'] = factory(d,self.batch)
            print('placement review',decision['reason'],decision['supported'],flush=True)
            if decision['reason'] is None:
                self.adjust(at)
                self.phase('closed_placement_review')
                for i in (2,3):
                    if i==3:
                        w.steps(1)
                    self.acquire_near(wall,at,obstacle,i)
                    self.witness(at,i)
                stage['staged'] = staged(uncut,origin,far,adapt(rec,stage),stage,constants)
                print('staged review',stage['staged']['reason'],flush=True)
                if stage['staged']['reason'] is None:
                    self.sample('visual_approach_end',True)
                    self.third(at,obstacle,wall)
                    return
        step_number = 388 if decision['issued'] else 372
        before = self.held(step_number,at.ecm)
        self.open_interlock.veto.phase = 'stopped'
        if at.ecm!=HOME:
            stamp = w.sim.getSimulationTime()
            w.finish(stamp)
            check(self.held(step_number+1,HOME)==before,'unexpected motion on return')
            rec['restore'] = dict(start=stamp,end=w.sim.getSimulationTime(),target=list(HOME),from_ecm=list(at.ecm))
        s.at(w.camera(),self.batch['station'])
        self.sample('visual_approach_end',True)
        rec.update(complete=True,steps=len(self.raw))
        stage.update(complete=True,steps=len(self.raw))
        self.log_transfer = False
