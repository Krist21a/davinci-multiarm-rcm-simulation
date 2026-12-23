"""One fresh, bounded, closed tip approach at the measured camera angle. Never open the jaw."""
from unittest.mock import patch

import numpy as np

import phase4_field_native as isolated
import phase4_park_direction as axis
import phase4_occluded_support as support
from phase4_field_recheck import (step,camera,paired,s,check,fixture,scene,conditions,HOME,OFFSET,
                                  KEYS,eyes,path,resume,propose)

TAGS = ('approach_a','approach_b')
NATIVE = paired.sensor.NATIVE
NOISE = 354
RENDER = paired.sensor.render


def render(sim,h,head,view,entropy):
    # Preserve the wide and window streams. Only native depth receives a new draw.
    check(entropy[1]==353 and entropy[2] in range(4),'unexpected shutter')
    seed = [entropy[0],NOISE,entropy[2]] if view==NATIVE else entropy
    return RENDER(sim,h,head,view,seed)


def select(probe,anchor,uncut,station,model,limits):
    decision = probe['decision']
    check(probe['complete'] and not probe['authority'] and list(probe['rows'])==list(probe['items'])
          and list(probe['items'])==list(KEYS[:len(probe['items'])]) and 1<=len(probe['items'])<=2,
          'missing stationary review')
    if decision['plan'] is None:
        check(decision['reason'],'unexplained stop')
        return dict(reason=decision['reason'],selected=None,candidates={})
    items,rows = probe['items'],probe['rows']
    check(propose(items,rows,anchor,model,limits)==decision,'different remote proposal')
    base = decision['plan']
    ref = axis.direction.adjustment.reference.reference(uncut,station)
    frames = [items[k]['capture'] for k in KEYS]
    samples = [rows[k] for k in KEYS]
    check(base['steps']==probe['end']==356 and base['serial']==3
          and base['sensor']==ref['sensor'] and all(r['shutter']['role']=='stationary_native'
          and r['stamp']==r['shutter']['stamp'] and r['steps']==355+i
          and r['consumed'] and r['shutter']['stamp']>anchor['stamp'] for i,r in enumerate(samples))
          and ref['stamp']<anchor['stamp'],'expired remote evidence')
    variants = {k:axis.candidate(frames,samples,samples[-1],ref,model,limits,base,k) for k in axis.MODES}
    current = variants['anchored']
    if not current['eligible']:
        return dict(reason=current['reason'],selected=None,candidates=variants)
    check(variants['latest']['goal']==base['goal_q'] and current['target']==variants['latest']['target']
          and 0.<current['travel_mm']<13. and current['min_clearance_mm']>=.40,'unverified trajectory')
    selected = dict(base,goal_q=current['goal'],travel_mm=current['travel_mm'],
                    min_clearance_mm=current['min_clearance_mm'],reference=ref['digest'])
    return dict(reason=None,selected=selected,candidates=variants)


def pose_tag(tag,row,serial,far):
    """Verify a real native child observation, with no fictitious parked shutter at arrival."""
    h = tag['initial']
    check(h==tag['final']==dict(tag['during'],lens=h['lens']) and tag['stream']==1936
          and tag['entropy'][1:]==[NOISE,serial] and not tag['stopped']
          and paired.sensor.matches(h['lens'],paired.sensor.REVIEW)
          and paired.sensor.matches(tag['during']['lens'],(*NATIVE[:2],np.deg2rad(NATIVE[2])))
          and h['stamp']==row['stamp'] and h['head']==row['shutter']['sensor']==far['shutter']['sensor']
          and h['target']==row['shutter']['surface']==far['shutter']['surface']
          and tag['digest']==row['digest'] and tag['tick']==row['steps']
          and row['shutter']['stamp']==row['stamp'] and row['shutter']['serial']==serial
          and row['shutter']['role']=='closed_arrival' and row['shutter']['epoch']==far['shutter']['epoch']
          and abs(h['near']-.002)<1.e-7 and abs(h['far']-.3)<1.e-7,'invalid near camera')
    measured = np.asarray(h['pose']).reshape(3,4)
    check(np.allclose(measured,np.column_stack((far['cam_R'],far['cam_t'])),rtol=0.,atol=1.e-7),
          'camera changed after direction measurement')


def near(approach,images,rows,station,reference,model,limits,protocol,settings):
    check(approach['reference']==reference['digest'] and list(images)==list(rows)==list(TAGS),
          'missing close evidence')
    frames = [images[k] for k in TAGS]
    samples = [rows[k] for k in TAGS]
    try:
        result = path.near(approach,frames,samples,station,model,limits,protocol,settings,reference)
        return dict(reason=None,plan=result)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        return dict(reason=str(exc),plan=None)


class World(step.World):
    transfer = None

    def call(self,name,*args):
        if self.transfer is not None and name in ('setToolPose','setRCMTarget','setGrip','setToolTarget','homeRCM'):
            check(self.position==15 and not self.locked and name=='setToolPose'
                  and self.transfer==(name,args,self.sim.getSimulationTime()) and self.ticket is not None,
                  'only one closed approach allowed')
        return super().call(name,*args)

    def restore_after(self,at):
        check(self.position==16 and self.locked and self.transfer is None and self.ticket is None
              and self.used and self.epoch==1 and self.expected!=HOME and self.expected[2]==HOME[2]
              and self.spent and self.bitten and self.advanced and self.truth.strict and not self.markers
              and self.active is self.permit is self.authorizer is self.armed_verb is self.authorization is None
              and self.next_permit is self.adjustment is self.camera_ticket is None
              and self.receiver.count==6 and self.receiver.sequence==20 and not self.receiver.failed
              and self.sim.getSimulationTime()==at and tuple(self.target_of(self.view))==self.expected,
              'unbound camera restoration')
        args = (self.index[self.view],*HOME)
        check(s.sync.monitor.Synchronous.call(self,'setRCMTarget',*args) is True
              and tuple(self.target_of(self.view))==HOME,'accepted camera return required')
        self.expected = HOME
        self.epoch += 1
        self.steps(1)


class Trial(isolated.Trial):
    field_state = resume.Trial.field_state
    log_transfer = False

    def watch(self):
        super().watch()
        if self.log_transfer:
            w,p = self.w,self.port
            check(p.closed() and p.closures==2 and w.position==16 and w.ticket is None
                  and w.receiver.count==6 and w.receiver.sequence==20 and w.truth.strict and not w.markers,
                  'unexpected transition during transfer')
            self.data['approach']['trace'].append(dict(step=len(self.raw),stamp=w.sim.getSimulationTime(),
                  q=p.q().tolist(),jaws=p.grip().tolist(),ecm=list(w.target_of(w.view))))

    def handoff(self,data):
        super().handoff(data)
        check(data['approach']['complete'] and self.w.locked and self.w.expected==HOME
              and self.open_interlock.veto.phase=='stopped','unfinished camera visit')
        data['state'] = 'CLOSED_APPROACH_REVIEWED'

    def challenge(self):
        with patch.object(paired.sensor,'render',render):
            try:
                super().challenge()
            finally:
                self.open_interlock.veto.phase = 'stopped'

    def held(self,step_number,ecm):
        w,p,d = self.w,self.port,self.data
        a = s.arms(w)
        check(w.position==16 and w.locked and w.ticket is w.transfer is None and self.log_transfer
              and p.safe() and p.closed() and p.closures==2 and w.on_step==self.watch
              and w.cam==d['third']['sensor'] and w.far==.30 and not w.markers and w.truth.strict
              and not w.receiver.failed and w.receiver.count==6 and w.receiver.sequence==20
              and len(self.raw)==step_number and tuple(w.target_of(w.view))==w.expected==ecm
              and abs(w.sim.getSimulationTime()-d['third']['stamp']-.05*(step_number-353))<1.e-7
              and all(a[arm]==d['third']['guards'][-1]['arms'][arm] for arm in s.first.cut.SIDES)
              and np.allclose(p.q(),d['approach']['choice']['selected']['goal_q'],atol=1.e-6,rtol=0.)
              and np.allclose(p.grip(),0.,rtol=0.,atol=1.e-6),'unconfirmed closed arrival')
        s.live.first_review.grade.static(self.r['plain'],w.audit_plain())
        return a

    def advance(self,at):
        w,p,d = self.w,self.port,self.data
        group = d['approach']
        veto = self.open_interlock.veto
        decision = group['choice']
        plan = decision['selected']
        row = d['recheck']['rows'][KEYS[-1]]
        before = s.arms(w)
        check(plan and plan['stamp']==at.stamp==row['stamp'] and at.tick==plan['steps']==356
              and at==self.field_state() and w.position==15 and not self.log_transfer and w.transfer is None
              and before==d['third']['guards'][-1]['arms'] and veto.phase=='advance'
              and veto.last.closures==2 and veto.last.prefix==5 and veto.last.status=='BELOW_CERT'
              and w.receiver.sequence==20 and w.receiver.count==6 and p.closed() and p.safe()
              and np.array_equal(p.q(),plan['start_q']) and np.array_equal(p.grip(),row['jaws'])
              and all(x['timing']['functional'] for x in d['hold'].values())
              and [d[k+'_native']['digest'] for k in KEYS]==plan['digests']
              and group['action'] is None,'stale optical authority')
        model,limits = s.first.reach.constants()[:2]
        check(np.allclose(limits,p.limits(),atol=1.e-7,rtol=0.) and
              select(d['recheck'],d['third'],d['observations']['settled'],self.batch['station'],model,limits)
              ==decision and self.field_state()==at,'unbound or changed proposed path')
        s.live.first_review.grade.static(self.r['plain'],w.audit_plain())
        self.phase('closed_after_camera')
        value = plan['goal_q']
        args = (w.index[w.cutter],*map(float,value))
        act = group['action'] = dict(position=15,start=at.stamp,before=before,value=value,
                                     name='setToolPose',serial=20,digests=plan['digests'],issued=False)
        w.issue(15,'setToolPose',args)
        w.transfer = ('setToolPose',args,at.stamp)
        w.locked = False
        self.log_transfer = True
        try:
            s.first.cut.Trial.move(self,np.asarray(value),True)
            act['issued'] = True
        finally:
            w.locked = True
            w.ticket = w.transfer = None
            act.update(steps=len(self.raw),end=w.sim.getSimulationTime(),after=s.arms(w))
        check(self.held(371,at.ecm)==act['after'] and len(group['trace'])==15,'wrong end of approach')
        self.sample('visual_closed_arrival',True)

    def acquire_near(self,worker,at,obstacle,i):
        w,p,d = self.w,self.port,self.data
        rec = d['approach']
        key = TAGS[i]
        serial,tick = 4+i,371+i
        state = self.held(tick,at.ecm)
        stamp = w.sim.getSimulationTime()
        if obstacle is not None:
            check(obstacle.serial==serial-1 and obstacle.stationary(),'wrong obstacle sequence')
            obstacle.serial += 1
            if obstacle.condition.scenario=='occlusion_moving':
                obstacle.offset(serial)
            position = obstacle.positions[-1]
            actual = w.sim.getObjectPosition(obstacle.obstacle,-1)
            check(np.allclose(position['position'],actual,atol=1.e-7,rtol=0.),'wrong obstacle position')
            rec['positions'].append(dict(position,serial=serial,stamp=stamp))
        h = w.receiver.targets['wide']
        # Keep a real wide depth witness at the new tool pose. This is not a parked shutter.
        sim = w.sim
        proof = paired.sensor.witness(sim,h,at.sensor)
        lens = {}
        with step.base.full(sim,h,lens),step.base.format_wide():
            rendered = sim.handleVisionSensor(h)
            count = rendered[0] if isinstance(rendered,(tuple,list)) else rendered
            rgb,size = sim.getVisionSensorImg(h)
            depth,shape = sim.getVisionSensorDepth(h,1)
            check(count>=0 and tuple(size)==tuple(shape)==camera.SIZE,'bad wide depth image')
            entropy = [d['seed'],NOISE,serial]
            rng = np.random.default_rng(np.random.SeedSequence(entropy,spawn_key=(70,)))
            raw = camera.packet.sensor_arrays('wide',bytes(rgb),bytes(depth),rng)
            wide = camera.packet.packet('wide',raw)
        check(proof==paired.sensor.witness(sim,h,at.sensor) and lens['restored']
              and key not in d and key not in self.open_images,'changed camera at closed target')
        self.open_images[key] = wide
        d[key] = dict(stamp=stamp,tick=tick,entropy=entropy,serial=serial,proof=proof,lens=lens,
                      digest=camera.optics.fingerprint(wide))
        for kind,view in paired.VIEWS:
            name = key+'_'+kind
            check(name not in d and name not in self.open_images,'duplicate arrival')
            arrays,tag = RENDER(sim,h,at.sensor,view,entropy)
            check(tag['initial']==proof and self.held(tick,at.ecm)==state,'drift at near capture')
            d[name] = dict(tag,tick=tick,key=key,wide=d[key]['digest'])
            self.open_images[name] = arrays
        tag = d[key+'_native']
        worker.reset()
        shot = rec['images'][key] = eyes.capture(worker,self.open_images[key+'_native'])
        m = shot['result']
        check(m['digest']==tag['digest'],'unbound close view')
        shutter = dict(sensor=at.sensor,surface=h,serial=serial,stamp=stamp,epoch=at.epoch,role='closed_arrival')
        row = rec['rows'][key] = dict(shutter=shutter,steps=tick,stamp=stamp,q=p.q().tolist(),
                  jaws=p.grip().tolist(),digest=m['digest'],consumed=m['bound'])
        pose_tag(tag,row,serial,d['recheck']['rows'][KEYS[-1]])
        prev = self.history.frames['staged_confirm' if i==0 else TAGS[0]]
        _,current,event = support.read(self.ask_hold,self.reference,prev,self.open_images[key+'_window'],True)
        self.history.frames[key] = current
        rec['hold'][key] = event
        ref = d['hold']['arrival']
        check(event['ids']==[ref['ids'][0],support.source.sensor.optics.fingerprint(current)]
              and all(event['reply'][k]==ref['reply'][k] for k in ('facts','points','measurement'))
              and self.held(tick,at.ecm)==state and w.sim.getSimulationTime()==stamp,'unbound support')
        self.sample('visual_'+key,True)
        print('near image',key,m['bound'],(m['chart'] or {}).get('state'),event['timing']['functional'],flush=True)

    def approach(self,worker,at,obstacle):
        w,d = self.w,self.data
        rec = d['approach']
        self.advance(at)
        self.phase('closed_arrival_review')
        self.acquire_near(worker,at,obstacle,0)
        w.steps(1)
        self.acquire_near(worker,at,obstacle,1)
        check(len(set(rec['choice']['selected']['digests']+[r['digest'] for r in rec['rows'].values()]))==4,
              'stale near view')
        ref = axis.direction.adjustment.reference.reference(d['observations']['settled'],self.batch['station'])
        rec['near'] = near(rec['choice']['selected'],rec['images'],rec['rows'],d['recheck']['rows'][KEYS[-1]],
                           ref,*s.first.reach.constants(),self.batch['binding']['settings'])
        rec['supported'] = all(v['timing']['functional'] for v in rec['hold'].values())
        print('near review',rec['near']['reason'],rec['supported'],flush=True)
        before = self.held(372,at.ecm)
        self.open_interlock.veto.phase = 'stopped'
        if at.ecm!=HOME:
            stamp = w.sim.getSimulationTime()
            w.restore_after(stamp)
            check(self.held(373,HOME)==before,'arm motion during camera restoration')
            rec['restore'] = dict(start=stamp,end=w.sim.getSimulationTime(),target=list(HOME),from_ecm=list(at.ecm))
        s.at(w.camera(),self.batch['station'])
        self.sample('visual_approach_end',True)
        rec.update(complete=True,steps=len(self.raw))
        self.log_transfer = False

    def observe_field(self,worker):
        w,d = self.w,self.data
        point = fixture.checkpoint(d)
        check(self.ensure(2,0,0,0)==d['third']['guards'][-1]['arms']
              and self.open_interlock.veto.phase=='advance','changed checkpoint')
        w.locked = True
        self.phase('field_rehearsal')
        rec = d['field'] = dict(checkpoint=point,frames=[],moves=[],positions=[],measurements=[],complete=False)
        eye = camera.Wide(w.sim,w.receiver.targets['wide'],self.field_state,d['seed'])
        self.see(eye,'field_reference',0)
        condition = conditions(self.batch)[w.args.challenge]
        obstacle = None

        def change(kind,goal,at):
            before = self.field_state()
            check(before==at,'stale command')
            if kind=='optical':
                check(rec['frames']==['field_reference','field_1'] and len(rec['measurements'])==2
                      and rec['measurements'][1]['digest']==d['field_1']['digest']
                      and tuple(rec['decision']['target'])==goal,'unbound camera command')
            record = dict(kind=kind,start=before.tick,before=list(before.ecm),target=list(goal),accepted=False)
            rec['moves'].append(record)
            w.change(goal,before,kind)
            after = self.field_state()
            check(after.epoch==before.epoch+1 and after.tick==before.tick+1 and after.ecm==goal,
                  'unverified camera arrival')
            record.update(end=after.tick,after=list(after.ecm),accepted=True)

        if condition.scenario.startswith('occlusion_'):
            obstacle = scene.Obstacle(self,condition,self.field_state)
            rec['obstacle'] = obstacle.install()
        elif condition.scenario=='view_bias':
            change('offset',OFFSET,self.field_state())
        w.steps(1)
        if obstacle:
            rec['positions'].append(obstacle.before_work())
        at = self.see(eye,'field_1',1)
        request = rec['decision']
        if request['status']=='REQUEST':
            change('optical',tuple(request['target']),at)
        else:
            check(request==dict(status='STATIONARY'),'wrong optical decision')
            w.steps(1)
        if obstacle:
            rec['positions'].append(obstacle.before_work())
        at = self.see(eye,'field_2',2)
        at = self.recheck(eye,worker,at,obstacle)
        check(not eye.failed and len(eye.seen)==2+len(d['recheck']['rows']) and at==self.field_state(),
              'incomplete optical handoff')
        choice = select(d['recheck'],d['third'],d['observations']['settled'],self.batch['station'],
                        *s.first.reach.constants()[:2])
        out = d['approach'] = dict(choice=choice,action=None,trace=[],images={},rows={},hold={},
                                    positions=[],complete=False,open_authority=False)
        print('anchored direction',choice['reason'],flush=True)
        if choice['selected'] is None:
            if at.ecm!=HOME:
                change('restore',HOME,at)
            final = self.field_state()
            check(final.ecm==HOME and final.tick<=357,'missed parked restoration')
            self.sample('visual_field',True)
            rec.update(complete=True,steps=final.tick)
            out.update(complete=True,steps=final.tick)
            return
        self.sample('visual_field',True)
        rec.update(complete=True,steps=at.tick)
        self.approach(worker,at,obstacle)
