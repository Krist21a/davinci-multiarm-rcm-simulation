"""Bounded closed adjustment at the observed camera pose with fresh, numbered WORK shutters."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

import phase4_field_approach as old
import phase4_field_placement as control
import phase4_field_wall as full_wall
import phase4_wall_live as direction
from phase4_field_approach import (check,camera,s,HOME,NOISE,KEYS,TAGS,axis,support,eyes,paired,step,
                                   RENDER,path,pose_tag,near)

STAGE = ('placed_a','placed_b')
SHOTS = TAGS+STAGE
TIMES = (371,372,387,388)
WITNESSES = tuple(k+'_work' for k in SHOTS)


def decision(far,uncut,original,record,frames,reverse,constants,settings):
    """No authority from wall geometry alone. Every previous support alarm is retained."""
    plan = record['choice']['selected']
    rows = record['rows']
    hold = record['hold']
    check(list(frames)==list(hold)==list(rows)==list(TAGS) and plan is not None and
          list(far)==list(KEYS) and plan['steps']==356 and rows[TAGS[0]]['steps']==371
          and rows[TAGS[1]]['steps']==372 and not record['open_authority'],'changed arrival')
    a,b = hold.values()
    required = support.missing(a) and b['timing']['functional']
    check((reverse is not None)==required,'unexpected delayed reading')
    if required:
        check(reverse['ids']==a['ids'] and reverse['adjacent']['ids']==[b['ids'][1],a['ids'][1]]
              and reverse['initial_reply']==a['initial_reply'],'changed delayed evidence')
    supported = all(e['timing']['functional'] and
                    e['reply']['current']['measurement']['action']=='in_band' for e in (reverse or a,b))
    try:
        result = control.solve(plan,uncut,original,far,frames,rows,constants,settings)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        return dict(reason=str(exc),supported=supported,candidate=None,issued=False)
    return dict(reason=None if supported else 'support not confirmed',supported=supported,
                candidate=result,issued=False)


def staged(uncut,original,far,record,stage,constants):
    """Use the original V16 four-image check, with the intact frame in its own camera pose."""
    plan = record['choice']['selected']
    candidate = stage['decision']['candidate']
    keys = control.placement.tags(2)[:4]
    rows = dict(record['rows'],**stage['rows'])
    images = stage['images']
    check(list(images)==list(rows)==list(SHOTS) and list(stage['hold'])==list(STAGE)
          and candidate and stage['decision']['issued'] and stage['decision']['supported']
          and all(v['digest']==images[k]['result']['digest'] and v['steps']==t
                  and v['shutter']['epoch']==far['shutter']['epoch'] for (k,v),t in zip(rows.items(),TIMES,strict=True)),
          'missing staged exposure')
    ref = axis.direction.adjustment.reference
    anchor = ref.reference(uncut,original)
    check(anchor['digest']==plan['reference'],'wrong original camera')
    def fixed(row,pose):
        check(row is uncut and pose is far,'unbound optical reference')
        return anchor
    d = dict(zip(keys,rows.values(),strict=True))
    d.update(observations=dict(settled=uncut),cycles={'2':dict(
        approach=plan,near=candidate,images=dict(zip(keys,images.values(),strict=True)))})
    try:
        with patch.object(ref,'reference',fixed),control.placement.development():
            proof = direction.prepare(d,2,far,*constants[:2])
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        return dict(proof=None,reason=str(exc))
    ok = all(e['timing']['functional'] for e in stage['hold'].values())
    return dict(proof=proof,reason=None if ok else 'staged support not confirmed')


class World(old.World):
    adjustment_ticket = None

    def call(self,name,*args):
        if self.adjustment_ticket is not None and name in ('setToolPose','setGrip','setToolTarget','homeRCM','setRCMTarget'):
            check(name=='setToolPose' and self.position==16 and not self.locked and self.ticket is not None
                  and self.transfer is None and self.receiver.sequence==22 and self.receiver.count==6
                  and self.adjustment_ticket==(name,args,self.sim.getSimulationTime()),
                  'unauthorized placement')
            self.adjustment_ticket = None
        return super().call(name,*args)

    def finish(self,stamp):
        check(self.position in (16,17) and self.locked and self.ticket is self.transfer is self.adjustment_ticket is None
              and self.used and self.epoch==1 and self.expected!=HOME and self.expected[2]==HOME[2]
              and self.spent and self.bitten and self.advanced and self.truth.strict and not self.markers
              and self.active is self.permit is self.authorizer is self.armed_verb is self.authorization is None
              and self.next_permit is self.adjustment is self.camera_ticket is None
              and self.receiver.count==6 and self.receiver.sequence==22+2*(self.position-16)
              and not self.receiver.failed and self.receiver.stamp==stamp==self.sim.getSimulationTime()
              and tuple(self.target_of(self.view))==self.expected,'unbound return after WORK')
        args = (self.index[self.view],*HOME)
        check(s.sync.monitor.Synchronous.call(self,'setRCMTarget',*args) is True
              and tuple(self.target_of(self.view))==HOME,'camera refused')
        self.expected = HOME
        self.epoch += 1
        self.steps(1)


class Trial(old.Trial):
    def handoff(self,data):
        super().handoff(data)
        check(data.get('placement',{}).get('complete',False)==bool(data['approach']['choice']['selected']),
              'incomplete staged review')
        data['state'] = 'CLOSED_PLACEMENT_REVIEWED'

    def watch(self):
        old.isolated.Trial.watch(self)
        if self.log_transfer:
            w,p = self.w,self.port
            check(p.closed() and p.closures==2 and w.position in (16,17) and w.ticket is w.adjustment_ticket is None
                  and w.receiver.count==6 and w.receiver.sequence==20+len(self.data['placement']['witnesses'])
                  and w.truth.strict and not w.markers,
                  'unexpected transition during transfer')
            self.data['approach']['trace'].append(dict(step=len(self.raw),stamp=w.sim.getSimulationTime(),
                  q=p.q().tolist(),jaws=p.grip().tolist(),ecm=list(w.target_of(w.view)),serial=w.receiver.sequence))

    def held(self,step_number,ecm):
        w,p,d = self.w,self.port,self.data
        a = s.arms(w)
        stage = d['placement']
        target = (d['approach']['choice']['selected']['goal_q'] if w.position==16
                  else stage['decision']['candidate']['goal_q'])
        check(w.position in (16,17) and w.locked and w.ticket is w.transfer is w.adjustment_ticket is None and self.log_transfer
              and p.safe() and p.closed() and p.closures==2 and w.on_step==self.watch
              and w.cam==d['third']['sensor'] and w.far==.30 and not w.markers and w.truth.strict
              and not w.receiver.failed and w.receiver.count==6 and w.receiver.sequence==20+len(stage['witnesses'])
              and len(self.raw)==step_number and tuple(w.target_of(w.view))==w.expected==ecm
              and abs(w.sim.getSimulationTime()-d['third']['stamp']-.05*(step_number-353))<1.e-7
              and all(a[arm]==d['third']['guards'][-1]['arms'][arm] for arm in s.first.cut.SIDES)
              and np.allclose(p.q(),target,atol=1.e-6,rtol=0.)
              and np.allclose(p.grip(),0.,rtol=0.,atol=1.e-6),'unconfirmed closed arrival')
        s.live.first_review.grade.static(self.r['plain'],w.audit_plain())
        return a

    def acquire_near(self,worker,at,obstacle,i):
        w,p,d = self.w,self.port,self.data
        rec = d['placement']
        check(i in (2,3),'not an adjustment receipt')
        key = SHOTS[i]
        serial,tick = 4+i,TIMES[i]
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
        prev = self.history.frames[SHOTS[i-1]]
        _,current,event = support.read(self.ask_hold,self.reference,prev,self.open_images[key+'_window'],True)
        self.history.frames[key] = current
        rec['hold'][key] = event
        ref = d['hold']['arrival']
        check(event['ids']==[ref['ids'][0],support.source.sensor.optics.fingerprint(current)]
              and all(event['reply'][k]==ref['reply'][k] for k in ('facts','points','measurement'))
              and self.held(tick,at.ecm)==state and w.sim.getSimulationTime()==stamp,'unbound support')
        self.sample('visual_'+key,True)
        print('staged image',key,m['bound'],(m['chart'] or {}).get('state'),event['timing']['functional'],flush=True)

    def witness(self,at,i):
        w,p,d = self.w,self.port,self.data
        tag,key = WITNESSES[i],SHOTS[i]
        rec = d['placement']
        state = self.held(TIMES[i],at.ecm)
        stamp = w.sim.getSimulationTime()
        check(w.receiver.sequence==20+i and list(rec['witnesses'])==list(WITNESSES[:i])
              and tag not in d and stamp==d[key]['stamp'] and w.receiver.stamp<stamp,
              'duplicate WORK exposure')
        with ThreadPoolExecutor(max_workers=1) as pool:
            draw = s.first.host.Draw(pool,self.park_rng,'work')
            raw,shutter = w.receiver.capture(w.cam,stamp,'work')
            a,z,valid,pending = s.first.host.convert(pool,raw,draw)
            rgb,signature = pending.result()
            arrays = s.first.host.packet.packet('work',(rgb,z,valid))
            check(a.result()[0] is rgb and all(not v.flags.writeable for v in arrays)
                  and signature==camera.optics.fingerprint(arrays),'invalid resident WORK')
        self.open_images[tag] = arrays
        d[tag] = dict(stamp=stamp,q=p.q().tolist(),jaws=p.grip().tolist(),steps=TIMES[i],shutter=shutter,
                      digest=signature,lens=w.receiver.session,paired=d[key+'_window']['digest'])
        rec['witnesses'].append(tag)
        check(shutter['serial']==21+i and w.receiver.sequence==21+i and w.receiver.stamp==stamp
              and d[tag]['paired']!=signature and self.held(TIMES[i],at.ecm)==state,
              'unverified measured shutter')

    def adjust(self,at):
        w,p,d = self.w,self.port,self.data
        rec = d['placement']
        before = self.held(372,at.ecm)
        decision = rec['decision']
        plan = decision['candidate']
        veto = self.open_interlock.veto
        row = d['approach']['rows'][TAGS[-1]]
        stamp = w.sim.getSimulationTime()
        check(w.position==16 and w.receiver.sequence==22 and w.receiver.stamp==stamp==row['stamp']
              and decision['reason'] is None and decision['supported'] and not decision['issued']
              and veto.phase=='advance' and veto.last.status=='BELOW_CERT' and veto.last.closures==2
              and veto.last.prefix==5 and not d['approach']['open_authority'] and rec['action'] is None
              and plan['digests']==[d[k+'_native']['digest'] for k in TAGS]
              and np.array_equal(p.q(),row['q']) and np.array_equal(p.grip(),row['jaws'])
              and before==d['approach']['action']['after'] and factory(d,self.batch)==decision,
              'unbound placement decision')
        self.phase('closed_camera_placement')
        value = plan['goal_q']
        args = (w.index[w.cutter],*map(float,value))
        act = rec['action'] = dict(position=16,start=stamp,before=before,value=value,name='setToolPose',
                                   serial=22,digests=plan['digests'],issued=False)
        w.issue(16,'setToolPose',args)
        w.adjustment_ticket = ('setToolPose',args,stamp)
        w.locked = False
        try:
            s.first.cut.Trial.move(self,np.asarray(value),True)
            act['issued'] = decision['issued'] = True
        finally:
            w.locked = True
            w.ticket = w.adjustment_ticket = None
            act.update(steps=len(self.raw),end=w.sim.getSimulationTime(),after=s.arms(w))
        check(self.held(387,at.ecm)==act['after'] and len(d['approach']['trace'])==31,
              'invalid placement duration')
        self.sample('visual_closed_placement',True)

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


def adapt(rec,stage):
    rows = {k:dict(rec['rows'][k],consumed=stage['images'][k]['result']['bound']) for k in TAGS}
    check(all(rows[k]['digest']==stage['images'][k]['result']['digest'] for k in TAGS),'wrong image')
    return dict(rec,rows=rows)


def factory(d,batch):
    stage = d['placement']
    rec = adapt(d['approach'],stage)
    return decision(d['recheck']['rows'],d['observations']['settled'],batch['station'],rec,
                    {k:stage['images'][k] for k in TAGS},stage['reverse'],s.first.reach.constants(),
                    batch['binding']['settings'])
