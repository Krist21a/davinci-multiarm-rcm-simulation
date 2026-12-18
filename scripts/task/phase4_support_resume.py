"""Guarded P1 continuation after optical support recovery, without a reset of the shutter or veto."""
from contextlib import contextmanager
from dataclasses import asdict
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_relax_probe_v10 as base
import phase4_transverse_recovery as transverse
import phase4_resume_lens as lens
from phase4_smooth_support import Ramp,drive,fixture,check,conditions,World,s,optical
from phase4_resume_timeline import live,chain,first,arms,at
import phase4_resume_timeline as clock

visual = base.visual
NORMAL = s.Trial
SIDES = drive.ARMS


def confirmation(d):
    """Return only the last stationary support pose after two independent normal readings."""
    rec = d['recovery']
    keys = rec['observed']
    check(rec['complete'] and not rec['failed'] and keys==['recovery_'+str(i) for i in range(len(keys))]
          and 2<=len(keys)<=8 and rec['checkpoint']==fixture.checkpoint(d)
          and rec['epoch']*2==len(rec['increments']) and len(rec['events'])%2==0
          and all(x['readback'] and x['accepted'] for x in rec['events']+rec['increments']),
          'incomplete optical restoration')
    prior = d['third']['guards'][-1]['arms']
    last = d[keys[-1]]['arms']
    check(last['psm2']==prior['psm2'] and all(last[a][k]==prior[a][k] for a in SIDES for k in ('jaw','joints')),
          'changed cutter or grip')
    if rec['increments']:
        for a,step in zip(SIDES,rec['increments'][-2:],strict=True):
            check(step['kind']==a and step['end']<rec['steps']-1 and
                  np.allclose(last[a]['q'],step['q'],rtol=0.,atol=1.e-6),'unconfirmed terminal grasper')
    else:
        check(last==prior,'uncommanded motion')
    digests = [d[k]['digest'] for k in ['second_post','second_park',*keys]]
    check(len(set(digests))==len(digests),'duplicate recovery image')
    for i,transition in enumerate(('CONFIRM_SECOND_READ','COMPLETE')):
        r = d[keys[i-2]]
        t,m = r['before'],r['event']['reply']['current']
        check(t==r['after'] and t['tick']==r['steps']==rec['steps']+i-1 and t['closed'] and t['parked']
              and t['closures']==2 and t['epoch']*2==len(rec['events']) and r['arms']==last
              and r['q']==last['psm2']['q'] and r['jaws']==last['psm2']['joints']==[0.,0.]
              and r['stamp']==t['stamp']==r['shutter']['stamp'] and r['shutter']['role']=='support'
              and r['shutter']['sensor']==t['sensor']==d['third']['sensor'] and r['main_serial']==20
              and r['shutter']['serial']==len(keys)-1+i and r['consumed'] and r['decision']['transition']==transition
              and r['event']['ids'][0]==d['hold']['arrival']['ids'][0]
              and m['transverse']['ids']==[d['observations']['arrival']['digest'],r['digest']]
              and m['mode']=='baseline' and m['measurement']==m['baseline']['measurement']
              and m['measurement']['action']==m['transverse']['result']['guarded']['action']==
              r['decision']['action']=='in_band','unconfirmed restoration pair')
    return last


def approach(d,n,station,model,limits):
    if n!=2:
        return clock.approach(d,n,station,model,limits)
    rec = d['resume']
    keys = d['recovery']['observed'][-2:]
    last = confirmation(d)
    check(rec['complete'] and rec['arms']==last and rec['serial']==20
          and rec['keys']==list(rec['images'])==keys and rec['tick']==clock.base_step(2)
          and rec['source']==d['second_park']['digest'],'unbound restart')
    p = clock.path.approach([rec['images'][k] for k in keys],[d[k] for k in keys],station,model,limits)
    check(p['steps']==rec['tick'] and p['serial']==len(d['recovery']['observed'])
          and p['prefix']==5 and p['sensor']==d['third']['sensor']
          and abs(p['stamp']-d['third']['stamp']-.05*clock.PAUSE)<1.e-7,'unbound fresh views')
    return dict(p,auxiliary_serial=p['serial'],serial=rec['serial'])


def pause(d):
    return d['recovery']['steps']-353


@contextmanager
def timeline(d):
    ticks = pause(d)
    check(type(ticks) is int and 2<=ticks<=164,'unsupported pause')
    with patch.object(clock,'PAUSE',ticks),patch.object(chain,'approach',approach):
        yield


def capture(sim,h,stamp,serial,seed):
    packet = base.action.camera.packet
    record = {}
    check(packet.SIGMA==.0005 and packet.FAR==.30 and sim.getSimulationTime()==stamp
          and 1<=serial<=8,'invalid auxiliary exposure')
    with lens.window(sim,h,record),patch.dict(packet.VIEWS,work=s.lens.window.VIEW):
        result = sim.handleVisionSensor(h)
        count = result[0] if isinstance(result,(tuple,list)) else result
        check(type(count) in (int,float) and count>=0,'failed auxiliary render')
        rgb,size = sim.getVisionSensorImg(h)
        z,shape = sim.getVisionSensorDepth(h,1)
        check(tuple(shape)==tuple(size)==s.lens.window.VIEW[:2],'wrong auxiliary image size')
        entropy = [seed,353,serial]
        rng = np.random.default_rng(np.random.SeedSequence(entropy,spawn_key=(37,)))
        arrays = packet.packet('work',packet.sensor_arrays('work',bytes(rgb),bytes(z),rng))
        for x in arrays:
            x.flags.writeable = False
    lens.validate(record,stamp)
    return arrays,dict(sensor=h,stamp=stamp,serial=serial,role='support',entropy=entropy),record


class Trial(clock.Continuation,base.Trial):
    handoff = NORMAL.handoff

    def physical(self):
        w,p,d = self.w,self.port,self.data
        pair = d['third']
        prev = pair['guards'][-1]['arms']
        now = arms(w)
        stamp = w.sim.getSimulationTime()
        veto = self.open_interlock.veto
        check(w.locked and w.position==15 and w.ticket is None and not w.receiver.failed
              and w.truth.strict and not w.markers and w.receiver.count==6 and w.cam==pair['sensor']
              and w.on_step==self.watch and w.far==.30 and p.closures==2 and p.closed() and p.safe()
              and veto.phase=='advance' and list(veto.last.token)==pair['token']==[2,21]
              and w.receiver.sequence==20 and w.receiver.stamp==pair['stamp']
              and np.allclose(w.target_of(w.view),self.batch['binding']['camera'],rtol=0.,atol=1.e-7)
              and abs(stamp-pair['stamp']-.05*(len(self.raw)-353))<1.e-7 and now['psm2']==prev['psm2']
              and all(now[a][k]==prev[a][k] for a in SIDES for k in ('jaw','joints')),
              'support posture or camera changed')
        at(w.camera(),self.batch['station'])
        return optical.Instant(w.epoch,len(self.raw),stamp,w.cam,True,True,2)

    def expose_support(self,i,policy,measure):
        w,d = self.w,self.data
        w.steps(1)
        before = self.snapshot()
        pose = arms(w)
        key = 'recovery_'+str(i)
        start = perf_counter_ns()
        rec = d['recovery']
        check(len(rec['observed'])==i and key not in d and key not in self.open_images,'duplicate support')
        pixels,shot,proof = capture(w.sim,w.cam,before.stamp,i+1,d['seed'])
        self.open_images[key] = pixels
        digest = live.source.sensor.optics.fingerprint(pixels)
        row = d[key] = dict(before=asdict(before),stamp=before.stamp,shutter=shot,arms=pose,steps=before.tick,
            q=pose['psm2']['q'],jaws=pose['psm2']['joints'],digest=digest,lens=proof,consumed=False,
            main_serial=w.receiver.sequence)
        rec['observed'].append(key)
        try:
            _,event = measure(self.ask_hold,self.reference,pixels)
            row['event'] = event
            anchor = d['hold']['arrival']
            check(all(event['reply'][k]==anchor['reply'][k] for k in ('facts','points','measurement'))
                  and arms(w)==pose and event['reply']['current']['transverse']['ids'][1]==digest,
                  'different anchor or moving tools')
            after = self.snapshot()
            row['after'] = asdict(after)
            answer = policy.consume(event,before,after)
            check(i<7 or answer['transition']!='RECOVER_TENSION','no exposure after support command')
            row.update(consumed=True,decision=answer)
            print('optical hold',i,answer['transition'],round(answer['e_out_mm'],3),flush=True)
            return answer
        finally:
            row['timing'] = live.clock.assess(row['consumed'],(perf_counter_ns()-start)*1.e-6)

    def restore_support(self):
        w,d = self.w,self.data
        self.phase('support_rehearsal')
        rec = d['recovery'] = dict(checkpoint=fixture.checkpoint(d),observed=[],complete=False)
        ramp = Ramp(self,self.snapshot,w.support)
        rec.update(events=ramp.events,initial=ramp.initial.tolist(),axis=ramp.u.tolist())
        condition = conditions(self.batch)[w.args.challenge]
        try:
            if fixture.recipe(condition):
                ramp.relax(condition)
            fixture.receipt(condition,ramp.events)
            rec['fixture_end'] = len(ramp.events)
            start = self.snapshot()
            rec['initial_view'] = asdict(start)
            policy = optical.Recovery(d['hold']['arrival']['ids'][0],start)
            with transverse.optical.channel() as reader:
                measure = transverse.combined(reader,self.loaded_work,d['observations']['arrival']['call']['result'])
                for i in range(8):
                    decision = self.expose_support(i,policy,measure)
                    if decision['transition']=='RECOVER_TENSION':
                        policy.execute(decision,self.snapshot(),ramp.recover)
                    elif policy.done:
                        break
            check(policy.done and self.snapshot()==policy.last and not ramp.failed and not ramp.motor.failed
                  and w.next_arm==0,'incomplete support')
            drive.readback(ramp.initial,ramp.u,ramp.total,drive.frames(w))
            self.sample('visual_recovered',True)
            rec.update(complete=True,requests=policy.updates,travel_m=policy.travel)
        finally:
            rec.update(steps=len(self.raw),epoch=w.epoch,failed=ramp.failed or ramp.motor.failed)

    def restart(self):
        w,d = self.w,self.data
        self.phase('support_restart')
        state = confirmation(d)
        now = self.snapshot()
        keys = d['recovery']['observed'][-2:]
        resume = d['resume'] = dict(keys=keys,images={},complete=False,arms=state,serial=w.receiver.sequence,
                                    tick=len(self.raw),source=d['second_park']['digest'])
        for key in keys:
            self.chart_eye.reset()
            frame = live.eyes.capture(self.chart_eye,self.open_images[key])
            check(frame['result']['bound'] and frame['result']['digest']==d[key]['digest']
                  and self.snapshot()==now and arms(w)==state,'stale restart')
            resume['images'][key] = frame
        resume['complete'] = True
        plan = approach(d,2,self.batch['station'],*first.reach.constants()[:2])
        check(self.snapshot()==now and arms(w)==state,'changed after restart planning')
        resume['plan'] = plan

    def ensure(self,n,delta,observed,actions):
        w,p,d = self.w,self.port,self.data
        pair = d[chain.VISITS[n]]
        if n==2 and not d.get('resume',{}).get('complete'):
            check(delta==observed==actions==0,'premature continuation')
            return NORMAL.ensure(self,n,delta,observed,actions)
        step = clock.base_step(n)+delta
        elapsed = delta+(clock.PAUSE if n==2 else 0)
        check(not w.locked and d['resume']['complete'] and clock.PAUSE==pause(d)
              and w.bitten and w.spent and w.advanced and w.ticket is None and w.position==15+10*(n-2)+actions
              and w.truth.strict and not w.markers and w.far==.30 and w.cam==pair['sensor']
              and w.on_step==self.watch and not w.receiver.failed and w.receiver.sequence==4+8*n+observed
              and w.receiver.count==2*n+2 and p.closures==n+int(actions>=5) and p.closed()==(actions not in (3,4))
              and len(self.raw)==step and abs(w.sim.getSimulationTime()-pair['stamp']-.05*elapsed)<1.e-7
              and np.allclose(w.target_of(w.view),self.batch['binding']['camera'],rtol=0.,atol=1.e-7)
              and p.safe(),'invalid continuation instant')
        at(w.camera(),self.batch['station'])
        live.first_review.grade.static(self.r['plain'],w.audit_plain())
        state = arms(w)
        check(all(state[a]==d['resume']['arms'][a] for a in first.cut.SIDES),'support pose changed')
        return state

    def execute(self,n,i):
        if (n,i)!=(2,0):
            return super().execute(n,i)
        w,d = self.w,self.data
        cycle = d['cycles']['2']
        before = self.ensure(2,0,0,0)
        veto = self.open_interlock.veto
        stamp = w.sim.getSimulationTime()
        proof = d['resume']['plan']
        check(not cycle['actions'] and not cycle['hold'] and veto.phase=='advance'
              and list(veto.last.token)==[2,21] and veto.last.closures==2 and veto.last.prefix==5
              and before==confirmation(d)==d['resume']['arms'] and proof==cycle['approach']
              and proof['stamp']==stamp and proof['steps']==len(self.raw) and proof['serial']==w.receiver.sequence
              and np.array_equal(self.port.q(),proof['start_q']) and np.array_equal(self.port.grip(),[0.,0.])
              and chain.ACTIONS[0][:3]==(0,0,15),'unconfirmed restart motion')
        value = chain.motion(cycle,0)
        action = dict(start=stamp,before=before,position=w.position,serial=w.receiver.sequence,
                      value=value,name='setToolPose')
        cycle['actions'].append(action)
        self.phase('stroke_3_0')
        w.issue(w.position,'setToolPose',(w.index[w.cutter],*map(float,value)))
        try:
            first.cut.Trial.move(self,np.asarray(value),True)
        finally:
            w.ticket = None
            action.update(after=arms(w),steps=len(self.raw),end=w.sim.getSimulationTime())
        check(self.ensure(2,15,0,1)==action['after'],'restart motion receipt mismatch')
        self.sample('visual_step_3_0',True)

    def close_once(self):
        s.tracked.Trial.close_once(self)
        w,d = self.w,self.data
        self.phase('second_review')
        d['measured_progress'] = self.current_work()
        with patch.dict(first.host.packet.VIEWS,s.core.entry.camera.VIEWS):
            s.visit(self,d['measured_progress'],2)
            try:
                visual.control.validate(d['pair']['wide'],True)
                check(d['pair']['wide']['sampling']['calls']==1
                      and d['adjustment']['proposal']['choice']['registration']['mode']==visual.stage.METHOD
                      and len(d['follow']['proof']['second_surface'])==2,'optical route not exercised')
                check(self.ensure(2,0,0,0)==d['third']['guards'][-1]['arms']
                      and self.open_interlock.veto.phase=='advance','changed checkpoint')
                w.locked = True
                self.restore_support()
                with timeline(d):
                    self.restart()
                    w.locked = False
                    for n in (2,3):
                        self.stroke(n)
                    self.finish()
            except Exception:
                self.open_interlock.veto.phase = 'stopped'
                w.locked = True
                raise


@contextmanager
def optics():
    with (base.optics(),visual.placement.development(),visual.heading.development(),
          visual.wall.development(),visual.adaptive.development(),visual.live.development(),
          patch.object(visual.live.span.baseline,'near',visual.adaptive.near),
          base.action.paused.development(),clock.development()):
        check(optical.Recovery is base.confirmation.Recovery,'changed support controller')
        yield


def worker(out,lua,port,jobs):
    with (patch.object(base.policy,'correction',base.correction),optics(),
          patch.object(base.live,'Trial',Trial)):
        return base.live.worker(out,lua,port,jobs)
