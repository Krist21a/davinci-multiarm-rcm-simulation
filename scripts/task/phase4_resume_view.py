"""Feedback at the second parked return, fresh WORK re-entry, then two more guarded strokes."""
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_field_step as step
from phase4_field_step import (camera,check,fixture,script,seal,MODE,native,s,HOME,OFFSET,
                               install,feedback,reader,eye)
import phase4_resume_timeline as clock
import phase4_paused_review as paused

WORKER = Path(__file__).resolve().parents[1]/'learn/phase4_resume_view_worker.py'
SCENARIOS = ('nominal','view_bias','view_bias','nominal')
KEYS = ('field_reference','field_1','field_2','field_3','field_4')


def conditions(batch):
    cases = list(batch['cases'])
    check([batch['probes'][k]['band'] for k in cases]==[.0005,.0001,.0015,None]
          and batch['binding']['resume_protocol']['scenarios']==list(SCENARIOS)
          and tuple(batch['binding']['camera'])==HOME,'changed recovery schedule')
    return dict(zip(cases,SCENARIOS,strict=True))


def decide(reference,current,origin,at,R,t,previous):
    """Only a measured reduction in image error permits registration to the clear exposure."""
    saved,q = camera.validate(origin),camera.validate(at)
    check(at.sensor==origin.sensor and at.tick>origin.tick and not current['view']['objects'],
          'no clear measured field')
    result = step.decide(reference,current,at,R,t)
    error = float(np.linalg.norm(feedback.check_view(reference['view'])-feedback.check_view(current['view'])))
    if previous and previous['status']=='REQUEST':
        check(error<previous['error_px'],'correction did not improve the view')
    if result['status']=='REQUEST':
        check(result['mode']=='tracking','unexpected foreground or edge')
    elif origin.ecm!=at.ecm:
        delta = saved-q
        check(previous and previous.get('mode')=='tracking' and delta[2]==0.
              and 0.<np.linalg.norm(delta)<=eye.policy.MAX_STEP_DEG+1.e-9,
              'unconfirmed residual registration')
        result = dict(status='REQUEST',mode='register',delta_deg=delta[:2].tolist(),target=list(origin.ecm))
    return dict(result,error_px=error)


def check_change(kind,at,target):
    delta = feedback.camera(target)-camera.validate(at)
    check(target[2]==at.ecm[2]==.08,'insertion changed')
    if kind=='offset':
        check(at.epoch==0 and at.tick==353 and at.ecm==HOME and target==OFFSET,'invalid disturbance')
    else:
        check(kind=='optical' and 355<=at.tick<=357 and at.epoch<=at.tick-354
              and 0.<np.linalg.norm(delta)<=eye.policy.MAX_STEP_DEG+1.e-9,'invalid optical step')


class World(step.World):
    expected = HOME

    def change(self,target,instant,kind):
        check_change(kind,instant,target)
        check(self.locked and self.epoch==instant.epoch and self.expected==instant.ecm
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
        self.expected = target
        self.epoch += 1
        self.steps(1)


class Trial(clock.Continuation,step.Trial):
    handoff = s.Trial.handoff

    def field_state(self):
        w,p,d = self.w,self.port,self.data
        pair = d['third']
        stamp = w.sim.getSimulationTime()
        q = tuple(w.target_of(w.view))
        check(w.locked and w.position==15 and w.ticket is None and not w.receiver.failed
              and w.truth.strict and not w.markers and w.receiver.count==6 and w.receiver.sequence==20
              and w.cam==pair['sensor'] and w.on_step==self.watch and w.far==.30 and p.closures==2
              and p.closed() and p.safe() and self.open_interlock.veto.phase=='advance'
              and q==w.expected and 0<=w.epoch<=4 and s.arms(w)==pair['guards'][-1]['arms']
              and abs(stamp-pair['stamp']-.05*(len(self.raw)-353))<1.e-7,'unexpected camera or arm state')
        if q==HOME:
            s.at(w.camera(),self.batch['station'])
        return camera.feedback.Exposure(stamp,len(self.raw),w.epoch,w.cam,q,True,True,2)

    def wide(self,measure):
        w,d = self.w,self.data
        rec = d['field']
        lens = camera.Wide(w.sim,w.receiver.targets['wide'],self.field_state,d['seed'])
        origin = self.field_state()

        def change(kind,goal,at,digest):
            check(at==self.field_state() and digest==d[rec['frames'][-1]]['digest']
                  and digest==rec['measurements'][-1]['digest'],'expired correction')
            if kind=='optical':
                last = rec['measurements'][-1]['decision']
                check(last['status']=='REQUEST' and tuple(last['target'])==goal,'unbound optics')
            record = dict(kind=kind,start=at.tick,before=list(at.ecm),target=list(goal),
                          digest=digest,accepted=False)
            rec['moves'].append(record)
            w.change(goal,at,kind)
            after = self.field_state()
            check(after.epoch==at.epoch+1 and after.tick==at.tick+1 and after.ecm==goal,
                  'unverified physical arrival')
            record.update(end=after.tick,after=list(after.ecm),accepted=True)

        last = None
        for i,key in enumerate(KEYS):
            at = self.field_state()
            self.observe_wide(lens,key)
            row,pixels = d[key],self.open_images[key]
            start = perf_counter_ns()
            check(lens.previous==at and row['digest']==camera.optics.fingerprint(pixels),'stale picture')
            result = step.read_image(measure,i,pixels)
            item = dict(digest=row['digest'],result=result)
            rec['measurements'].append(item)
            check(result['blade'] and not result['view']['objects'],'unclear image')
            R,t = camera.check_proof(row['before'],at,lens.surface)
            if i:
                last = item['decision'] = decide(rec['measurements'][0]['result'],result,origin,at,R,t,last)
            item['clock'] = camera.assess(True,(perf_counter_ns()-start)*1.e-6)
            check(self.field_state()==at,'motion during decision')
            if not i:
                if conditions(self.batch)[w.args.challenge]=='view_bias':
                    change('offset',OFFSET,at,row['digest'])
                else:
                    w.steps(1)
                w.steps(1)
            elif i==4:
                check(last['status']=='STATIONARY' and at.ecm==origin.ecm and at.tick==358
                      and not lens.failed and len(lens.seen)==5,'unconfirmed final view')
            elif last['status']=='REQUEST':
                change('optical',tuple(last['target']),at,row['digest'])
            else:
                check(at.ecm==origin.ecm,'not registered')
                w.steps(1)
        self.sample('visual_field',True)
        rec.update(complete=True,steps=at.tick)

    def reacquire(self,key,i):
        w,p,d = self.w,self.port,self.data
        sim,h,packet = w.sim,w.cam,camera.packet
        start = perf_counter_ns()
        at = self.field_state()
        check(at.tick==357+i and at.ecm==HOME and key not in d and key not in self.open_images
              and packet.SIGMA==.0005 and packet.FAR==.30 and w.receiver.sensor==h
              and w.receiver.stamp==d['third']['stamp'],'unbound restart')
        def proof():
            lens = dict(width=sim.getVisionSensorRes(h)[0],height=sim.getVisionSensorRes(h)[1],
                        angle=sim.getObjectFloatParam(h,sim.visionfloatparam_perspective_angle),
                        far=sim.getObjectFloatParam(h,sim.visionfloatparam_far_clipping),
                        near=sim.getObjectFloatParam(h,sim.visionfloatparam_near_clipping),
                        matrix=list(sim.getObjectMatrix(h,-1)))
            check((lens['width'],lens['height'])==s.lens.window.VIEW[:2]
                  and abs(lens['angle']-s.lens.WORK['angle'])<1.e-6 and abs(lens['far']-.30)<1.e-7
                  and abs(lens['near']-.002)<1.e-7,'different WORK optics')
            return lens
        before = proof()
        got = sim.handleVisionSensor(h)
        count = got[0] if isinstance(got,(tuple,list)) else got
        check(type(count) in (int,float) and count>=0,'failed WORK render')
        rgb,shape = sim.getVisionSensorImg(h)
        depth,shape2 = sim.getVisionSensorDepth(h,1)
        check(tuple(shape)==tuple(shape2)==s.lens.window.VIEW[:2],'short restart exposure')
        entropy = [d['seed'],353,i]
        rng = np.random.default_rng(np.random.SeedSequence(entropy,spawn_key=(36,)))
        with patch.dict(packet.VIEWS,work=s.lens.window.VIEW):
            arrays = packet.packet('work',packet.sensor_arrays('work',bytes(rgb),bytes(depth),rng))
        for a in arrays:
            a.flags.writeable = False
        self.open_images[key] = arrays
        shot = dict(sensor=h,stamp=at.stamp,role='resume',serial=i,before=before,after=proof(),entropy=entropy)
        row = d[key] = dict(stamp=at.stamp,shutter=shot,main_serial=w.receiver.sequence,
                            q=p.q().tolist(),jaws=p.grip().tolist(),steps=len(self.raw),
                            digest=camera.optics.fingerprint(arrays),consumed=False)
        rec = d['resume']
        self.chart_eye.reset()
        frame = rec['images'][key] = s.live.eyes.capture(self.chart_eye,arrays)
        check(before==shot['after'] and self.field_state()==at and frame['result']['digest']==row['digest']
              and frame['result']['bound'],'drift on restart')
        rec['digests'].append(row['digest'])
        row.update(consumed=True,clock=camera.assess(True,(perf_counter_ns()-start)*1.e-6))

    def challenge(self):
        w,d = self.w,self.data
        point = fixture.checkpoint(d)
        check(self.ensure(2,0,0,0)==d['third']['guards'][-1]['arms']
              and self.open_interlock.veto.phase=='advance','changed checkpoint')
        w.locked = True
        self.phase('field_recovery')
        d['field'] = dict(checkpoint=point,frames=[],moves=[],measurements=[],complete=False)
        try:
            with patch.object(reader,'WORKER',WORKER),reader.channel() as measure:
                check(self.field_state().stamp==point['stamp'],'motion during startup')
                self.wide(measure)
            self.phase('restart')
            rec = d['resume'] = dict(source=d['third']['work']['digest'],images={},digests=[],complete=False)
            self.reacquire(clock.PARK[0],1)
            w.steps(1)
            self.reacquire(clock.PARK[1],2)
            rec.update(complete=True,tick=len(self.raw),serial=w.receiver.sequence,sensor=w.cam)
            clock.approach(d,2,self.batch['station'],*s.first.reach.constants()[:2])
        except Exception:
            self.open_interlock.veto.phase = 'stopped'
            raise
        w.locked = False

    def close_once(self):
        s.tracked.Trial.close_once(self)
        d = self.data
        self.phase('second_review')
        d['measured_progress'] = self.current_work()
        with patch.dict(s.first.host.packet.VIEWS,s.core.entry.camera.VIEWS):
            s.visit(self,d['measured_progress'],2)
            self.challenge()
            for n in (2,3):
                self.stroke(n)
            self.finish()


def worker(out,lua,port,jobs):
    with (paused.development(),clock.development(),patch.object(native.prior,'Trial',Trial),
          patch.object(s,'World',World)):
        return native.worker(out,lua,port,jobs)
