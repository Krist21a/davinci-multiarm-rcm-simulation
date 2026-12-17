"""Execute one image-directed camera step after two guarded closures. Never issue a tool command."""
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_full_packet as base
from phase4_full_packet import (camera,fixture,scene,check,script,seal,MODE,native,s,
                                conditions,SCENARIOS,HOME,OFFSET,install)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
import phase4_field_landmarks as reader
import phase4_field_contour as eye

feedback = camera.feedback


def rig():
    item, = [r for r in reader.read(reader.CALIBRATION) if r['arm']=='ecm']
    return item


def read_image(measure,i,pixels):
    result = measure(i,pixels)
    check(result['image']==i,'wrong optical serial')
    view = result['view']
    try:
        blade = eye.contour(pixels,view)
    except ValueError as exc:
        return dict(view=view,blade=None,error=str(exc))
    return dict(view=view,blade=blade)


def decide(reference,current,at,R,t):
    """Inputs are the two optical estimates and the measured camera only."""
    q = camera.validate(at)
    check(reference['blade'] and current['blade'] and not reference['view']['objects'],
          'ambiguous optical field')
    result = eye.request(rig(),reference['view'],current['view'],current['blade'],q,R,t)
    if result['status']=='STATIONARY':
        return result
    check(result['status']=='REQUEST','inactive proposal')
    target = q+np.r_[feedback.vector(result['delta_deg'],(2,)),0.]
    return dict(result,target=feedback.camera(target).tolist())


def check_change(kind,at,target,used):
    q = camera.validate(at)
    delta = feedback.camera(target)-q
    check(target[2]==at.ecm[2]==.08 and at.closures==2,'wrong insertion')
    if kind=='offset':
        check(not used and at.epoch==0 and at.tick==353 and at.ecm==HOME and target==OFFSET,'wrong fixture')
    elif kind=='optical':
        check(not used and at.epoch in (0,1) and at.ecm==(HOME,OFFSET)[at.epoch]
              and at.tick==354+at.epoch and 0.<np.linalg.norm(delta)<=eye.policy.MAX_STEP_DEG+1.e-9,
              'invalid optical step')
    else:
        check(kind=='restore' and at.epoch in (1,2) and at.tick in (355,356)
              and target==HOME and at.ecm!=HOME,'unexpected camera command')


class World(base.World):
    expected = HOME
    used = False

    def change(self,target,instant,kind):
        check_change(kind,instant,target,self.used)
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
        self.used |= kind=='optical'
        self.epoch += 1
        self.steps(1)


class Trial(base.Trial):
    def field_state(self):
        w,p,d = self.w,self.port,self.data
        pair = d['third']
        stamp = w.sim.getSimulationTime()
        q = tuple(w.target_of(w.view))
        check(w.locked and w.position==15 and w.ticket is None and not w.receiver.failed
              and w.truth.strict and not w.markers and w.receiver.count==6 and w.receiver.sequence==20
              and w.cam==pair['sensor'] and w.on_step==self.watch and w.far==.30 and p.closures==2
              and p.closed() and p.safe() and self.open_interlock.veto.phase=='stopped'
              and q==w.expected and 0<=w.epoch<=3 and s.arms(w)==pair['guards'][-1]['arms']
              and abs(stamp-pair['stamp']-.05*(len(self.raw)-353))<1.e-7,'unexpected camera or arm state')
        if q==HOME:
            s.at(w.camera(),self.batch['station'])
        return camera.feedback.Exposure(stamp,len(self.raw),w.epoch,w.cam,q,True,True,2)

    def see(self,eye,key,i):
        at = self.field_state()
        self.observe_wide(eye,key)
        row = self.data[key]
        pixels = self.open_images[key]
        start = perf_counter_ns()
        check(eye.previous==at and row['digest']==camera.optics.fingerprint(pixels),'stale view')
        result = read_image(self.measure,i,pixels)
        rec = self.data['field']
        if i==1:
            R,t = camera.check_proof(row['before'],at,eye.surface)
            rec['decision'] = decide(rec['measurements'][0]['result'],result,at,R,t)
        ms = (perf_counter_ns()-start)*1.e-6
        check(self.field_state()==at,'drift during reading')
        rec['measurements'].append(dict(result=result,digest=row['digest'],clock=camera.assess(True,ms)))
        return at

    def challenge(self):
        w,d = self.w,self.data
        point = fixture.checkpoint(d)
        check(self.ensure(2,0,0,0)==d['third']['guards'][-1]['arms']
              and self.open_interlock.veto.phase=='advance','changed checkpoint')
        self.open_interlock.veto.phase = 'stopped'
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
        if at.ecm!=HOME:
            change('restore',HOME,at)
        final = self.field_state()
        check(final.ecm==HOME and not eye.failed and len(eye.seen)==3,'unrestored camera or missing field')
        self.sample('visual_field',True)
        rec.update(complete=True,steps=final.tick)


def worker(out,lua,port,jobs):
    with reader.channel() as measure:
        class ReadingTrial(Trial):
            pass
        ReadingTrial.measure = staticmethod(measure)
        with patch.object(native.prior,'Trial',ReadingTrial),patch.object(s,'World',World):
            return native.worker(out,lua,port,jobs)
