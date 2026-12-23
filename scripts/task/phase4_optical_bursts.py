"""Simulator-only guarded bilateral feedback during a stationary closed second park."""
from dataclasses import asdict,replace
from types import SimpleNamespace

import numpy as np

import phase4_tooth_channel as channel
import phase4_dual_confirmation as dual
import phase4_recovery_confirmation as confirmation
from phase4_reacquire import fixture,bridge,camera,drive,readback,paired,check,steps

TICKS = (414,415,439,464,483,484)
EPOCHS = (30,30,42,54,63,63)
BEGIN = (0,12,24,33)


def clock(at):
    """Recovery counts one waypoint per three protected actuator increments."""
    check(at.epoch>=30 and (at.epoch-30)%3==0,'partial physical waypoint')
    return replace(at,epoch=30+(at.epoch-30)//3)


def segment(plan,i,verdict):
    check(i in (0,1,2) and verdict['transition']=='RECOVER_TENSION' and verdict['action']=='would_pull',
          'no positive optical request')
    sequence = steps(plan)[BEGIN[i]:BEGIN[i+1]]
    caps = verdict['micro_m']
    if len(sequence)!=3*len(caps):
        return None
    for j,limit in enumerate(caps):
        values = np.asarray([v for tick,v in sequence[3*j:3*j+3]])
        if not (0.<limit<=.00015 and (values.sum(axis=0)<=limit+1.e-15).all()):
            return None
    return sequence


def decision(policy,event,at,view,plan,index):
    """Any original refusal ends the attempt. No alternate route after a veto."""
    try:
        v = policy.consume(event,clock(at),clock(at))
    except ValueError as exc:
        return dict(reason=str(exc),verdict=None,allowed=False)
    if not dual.match(v,view):
        why = 'dual_veto'
    elif index<3:
        if v['transition']!='RECOVER_TENSION':
            why = 'no_pull'
        elif segment(plan,index,v) is None:
            why = 'exceeds_request'
        else:
            why = 'pull'
    elif v['transition']!=('CONFIRM_SECOND_READ' if index==3 else 'COMPLETE'):
        why = 'no_confirmation'
    else:
        why = 'confirm'
    return dict(reason=why,verdict=v,allowed=why in ('pull','confirm'))


def optical_input(axis,anchor,loaded,images,ids,events):
    visual,ms = channel.image_pair(axis,loaded,anchor['reply'],images,ids)
    choice = channel.first_request(visual,events,anchor['ids'][0])
    return dict(visual=visual,choice=choice,ms=ms)


class Trial(fixture.Trial):
    def bilateral_exposure(self,i):
        w,d = self.w,self.data
        if i<2:
            self.stationary(i)
            return
        key = 'recovery_'+str(i)
        seq = d['recovery']['observed']
        check(TICKS[i]-len(self.raw) in (0,1),'wrong shutter schedule')
        if len(self.raw)<TICKS[i]:
            w.steps(1)
        at,pose = self.physical(),bridge.arms(w)
        check(len(seq)==i and at.tick==TICKS[i] and at.epoch==EPOCHS[i] and w.next_arm==0
              and key not in self.open_images and key not in d,'unsettled request')
        pixels,shot,lens = bridge.capture(w.sim,w.cam,at.stamp,i+1,d['seed'])
        self.open_images[key] = pixels
        d[key] = dict(before=asdict(at),after=asdict(self.physical()),stamp=at.stamp,steps=at.tick,
                      arms=pose,digest=camera.optics.fingerprint(pixels),lens=lens,shutter=shot,
                      main_serial=w.receiver.sequence)
        seq.append(key)
        if i<=3:
            self.capture_wide(i+1,key)
        else:
            dual.Trial.extra(self,dual.key(i+1),key,i+1,lambda:(self.fixed_view(),bridge.arms(w)))
        check(self.physical()==at and bridge.arms(w)==pose and not self.auxiliary.failed,'moving shutter')

    def bilateral_observe(self,i,measure):
        self.bilateral_exposure(i)
        d,w = self.data,self.w
        at = self.physical()
        k = 'recovery_'+str(i)
        a,b = d[k],d[dual.key(i+1)]
        check(a['before']==a['after']==asdict(at) and at.tick==TICKS[i] and at.epoch==EPOCHS[i]
              and a['arms']==bridge.arms(w) and b['hd']==k and b['paired_digest']==a['digest']
              and a['main_serial']==20 and a['shutter']['serial']==i+1,'stale capture')
        _,event = measure(self.ask_hold,self.reference,self.open_images[k])
        ref = d['hold']['arrival']
        check(event['ids'][0]==ref['ids'][0] and all(event['reply'][x]==ref['reply'][x]
              for x in ('facts','points','measurement')) and event['reply']['current']['transverse']['ids']==
              [d['observations']['arrival']['digest'],a['digest']] and self.physical()==at
              and bridge.arms(w)==a['arms'],'unbound width reading')
        a['event'] = event
        return event

    def bilateral_initial(self,measure):
        d,w = self.data,self.w
        events = [self.bilateral_observe(i,measure) for i in (0,1)]
        now = self.physical()
        check(d['recovery_0']['arms']==d['recovery_1']['arms']==bridge.arms(w),'changed initial pose')
        axis,anchor = d['observations']['arrival']['call']['result'],d['hold']['arrival']
        pairs = [('second_park',dual.key(0)),('recovery_0',dual.key(1)),('recovery_1',dual.key(2))]
        frames = [tuple(self.open_images[k] for k in p) for p in pairs]
        ids = [axis['digest']]+[d[k]['digest'] for p in pairs for k in p]
        result = optical_input(axis,anchor,self.loaded_work,frames,ids,events)
        check(self.physical()==now and bridge.arms(w)==d['recovery_1']['arms'],'stale first estimate')
        return result

    def bilateral_burst(self,motor,travel,policy,v,plan,i):
        series = segment(plan,i,v)
        check(series is not None and len(motor.events)==2*BEGIN[i],'invalid movement sequence')
        offset = 0
        def waypoint(limit,instant):
            nonlocal offset,travel
            check(clock(self.physical())==instant and 0<limit<=.00015,'stale request')
            for tick,pair in series[offset:offset+3]:
                now = self.physical()
                check(now.tick==tick and now.epoch==30+BEGIN[i]+offset and self.w.next_arm==0,
                      'expired paired solution')
                travel = paired.transaction(motor,travel,pair,now)
                check(not motor.failed and self.w.next_arm==0 and max(travel)<=.0015+1.e-15,'invalid readback')
                offset += 1
            return clock(self.physical())
        policy.execute(v,clock(self.physical()),waypoint)
        check(offset==len(series) and len(motor.events)==2*BEGIN[i+1],'unmatched increments')
        return travel

    def bilateral_feedback(self,measure):
        w,d = self.w,self.data
        r = d['recovery']
        result = r['input'] = self.bilateral_initial(measure)
        if result['choice']['first_mm'] is None:
            return result['choice']['reason']
        origin = self.physical()
        plan = result['visual']['estimate']
        check(plan is not None and result['choice']['first_mm']==[v*12./30. for v in plan['mm']],
              'different measured request')
        initial = drive.frames(w)
        motor = SimpleNamespace(failed=False,snapshot=self.physical,send=w.support,start=origin,
                                w=w,initial=initial,u=np.array(w.u,copy=True),events=r['increments'])
        policy = confirmation.Recovery(d['hold']['arrival']['ids'][0],bridge.optical.Instant(**d['recovery_0']['before']))
        travel = (0.,0.)
        for i in range(5):
            j,k = i+1,'recovery_'+str(i+1)
            evt = self.bilateral_observe(j,measure) if i else d[k]['event']
            at = self.physical()
            keys = ('second_park',dual.key(0),k,dual.key(j+1))
            view = dual.read_pair(d['observations']['arrival']['call']['result'],d['hold']['arrival']['reply'],
                [self.loaded_work,*(self.open_images[x] for x in keys)],channel.reader.calibration()[1])
            check(self.physical()==at and bridge.arms(w)==d[k]['arms'] and
                  view['images'][1:]==[d[x]['digest'] for x in keys],'unbound decision')
            gate = decision(policy,evt,at,view,plan,i)
            r['gates'].append(dict(key=k,view=view,decision=gate))
            print('support',at.tick,gate['reason'],flush=True)
            if not gate['allowed']:
                return gate['reason']
            if i<3:
                travel = self.bilateral_burst(motor,travel,policy,gate['verdict'],plan,i)
            readback(initial,motor.u,travel,drive.frames(w))
        check(policy.done and policy.updates==3 and len(motor.events)==66 and
              np.allclose(np.asarray(travel)*1000.,plan['moves']['independent'],atol=1.e-12,rtol=0.) and
              d['recovery_4']['arms']==d['recovery_5']['arms'],'unconfirmed final hold')
        return 'confirmed'

    def challenge(self):
        w,d = self.w,self.data
        point = bridge.fixture.checkpoint(d)
        check(self.ensure(2,0,0,0)==d['third']['guards'][-1]['arms']
              and self.open_interlock.veto.phase=='advance','changed checkpoint')
        w.locked = True
        self.phase('support_rehearsal')
        levels = self.batch['binding']['uneven']['levels_um'][w.args.challenge]
        path = fixture.schedule(levels)
        initial,u = drive.frames(w),np.array(w.u,copy=True)
        rec = d['recovery'] = dict(checkpoint=point,levels_um=levels,initial=initial.tolist(),
            axis=u.tolist(),observed=[],events=[],increments=[],gates=[],complete=False)
        try:
            self.auxiliary = camera.Wide(w.sim,w.receiver.targets['wide'],self.fixed_view,d['seed'])
            self.capture_wide(0,'second_park')
            for i in range(30):
                self.change(initial,u,path,i)
            readback(initial,u,path[-1],drive.frames(w))
            with bridge.transverse.optical.channel() as host:
                measure = bridge.transverse.combined(host,self.loaded_work,d['observations']['arrival']['call']['result'])
                rec['end'] = self.bilateral_feedback(measure)
            check(w.locked and w.next_arm==0 and self.physical().closures==2,'unlocked cutter')
            self.sample('visual_field',True)
            rec['complete'] = True
        finally:
            rec.update(steps=len(self.raw),epoch=w.epoch)
            self.open_interlock.veto.phase = 'stopped'
