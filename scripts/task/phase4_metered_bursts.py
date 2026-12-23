"""Accept a smaller optical grant, then require a new stationary observation before any balance."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase4_partial_burst as portion
import phase4_burst_timing as base
from phase4_burst_timing import (original,check,dual,clock,confirmation,channel,camera,drive,
                                 paired,readback,optical_input)
from phase4_optical_bursts import bridge,segment as fixed_segment

TICKS,EPOCHS,BEGIN = base.TICKS,base.EPOCHS,base.BEGIN
SPLIT_TICKS = (414,415,440,465,478,485,486)
SPLIT_EPOCHS = (30,30,42,54,60,63,63)
SPLIT_BEGIN = (0,12,24,30,33)


class Schedule:
    def __init__(self,estimate):
        self.plan = estimate
        self.used = []
        self.short = None
        self.ticks,self.epochs,self.begin = TICKS,EPOCHS,BEGIN

    def exposures(self):
        return patch.multiple(original,TICKS=self.ticks,EPOCHS=self.epochs)

    def segment(self,plan,i,v):
        check(plan==self.plan and i==len(self.used) and i<len(self.begin)-1
              and v['action']=='would_pull' and v['transition']=='RECOVER_TENSION',
              'unrequested segment')
        if self.short is None:
            with patch.object(original,'steps',portion.fixed.steps):
                return fixed_segment(plan,i,v)
        check(i in (2,3),'unexpected split')
        if i==2:
            values = self.short['steps_m']
        else:
            # No stored or extrapolated fourth command. Use exactly the fresh
            # grant and verify both the last waypoint and the remaining ledger.
            if len(v['micro_m'])!=1 or abs(v['requested_m']-self.short['unspent_m'])>1.e-15:
                return None
            values = [v['micro_m'][0]/3.]*3
        caps = v['micro_m']
        if not (self.begin[i+1]-self.begin[i]==len(values)==3*len(caps)
                and all(0.<x<=.00005 for x in values)
                and all(0.<m<=.00015 and abs(sum(values[3*j:3*j+3])-m)<1.e-15
                        for j,m in enumerate(caps))
                and abs(sum(values)-v['requested_m'])<1.e-15):
            return None
        return [(self.ticks[i+1]+2*j,(x,x)) for j,x in enumerate(values)]

    def decide(self,policy,event,at,view,i):
        check(at.tick==self.ticks[i+1] and at.epoch==self.epochs[i+1] and policy.updates==len(self.used),
              'unexpected optical instant')
        try:
            v = policy.consume(event,clock(at),clock(at))
        except ValueError as exc:
            return dict(reason=str(exc),verdict=None,allowed=False)
        if not dual.match(v,view):
            why = 'dual_veto'
        elif i<len(self.begin)-1:
            if v['transition']!='RECOVER_TENSION':
                why = 'no_pull'
            else:
                if i==2 and len(v['micro_m'])==2:
                    self.short = portion.offer(self.plan,self.used,view,v)
                    check(self.short is not None,'different positive request')
                    self.ticks,self.epochs,self.begin = SPLIT_TICKS,SPLIT_EPOCHS,SPLIT_BEGIN
                why = 'pull' if self.segment(self.plan,i,v) is not None else 'exceeds_request'
        elif v['transition']!=('CONFIRM_SECOND_READ' if i==len(self.begin)-1 else 'COMPLETE'):
            why = 'no_confirmation'
        else:
            why = 'confirm'
        return dict(reason=why,verdict=v,allowed=why in ('pull','confirm'))


class Trial(original.Trial):
    def bilateral_feedback(self,measure):
        w,d = self.w,self.data
        r = d['recovery']
        result = r['input'] = self.bilateral_initial(measure)
        if result['choice']['first_mm'] is None:
            return result['choice']['reason']
        plan = result['visual']['estimate']
        check(plan is not None and result['choice']['first_mm']==[v*12./30. for v in plan['mm']],
              'disconnected optical estimate')
        schedule = Schedule(plan)
        initial = drive.frames(w)
        motor = SimpleNamespace(failed=False,snapshot=self.physical,send=w.support,start=self.physical(),
                                w=w,initial=initial,u=np.array(w.u,copy=True),events=r['increments'])
        policy = confirmation.Recovery(d['hold']['arrival']['ids'][0],bridge.optical.Instant(**d['recovery_0']['before']))
        travel = (0.,0.)
        i = 0
        while i+1<len(schedule.ticks):
            j,k = i+1,'recovery_'+str(i+1)
            with schedule.exposures():
                evt = self.bilateral_observe(j,measure) if i else d[k]['event']
            at = self.physical()
            keys = ('second_park',dual.key(0),k,dual.key(j+1))
            view = dual.read_pair(d['observations']['arrival']['call']['result'],d['hold']['arrival']['reply'],
                [self.loaded_work,*(self.open_images[x] for x in keys)],channel.reader.calibration()[1])
            check(self.physical()==at and bridge.arms(w)==d[k]['arms'] and
                  view['images'][1:]==[d[x]['digest'] for x in keys],'unbound decision')
            gate = schedule.decide(policy,evt,at,view,i)
            r['gates'].append(dict(key=k,view=view,decision=gate))
            print('support',at.tick,gate['reason'],flush=True)
            if not gate['allowed']:
                return gate['reason']
            if gate['reason']=='pull':
                v = gate['verdict']
                with patch.multiple(original,BEGIN=schedule.begin,segment=schedule.segment):
                    travel = self.bilateral_burst(motor,travel,policy,v,plan,i)
                schedule.used.append(v)
            readback(initial,motor.u,travel,drive.frames(w))
            i += 1
        a,b = r['observed'][-2:]
        check(policy.done and policy.updates==len(schedule.begin)-1 and len(motor.events)==66 and
              np.allclose(np.asarray(travel)*1000.,plan['moves']['independent'],atol=1.e-12,rtol=0.) and
              d[a]['arms']==d[b]['arms'] and d[b]['steps']==d[a]['steps']+1,'unconfirmed final hold')
        return 'confirmed'
