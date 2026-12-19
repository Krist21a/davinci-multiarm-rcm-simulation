"""Keep a right-hand reserve inside the last optically authorized large recovery."""
from contextlib import contextmanager
from dataclasses import replace,asdict
from types import SimpleNamespace
from unittest.mock import patch

import phase4_support_resume as bridge
import phase4_right_lead as lead
from phase4_right_lead import smooth,drive,check


def grant(d,instant,step):
    """Bind both independent images to the request, without trajectory labels or simulator state."""
    key = d['recovery']['observed'][-1]
    row = d[key]
    decision = row['decision']
    proof = d['dual_evidence'][key]
    wide = d[proof['wide']]
    check(row['consumed'] is proof['accepted'] is True and row['steps']==proof['tick']==instant.tick
          and row['before']==row['after']==asdict(instant) and wide['hd']==key
          and wide['paired_digest']==row['digest']==row['event']['reply']['current']['transverse']['ids'][1]
          and decision['digest']==row['event']['ids'][1] and decision['transition']=='RECOVER_TENSION'
          and decision['action']=='would_pull' and decision['micro_m']==[step]*3
          and abs(step-.0001)<1.e-15 and decision['requested_m']==3*step,'unconfirmed reserve request')
    return dict(source=key,hd=row['digest'],wide=wide['digest'],start=instant.tick,
                authorized_m=decision['requested_m'],completed=0,applied_m=[0.,0.])


def final_readback(initial,u,total,actual):
    if not isinstance(total,tuple):
        return drive.readback(initial,u,total,actual)
    check(len(total)==2 and abs(total[0])<1.e-12 and abs(total[1]+.0001)<1.e-12,
          'unconfirmed reserve endpoint')
    return lead.readback(initial,u,total,actual)


class Ramp(smooth.Ramp):
    def _pair(self,step,instant):
        rec = self.trial.data['recovery']
        if 'reserve' not in rec:
            if step<0. or abs(self.recovered-.0012)>1.e-12 or abs(step-.0001)>1.e-15:
                return super()._pair(step,instant)
            check(abs(self.total+.0003)<1.e-12 and abs(self.motor.total-self.total)<1.e-12,
                  'wrong remaining support budget')
            rec['reserve'] = grant(self.trial.data,instant,step)
        receipt = rec['reserve']
        i = receipt['completed']
        motor = self.motor
        valid,self.failed = not self.failed,True
        check(valid and self.snapshot()==instant and self.trial.commands*2==len(self.events)
              and self.injected and not motor.failed and motor.total==self.total
              and i<3 and 3*step==receipt['authorized_m'] and self.recovered+step<=.0015+1.e-15
              and instant.tick==receipt['start']+6*i and rec['observed'][-1]==receipt['source'],
              'expired reserve or extra travel')
        deltas = smooth.increments(step)
        check(len(deltas)==3,'unexpected support interpolation')
        start = len(motor.events)
        amounts = (step,step*2./3.)
        rows = [dict(kind=arm,step_m=step,applied_m=amount,closures=2,closed=True,accepted=False,
                     readback=False,start=instant.tick,first=start)
                for arm,amount in zip(drive.ARMS,amounts,strict=True)]
        self.events.extend(rows)
        travel = (self.total,)*2 if i==0 else self.total
        goal = tuple(a+b for a,b in zip(travel,amounts,strict=True))
        for v in deltas:
            physical = self.trial.physical()
            check(replace(physical,epoch=instant.epoch)==self.snapshot(),'stale actuator instant')
            travel = lead.transaction(motor,travel,(v,v*2./3.),physical)
        end = self.trial.physical()
        proof = lead.readback(self.initial,self.u,goal,drive.frames(self.w))
        check(not motor.failed and all(abs(x-y)<1.e-15 for x,y in zip(travel,goal,strict=True))
              and end.tick==instant.tick+6 and len(motor.events)==start+6,'unverified reserve waypoint')
        for j,row in enumerate(rows):
            row.update(end=end.tick,last=len(motor.events),accepted=True,readback=True,
                       net_mm=proof['displacement_mm'][j],residual_mm=proof['distance_mm'][j])
            receipt['applied_m'][j] += amounts[j]
        receipt['completed'] += 1
        motor.total = self.total = travel
        self.trial.commands += 1
        self.failed = False
        return self.snapshot()


@contextmanager
def development():
    adapter = SimpleNamespace(frames=drive.frames,readback=final_readback)
    with patch.object(bridge,'Ramp',Ramp),patch.object(bridge,'drive',adapter):
        yield
