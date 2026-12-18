"""A causal reduction of an authorized optical pull at an existing motor readback."""
from math import fsum

from phase4_recovery_confirmation import Recovery as Original
from phase4_recovery_hold import number,require
from phase4_smooth_support import increments


def support(event):
    now = event['reply']['current']
    m = now['measurement']
    return now['mode'],tuple(m['pair']),tuple(m['rows'])


def cutback(steps,current,previous):
    """Choose the closest intact motor prefix to a damped inverse response.

    A prefix of a command is only admissible if the actuator reproduces the exact
    earlier increments. There is no fractional motor step or interpolated image.
    """
    require(0<len(steps)<=4 and all(number(x) and 0.<x<=.00015 for x in steps),'bad nominal request')
    nominal = sum(steps)
    require(nominal<=.0006 and number(current) and current>.12,'not a pull')
    proposal = dict(nominal_m=nominal,secant_m=None,target_m=nominal,micro_m=list(steps))
    if previous is None:
        return proposal
    old,moved = previous
    require(number(old) and old>.12 and number(moved) and 0.<moved<=.0006,'bad optical response')
    if old-current<=.12:
        return proposal
    secant = moved*current/(old-current)
    target = .5*(nominal+min(nominal,secant))
    options = []
    prefix = []
    for delta in steps:
        motor = increments(delta)
        for n in range(1,len(motor)+1):
            portion = delta if n==len(motor) else fsum(motor[:n])
            if increments(portion)==motor[:n]:
                chosen = [*prefix,portion]
                length = sum(chosen)
                options.append((abs(length-target),length,chosen))
        prefix.append(delta)
    _,requested,chosen = min(options)
    require(0.<requested<=nominal and tuple(v for x in chosen for v in increments(x))==
            tuple(v for x in steps for v in increments(x))[:sum(len(increments(x)) for x in chosen)],
            'not a complete prefix')
    return dict(proposal,secant_m=secant,target_m=target,micro_m=chosen)


class Recovery(Original):
    """Preserve all existing observation, veto, time, confirmation and movement gates."""
    def __init__(self,anchor,initial):
        super().__init__(anchor,initial)
        self.feedback = self.awaiting = None

    def consume(self,event,before,after):
        answer = super().consume(event,before,after)
        if answer['transition']!='RECOVER_TENSION':
            self.feedback = None
            return answer
        self.stopped = True
        key = support(event)
        value = answer['e_out_mm']
        last = self.feedback[1:] if self.feedback and self.feedback[0]==key else None
        image,amount,nominal = self.pending
        proof = cutback(nominal,value,last)
        chosen = tuple(proof['micro_m'])
        requested = amount if chosen==nominal else sum(chosen)
        require(0.<requested<=amount and self.travel+requested<=.0015+1.e-15,'larger optical request')
        self.pending = image,requested,chosen
        self.awaiting = key,value,requested
        self.stopped = False
        return dict(answer,requested_m=sum(chosen),micro_m=list(chosen),feedback=proof)

    def execute(self,decision,instant,move_pair):
        super().execute(decision,instant,move_pair)
        self.feedback,self.awaiting = self.awaiting,None
