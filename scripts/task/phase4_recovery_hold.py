"""Closed, parked optical support recovery in stepped P1 development simulations only."""
from dataclasses import dataclass
import math
from statistics import median

from phase4_stationary_clock import assess
from s2b_m6a_policy import expected_action


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def number(x):
    return type(x) in (int,float) and math.isfinite(x)


def digest(x):
    return type(x) is str and len(x)==64 and all(c in '0123456789abcdef' for c in x)


@dataclass(frozen=True)
class Instant:
    """Bound by the host before exposure and checked again after the sensor reply."""
    epoch: int
    tick: int
    stamp: float
    sensor: int
    closed: bool
    parked: bool
    closures: int


def observed(event):
    """Only a direct measurement against the original loaded frame may request movement."""
    require('adjacent' not in event and 'supplement' not in event,'indirect recovery input')
    now = event['reply']['current']
    m = now['measurement']
    rows,a,b = m['rows'],m['ref_mm'],m['cur_mm']
    require(m['usable'] is True and 3<=len(rows)==len(a)==len(b)<=4
            and all(type(i) is int and 4<=i<=7 for i in rows) and rows==sorted(set(rows))
            and m['pair'] in ([1,22],[1,14],[9,22]),'insufficient optical span')
    key = '-'.join(map(str,m['pair']))
    lo,hi = (14.,28.) if key=='1-22' else (8.,18.)
    require(len(rows)<=now['facts']['pairs'][key]<=4 and all(number(x) and lo<=x<=hi for x in a+b),
            'unobserved optical span')
    differences = [x-y for x,y in zip(a,b,strict=True)]
    error = median(differences)
    mad = median(abs(x-error) for x in differences)
    require(number(m['e_out_mm']) and number(m['MAD_out_mm']) and error==m['e_out_mm']
            and mad==m['MAD_out_mm'] and mad<=.15 and m['action']==expected_action(error,mad),
            'inconsistent support observation')
    return m['action'],error,mad


class Recovery:
    """One hold following the second return. No task label, geometry or structural input."""
    def __init__(self,anchor,initial):
        require(digest(anchor) and type(initial) is Instant and initial.closures==2
                and initial.closed is True and initial.parked is True and number(initial.stamp)
                and all(type(k) is int and k>=0 for k in (initial.tick,initial.epoch,initial.sensor)),
                'invalid initial snapshot')
        self.last = initial
        self.anchor = anchor
        self.seen = {anchor}
        self.updates = self.confirmations = 0
        self.travel = 0.
        self.pending = None
        self.done = self.stopped = False
        self.timely = True

    def consume(self,event,before,after):
        valid,self.stopped = not self.stopped,True
        require(valid and self.pending is None and type(before) is type(after) is Instant
                and before==after and before.closed is before.parked is True and before.closures==2
                and before.sensor==self.last.sensor and type(before.epoch) is type(before.tick) is int
                and before.epoch==self.last.epoch and before.tick>self.last.tick
                and number(before.stamp) and before.stamp>self.last.stamp,'stale or moving snapshot')
        ref,image = event['ids']
        require(ref==self.anchor and digest(image) and image not in self.seen,'changed or reused frame')
        action,e,mad = observed(event)
        clock = assess(True,event['timing']['ms'])
        self.timely &= clock['timely_200_ms']
        self.last = before
        self.seen.add(image)
        steps = ()
        if action=='would_pull':
            self.confirmations = 0
            require(self.updates<4 and self.travel<.0015,'support budget exhausted')
            amount = min(.001*1.5*e,.0006,.0015-self.travel)
            n = math.ceil(amount/.00015)
            steps = (amount/n,)*n
            self.pending = (image,amount,steps)
            transition = 'RECOVER_TENSION'
        else:
            require(action=='in_band' or (action=='overstretch_veto' and self.updates==0),
                    'overstretch after active recovery')
            self.confirmations += 1
            self.done = self.confirmations==2
            transition = 'COMPLETE' if self.done else 'CONFIRM_SECOND_READ'
        self.stopped = self.done
        return dict(transition=transition,digest=image,action=action,e_out_mm=e,MAD_out_mm=mad,
                    micro_m=list(steps),requested_m=sum(steps),clock=clock,all_timely_200_ms=self.timely)

    def execute(self,decision,instant,move_pair):
        """Spend a request once. The host must check both arm readbacks before acknowledging a pair."""
        valid,self.stopped = not self.stopped,True
        require(valid and self.pending is not None and instant==self.last,'expired support command')
        (image,amount,steps),self.pending = self.pending,None
        require(decision['digest']==image and decision['transition']=='RECOVER_TENSION'
                and decision['micro_m']==list(steps) and decision['requested_m']==sum(steps),
                'changed support command')
        for step in steps:
            now = move_pair(step,self.last)
            require(type(now) is Instant and now.epoch==self.last.epoch+1 and now.tick>self.last.tick
                    and type(now.epoch) is type(now.tick) is int and now.sensor==instant.sensor
                    and number(now.stamp) and now.stamp>self.last.stamp and now.closures==2
                    and now.closed is now.parked is True,'missing protected bilateral receipt')
            self.last = now
        self.travel += amount
        self.updates += 1
        self.stopped = False
