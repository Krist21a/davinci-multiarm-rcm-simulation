"""Two fresh, passive no-pull observations at the closed return after the last stroke."""
from math import isfinite
from unittest.mock import patch

import phase4_distal_review as distal
from phase4_distal_review import (chain,check,session,current,script,seal,MODE,prepare,rim,
                                  prior,near,development,optical,use,WORKER)
from s2b_m6a_policy import expected_action

TAGS = chain.tags(3)[-2:]
MEASURE = current.supplement.read
CLOCK = current.supplement.clock
VISIBLE = prior.live


def no_pull(action,e,mad):
    # S2-C v3.6 passive branch only. Never issue a traction correction.
    return (action in ('in_band','overstretch_veto') and type(e) in (float,int) and isfinite(e)
            and type(mad) in (float,int) and isfinite(mad) and 0.<=mad<=.15
            and e<=.12 and expected_action(e,mad)==action)


def permission(event,tick,active):
    check(type(tick) is int and tick in (35,36) and active is False,'not a passive terminal observation')
    reply = event['reply']
    now = reply['current']
    view = current.supplement.source.sensor.visibility.inspect(now)
    m = now['measurement']
    direct = 'adjacent' not in event and 'supplement' not in event
    ok = (direct or event['timing']['functional']) and m['usable'] and len(view['rows'])>=3 and (
          max(view['pairs'].values())>=3 and no_pull(view['action'],view['error'],view['mad']))
    if direct and ok:
        check(m==current.supplement.primary.span(reply,now),'inconsistent direct support')
    return dict(tick=tick,action=m['action'],accepted=bool(ok),requested_m=0.,
                transition=('CONFIRM_SECOND_READ' if tick==35 else 'COMPLETE') if ok else 'HOLD')


def passive(event,tick):
    decision = permission(event,tick,False)
    return dict(event,passive=decision,active_test=event['timing'],
                timing=CLOCK.assess(decision['accepted'],event['timing']['ms']))


def observe(tick):
    def read(*args):
        ref,now,event = MEASURE(*args)
        return ref,now,passive(event,tick)
    return read


def stationary(d):
    cycle = d['cycles']['3']
    before = d['fourth']['guards'][-1]['arms']
    check(len(cycle['actions'])==8 and all(a[p][side]==before[side] for a in cycle['actions']
          for p in ('before','after') for side in session.first.cut.SIDES),'support adjusted in final stroke')


def confirmed(d):
    stationary(d)
    held = d['cycles']['3']['hold']
    ids = []
    for j,k in enumerate(TAGS):
        event,row = held[k],d[k]
        tick = j+35
        check(event['passive']==permission(dict(event,timing=event['active_test']),tick,False)
              and event['passive']['accepted'] and event['timing']['functional']
              and row['consumed'] and row['jaws']==[0.,0.] and row['steps']==560+j
              and row['shutter']['serial']==tick and row['shutter']['stamp']==row['stamp']
              and event['ids'][0]==d['hold']['arrival']['ids'][0],'no passive confirmation')
        ids.append(event['ids'][1])
    a,b = (d[k] for k in TAGS)
    check(len(set(ids+[held[TAGS[0]]['ids'][0]]))==3 and a['digest']!=b['digest']
          and a['q']==b['q'] and abs(b['stamp']-a['stamp']-.05)<1.e-7,'stale support pair')


class Trial(VISIBLE.Trial):
    def observe_chain(self,n,i,model):
        if n!=3 or i<6:
            return super().observe_chain(n,i,model)
        stationary(self.data)
        check(i in (6,7) and self.port.closures==4 and self.port.closed() and self.w.position==33,
              'not on closed terminal return')
        with patch.object(current.supplement,'read',observe(29+i)):
            super().observe_chain(n,i,model)
        if i==7:
            confirmed(self.data)

    def finish(self):
        confirmed(self.data)
        return super().finish()


def worker(out,lua,port,jobs):
    with patch.object(VISIBLE,'Trial',Trial):
        return distal.worker(out,lua,port,jobs)
