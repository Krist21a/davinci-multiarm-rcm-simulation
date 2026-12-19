"""Stationary visual confirmation after a dual-authorized return. Simulation study only."""
from contextlib import contextmanager
from unittest.mock import patch

import phase4_direction_pair_reader as vision
import phase4_open_registered as control
import phase4_dual_confirmation_v2 as dual
from phase4_dual_confirmation import match as baseline, confirmed as original, check

RADII = {"jaw_texture":0.06661622988129924,"wide_texture":0.1423141939973379,"wide_outline":0.16494269687909507}
LIMITS = [-0.05845856412937145,0.030652009294417]


def decide(history,event,view):
    """The only inputs are earlier optical decisions, paired views and the local request."""
    seq = [*history,(event,view)]
    stream = []
    for _,v in seq:
        values = {k:v['measurements'][k]['mm'] for k in vision.interval.SOURCES}
        check(len(v['images'])==5 and v['images'][:3]==view['images'][:3]
              and len(set(v['images']))==5 and v['uncertainty']==vision.interval.screen(values,RADII),
              'unbound return observation')
        stream.append((v['images'][-2:],values))
    reading = vision.causal(stream,RADII,LIMITS)[-1]
    keep = baseline(event,view)
    prior = history[-1][0] if history else None
    pending = bool(prior and prior['transition']=='CONFIRM_SECOND_READ'
                   and not baseline(*history[-1]))
    stationary = bool(event and event['action']=='in_band' and event['requested_m']==0.
                      and not event['micro_m'])
    first = bool(stationary and event['transition']=='CONFIRM_SECOND_READ' and prior
                 and prior['transition']=='RECOVER_TENSION' and baseline(*history[-1])
                 and reading['fresh']['added'])
    again = bool(pending and stationary and event['transition']=='COMPLETE'
                 and reading['stationary'] and reading['repeat']['label']=='quiet')
    return dict(reading=reading,baseline=keep,pending=pending,initial=first,repeat=again,
                accepted=again if pending else keep or first)


def reconstruct(d):
    rows = d['dual_evidence']
    check(list(rows)==list(d['return_checks'])==d['recovery']['observed'],'missing receipt')
    history = []
    for key,row in rows.items():
        event = d[key].get('decision')
        proof = decide(history,event,row['view'])
        check(proof==d['return_checks'][key] and proof['accepted']==row['accepted']
              and (proof['accepted'] or key==next(reversed(rows))),'changed decision or motion after stop')
        history.append((event,row['view']))
    return history


def verified(d):
    """Validate original frame, pose, ordering and local requirements for the final pair."""
    history = reconstruct(d)
    check(len(history)>=2 and all(x['accepted'] for x in d['return_checks'].values()),'unverified restart')
    def replay(event,view):
        return any(event==e and view==v for e,v in history[-2:])
    with patch.object(dual.original,'match',replay):
        original(d)


@contextmanager
def development():
    with patch.object(dual,'confirmed',verified),patch.object(dual.original,'confirmed',verified):
        yield


class Trial(control.Trial):
    def expose_support(self,i,policy,measure):
        d = self.data
        receipts = d.setdefault('return_checks',{})
        check(len(receipts)==i and (not i or all(x['accepted'] for x in receipts.values())),
              'invalid exposure after a refusal')
        def evaluate(event,view):
            prior = [(d[k].get('decision'),v['view']) for k,v in d['dual_evidence'].items()]
            k = 'recovery_'+str(i)
            check(len(prior)==i and k not in receipts and d[k].get('decision')==event,
                  'wrong local observation')
            item = receipts[k] = decide(prior,event,view)
            if item['pending']:
                before = d['recovery_'+str(i-1)]
                check(d[k]['arms']==before['arms'] and d[k]['steps']==before['steps']+1,
                      'motion during stationary confirmation')
            print('return confirmation',i,item['baseline'],item['accepted'],flush=True)
            return item['accepted']
        with patch.object(dual,'match',evaluate):
            return super().expose_support(i,policy,measure)
