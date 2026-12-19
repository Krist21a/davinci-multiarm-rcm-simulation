"""Evaluate missing stationary support. Preserve the raw local and global verdicts."""
from itertools import combinations

import numpy as np

import phase4_surface_consensus as surface
import phase4_signed_reserve as signed
from phase4_open_witness import check,review,paired,span

CHANNELS = signed.vision.interval.SOURCES


def missing(event):
    """Only direct surface absence. A conflict, a motion request or a veto stays binding."""
    if 'supplement' not in event or not paired.missing(event):
        return False
    supplement = event['supplement']
    check(supplement==paired.verify(event,supplement['direct']),'changed supplement')
    info = review.original(event)
    states = {k:x['action'] for k,x in info['branches'].items()}
    return bool(not supplement['accepted'] and states.get('tracked')=='in_band'
                and states.get('surface')=='missing' and states.get('selected')=='missing'
                and all(x in ('missing','in_band') for x in states.values())
                and info['previous']['action'] in ('missing','in_band'))


def corroborate(result,event,anchors):
    if not missing(event) or not result['usable']:
        return False
    here = event['supplement']['spans']['initial']
    check(here['measurement']==span(event['initial_reply'],here),'changed loaded width')
    if not surface.agrees_with_flow(result,here):
        return False
    views = [*anchors,here]
    rows = result['rows']
    return all(m['rows']==rows and m['action']=='in_band'
               and surface.agreed(surface.points(x),surface.points(y),rows)
               for x,y in combinations(views,2) for m in [span(x,y)])


def values(view):
    m = {k:view['measurements'][k]['mm'] for k in CHANNELS}
    check(not view['authority'] and view['missing']==4 and len(view['images'])==5
          and view['uncertainty']==signed.vision.interval.screen(m,signed.RADII),'different width estimate')
    return m


def recheck(history,park):
    """Check the current frame independently against the last authorized return and both stop frames."""
    current = values(park)
    if park['uncertainty']['labels']['combined']!='unresolved' or len(history)<3:
        return False
    prior,first,last = history[-3:]
    if not (all(e is not None for e,_ in (prior,first,last))
            and prior[0]['transition']=='RECOVER_TENSION' and signed.baseline(*prior)
            and signed.decide(history[:-2],*first)['initial'] and signed.decide(history[:-1],*last)['repeat']):
        return False
    ids = [x for v in [*(v for _,v in history),park] for x in v['images'][3:]]
    check(len(set(ids))==len(ids) and all(v['images'][:3]==park['images'][:3] for _,v in history),
          'reused current or changed park reference')
    direction = signed.vision.signed(values(prior[1]),current,signed.RADII,signed.LIMITS)
    return bool(direction['added'] and all(abs(current[k]-m[k])<=.01 for m in
                (values(first[1]),values(last[1])) for k in CHANNELS))


def verify_wide(report,movement,history):
    pair = report['pairs']
    evidence = review.observer.decide(report['local'],pair,signed.RADII)
    status = review.peak.screen(movement['pairs'],np.array(movement['axis']))
    ids = pair['restart']['images']
    check(ids[1:3]==history[-1][1]['images'][3:] and movement['images']==[ids[2],ids[4]]
          and movement['negative_controls']==4 and not movement['authority']
          and all(movement[k]==v for k,v in status.items())
          and all(report[k]==v for k,v in evidence.items()),'unbound wide observation')
    state = evidence['states']['park']
    extra = recheck(history,pair['park'])
    tests = evidence['tests']
    ok = bool(tests['local'] and tests['restart'] and state['stationary'] and status['bracket']
              and (tests['park'] or extra))
    return dict(original=tests,stationary=state['stationary'],bracket=status['bracket'],
                direction=extra,consistent=ok,authority=False)
