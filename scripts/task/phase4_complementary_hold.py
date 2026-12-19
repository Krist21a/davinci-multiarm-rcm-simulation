"""Correspondence checks for a fixed camera and confirmed approach. No actuation or geometry labels."""
from itertools import combinations
import numpy as np

import phase4_static_review as review
import phase4_occluded_support as paired
from phase4_return_wall import ray
from phase4_hold_adjacent import span,check,source

ANCHORS = ('third_near','third_confirm')


def agree(views,rows):
    """Every view must see every row at a distinct station within the existing one-pixel bound."""
    for j in (0,2):
        pixels = []
        for v in views:
            points = v['facts']['xyz']
            if any(points[r-4][j][2]<=0. for r in rows):
                return False
            xy = np.array([ray(points[r-4][j]) for r in rows])
            if len({tuple(q) for q in np.rint(xy)})!=len(rows):
                return False
            pixels.append(xy)
        if any(np.any(np.linalg.norm(a-b,axis=1)>1.) for a,b in combinations(pixels,2)):
            return False
    return True


def incompatible(direct,views,rows):
    """A common measured row is demonstrably not the same image landmark across all paths."""
    out = []
    for r in rows:
        p = direct['facts']['xyz'][r-4][0]
        if p[2]>0.:
            delta = [float(np.linalg.norm(ray(p)-ray(v['facts']['xyz'][r-4][0]))) for v in views]
            if min(delta)>1.:
                out.append(dict(row=r,pixels=delta))
    return out


def track(events,near):
    # Compare only the narrow, previously identified missing-flow conflict. All other
    # outcomes stay in the original controller. An over-stretch or dispersion is final.
    check(list(near)==list(events)==list(ANCHORS),'wrong optical anchors')
    baseline = events[ANCHORS[-1]]
    out = dict(usable=False,complete=False,reason='ineligible',authority=False)
    if not all(review.eligible(review.original(e)) for e in events.values()):
        return out
    first = baseline['initial_reply']
    direct = baseline['supplement']['direct']
    origins = [v['ids'][1] for v in near.values()]
    a,b = baseline['ids']
    check(len(set([a,b,*origins]))==4 and all(len(k)==64 for k in [a,b,*origins]),'repeated exposure')
    references = []
    candidates = []
    for key,event in events.items():
        prior = near[key]
        ref = prior['reply']['current']
        follow = event['adjacent']['reply']['current']
        check(prior['timing']['functional'] and prior['ids'][0]==a and event['ids']==[a,b]
              and event['adjacent']['ids']==[prior['ids'][1],b] and first==event['initial_reply']
              and first['facts']==prior['reply']['facts'] and direct==event['supplement']['direct']
              and paired.verify(event,direct)==event['supplement']
              and ref['measurement']==span(first,ref) and ref['measurement']['action']=='in_band'
              and follow['points']==first['current']['points']==direct['points'],'changed flow provenance')
        # Use only current lifted samples which survived the respective motion and mask tests.
        current = paired.paired(first['current'],follow)
        current['measurement'] = span(first,current)
        references.append(ref)
        candidates.append(current)
    m = candidates[0]['measurement']
    rows = m['rows']
    out.update(reason='incomplete',current=candidates[0])
    if (candidates[0]!=candidates[1] or len(rows)<3 or m['action']!='in_band'
            or not source.sensor.visibility.inspect(candidates[0])['good']):
        return out
    views = [*references,candidates[0]]
    tests = [span(x,y) for x,y in combinations(views,2)]
    out.update(complete=True,reason='unstable',relative=tests)
    if not all(x['rows']==rows and x['action']=='in_band' for x in
               [*tests,*(v['measurement'] for v in references)]) or not agree(views,rows):
        return out
    wrong = incompatible(direct,views,rows)
    return dict(out,usable=bool(wrong),reason='different_landmark' if wrong else 'unexplained',
                incompatible=wrong,ids=[a,*origins,b])


def assess(tracked,report,movement,radii,images):
    evidence = review.observer.decide(report['local'],report['pairs'],radii)
    check(len(images)==len(set(images))==7 and all(report[k]==v for k,v in evidence.items())
          and report['pairs']['park']['images']==[images[i] for i in (0,1,2,5,6)]
          and report['pairs']['restart']['images']==[images[i] for i in (0,3,4,5,6)]
          and movement['images']==[images[4],images[6]] and movement['negative_controls']==4
          and not movement['authority'] and not tracked['authority'],'different source or current images')
    status = review.peak.screen(movement['pairs'],np.asarray(movement['axis']))
    check(all(movement[k]==v for k,v in status.items()),'changed movement evidence')
    ok = tracked['usable'] and evidence['tests']['both'] and status['bracket']
    return dict(local=tracked['usable'],both=evidence['tests']['both'],stationary=status['bracket'],
                consistent=bool(ok),images=images,authority=False)


def consecutive(first,last):
    a,b = first['assessment'],last['assessment']
    check(not a['authority'] and not b['authority'] and a['images'][:5]==b['images'][:5] and
          len(set(a['images']+b['images']))==9,'reused pair or changed reference')
    if not (a['consistent'] and b['consistent']):
        return False
    before,after = (x['tracked'] for x in (first,last))
    check(before['ids'][:3]==after['ids'][:3] and before['ids'][3]!=after['ids'][3]
          and before['usable'] and after['usable'],'changed support references')
    views = [x['current'] for x in (before,after)]
    measured = span(*views)
    return (measured['action']=='in_band' and all(v['measurement']['rows']==measured['rows'] for v in views)
            and agree(views,measured['rows']))
