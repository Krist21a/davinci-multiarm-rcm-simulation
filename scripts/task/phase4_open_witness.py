"""Image-only corroboration at an open placement. No actuator or geometric truth input."""
import numpy as np

import phase4_symmetric_contour as contour
from phase4_confirmed_rows import (repeat,dual,review,span,source,check,core)
from phase4_common_row_hold import agree,incompatible,identical,paired

KEYS = dual.bridge.chain.tags(2)[:6]
START,END = KEYS[-2:]
PATHS = (*KEYS[:2],START)


def fault(event):
    """Only an isolated apparent narrowing. Any overload or dispersion still vetoes."""
    if event['timing']['functional'] or 'adjacent' not in event:
        return None
    prev = event['adjacent']
    a = event['initial_reply']
    here = prev['reply']['current']
    if (a['current']['measurement']['action']!='missing' or prev['accepted'] or
            prev['anchored']!=dict(here,measurement=span(a,here)) or
            here['measurement']['action'] not in ('in_band','missing')):
        return None
    if 'supplement' in event:
        info = review.original(event)
        if not review.eligible(info):
            return None
        direct = event['supplement']['direct']
        check(paired.verify(event,direct)==event['supplement'],'changed independent measurement')
        return direct
    if (here['measurement']['action']=='in_band' and prev['anchored']['measurement']['action']=='would_pull'
            and event['reply']['current']==prev['anchored']):
        return prev['anchored']
    return None


def reference(views,key):
    return source.select(views[key][:2],source.axes(repeat.CHOICE))


def register(ask,origin,loaded,held,views,current,axis,original):
    """Five previously confirmed observations, three flow paths and a single new shutter."""
    refs = {k:(views[k],held[k]['reply']['current']) for k in KEYS[:-1]}
    check(all(held[k]['timing']['functional'] and held[k]['ids'][0]==original['ids'][0]
              and held[k]['ids'][1]==source.sensor.optics.fingerprint(reference(views,k))
              and item['measurement']['action']=='in_band' for k,(_,item) in refs.items())
          and len({held[k]['ids'][1] for k in refs}|set(original['ids']))==7,
          'unconfirmed source or reused shutter')
    target = fault(original)
    out = dict(usable=False,authority=False,reason='other_branch',ids=original['ids'],
               images=[source.sensor.optics.fingerprint(x) for x in (loaded,views[START],current)])
    if target is None:
        return out
    initial = original['initial_reply']
    events = {k:original if k==START else repeat.READ(ask,origin,reference(views,k),current,True)[2]
              for k in PATHS}
    out.update(reason='insufficient_flow',paths={k:core(v) for k,v in events.items()})
    points = []
    for key,event in events.items():
        check(event['ids']==original['ids'] and event['initial_reply']==initial
              and event['adjacent']['ids']==[held[key]['ids'][1],original['ids'][1]],
              'changed optical pairing')
        info = review.original(event)
        other = [x['action'] for x in info['branches'].values()]
        other.append(event['adjacent']['reply']['current']['measurement']['action'])
        other.append(info.get('previous',{}).get('action','missing'))
        if any(x in ('dispersion','overstretch_veto') for x in other):
            return dict(out,reason='veto')
        candidate = paired.paired(initial['current'],event['adjacent']['reply']['current'])
        candidate['measurement'] = span(initial,candidate)
        points.append(candidate)
    here = points[0]
    rows = here['measurement']['rows']
    if (len(rows)<3 or here['measurement']['action']!='in_band'
            or not all(identical(here,x) for x in points)):
        return out
    past = [q for _,q in refs.values()]
    aligned = agree([*past,here],rows)
    alarm = span(initial,target)
    shared = [i for i in rows if i in alarm['rows']]
    displaced = incompatible(target,[*past,here],shared)
    check(alarm['action']=='would_pull','unproven conflict')
    report = contour.compare((loaded,initial),refs,(current,here),axis)
    ok = bool(aligned and displaced and report['checks']['registered'])
    return dict(out,usable=ok,reason='corroborated' if ok else 'unresolved',current=here,
                aligned=aligned,alarm=alarm,displaced=displaced,registration=report)


def witness(axes,loaded,frame,origins,images,direct,radii):
    """Local support, two width intervals and bilateral wide-field motion on the same frame."""
    report = review.observer.measure(dual.read_pair,axes,loaded,frame,origins,images,direct,radii)
    move = review.peak.observe(origins['restart'][1],images[1],np.asarray(axes['u'],float))
    first,last = report['pairs']['park']['images'],report['pairs']['restart']['images']
    ids = first[:3]+last[1:3]+first[-2:]
    status = review.observer.decide(report['local'],report['pairs'],radii)
    stationary = review.peak.screen(move['pairs'],np.asarray(axes['u'],float))
    check(len(set(ids))==7 and move['images']==[ids[4],ids[6]] and not move['authority'] and
          move['negative_controls']==4 and all(move[k]==v for k,v in stationary.items()) and
          all(report[k]==v for k,v in status.items()),'inconsistent movement or width evidence')
    return dict(report=report,movement=move,images=ids,quiet=status['tests']['both'] and stationary['bracket'],
                authority=False)


def corroborated(opened,arrival,optics):
    check(not any(x['authority'] for x in (opened,arrival,optics)) and
          opened['images'][:5]==arrival['images'][:5] and
          optics['images']==[opened['images'][0],opened['images'][5],arrival['images'][5]] and
          len(set(opened['images']+arrival['images']))==9,'reused image or changed references')
    return bool(opened['quiet'] and arrival['quiet'] and optics['usable'])
