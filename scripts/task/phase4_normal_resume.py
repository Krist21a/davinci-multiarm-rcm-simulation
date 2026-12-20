"""Guarded third open arrival using a fresh optical estimate only after an isolated missing reading."""
from itertools import product
from time import perf_counter_ns

import phase4_surface_resume as baseline
import phase4_outer_normal as normal
from phase4_surface_resume import TAGS,START,END,active,eye,check,surface,repeat,control

MEASURE,PERMIT = baseline.measure,baseline.permit


def missing(old):
    if not repeat.pending(old):
        return False
    direct = old['supplement']['direct']
    check(eye.paired.verify(old,direct)==old['supplement'],'changed primary measurement')
    original = eye.review.original(old)
    return bool(original['cause']=='missing_only' and all(
        v['action']=='missing' for v in original['branches'].values())
        and original['previous']['action']=='missing')


def consistent(item):
    check(not item['authority'] and not item['near']['authority'] and len(set(item['images']))==7 and
          item['near']['images']==item['images'][:3]+item['images'][-1:],'invalid surface inputs')
    if not item['near']['usable']:
        check(not item['methods'],'unexpected reconstruction')
        return False
    rows = item['near']['rows']
    tests = item['methods']
    check(list(tests)==list(normal.MODES) and all(t['images']==item['images'] and not t['authority']
          for t in tests.values()),'different camera history')
    for mode,test in tests.items():
        if not test['usable']:
            return False
        a = test['estimate']
        check(a['usable'] and not a['authority'] and [s['row'] for s in a['stations']]==rows and
              all(s['spread_px']<=1. and len(s['tests'])==4 and all(
                  v['mode']==mode and v['radius']==r and v['cycle_px']<=1. and v['cycle_mm']<=.12
                  for v,r in zip(s['tests'],normal.fit.RADII*2,strict=True)) for s in a['stations']),
              'inconsistent contour or motion')
        check(len(test['observations'])==len(test['registration'])==5 and all(
            r['raw']==x['measurement'] and r['rows']==rows and r['raw']['action']=='in_band' and
            list(r['comparisons'])==list(TAGS[:-1]) and r['checks']==eye.contour.verdict(r)
            and r['checks']['registered'] and eye.source.sensor.visibility.inspect(x)['good']
            for x,r in zip(test['observations'],test['registration'],strict=True)),'incomplete verification')
    return all(surface.agreed(surface.points(x),surface.points(y),rows) for x,y in
               product(*(v['observations'] for v in tests.values())))


def propose(loaded,axis,held,views,now,old):
    check(missing(old) and list(held)==list(TAGS[:-1]) and
          all(held[k]['timing']['functional'] and held[k]['ids'][0]==old['ids'][0] and
              held[k]['ids'][1]==eye.source.sensor.optics.fingerprint(eye.reference(views,k)) for k in held)
          and all(held[k]['surface_check']['selected'] for k in active.TAGS)
          and old['ids']==[eye.source.sensor.optics.fingerprint(eye.reference({'key':f},'key'))
                            for f in (loaded,now)]
          and old['adjacent']['ids']==[held[START]['ids'][1],old['ids'][1]],'unbound arrival or approach')
    initial = old['initial_reply']
    refs = {k:(views[k],held[k]['reply']['current']) for k in TAGS[:-1]}
    base = loaded,initial
    near = surface.compare(base,list(refs.values())[:2],now,axis)
    fresh = old['supplement']['direct']
    ids = [surface.tracking.fingerprint(f) for f in (loaded,*(q[0] for q in refs.values()),now)]
    if near['usable'] and not all(eye.contour.compatible(v['measurement'],near['rows']) for _,v in refs.values()):
        return None
    methods = {mode:normal.register(base,refs,now,fresh,axis,near,mode)
               for mode in normal.MODES} if near['usable'] else {}
    proof = dict(images=ids,ids=old['ids'],shadow=active.core(old),near=near,methods=methods,authority=False)
    return dict(proof,usable=consistent(proof))


def current(proof):
    # Read the centre of all approach paths of the transverse model only after both models pass.
    check(proof['usable'] and consistent(proof),'unverified support')
    return proof['methods'][normal.MODES[0]]['observations'][-1]


def measure(seq,ask,reference,previous,arrays,eligible):
    start = perf_counter_ns()
    candidate = bool(getattr(seq,'index',0)==5 and getattr(seq,'surface_pair',False))
    ref,now,old = MEASURE(seq,ask,reference,previous,arrays,eligible)
    if not candidate or 'open_check' in old or not missing(old):
        return ref,now,old
    loaded,axis = control.LOADING.get()
    proof = propose(loaded,axis,seq.held,seq.views,arrays,old)
    if proof is None:
        return ref,now,old
    event = dict(old,normal_check=proof)
    if proof['usable']:
        here = current(proof)
        initial = old['initial_reply']
        check(here['measurement']==eye.span(initial,here),'changed reference width')
        event = dict(ids=old['ids'],initial_reply=initial,reply=dict(initial,current=here),normal_check=proof)
    event['timing'] = repeat.clock.assess(proof['usable'],(perf_counter_ns()-start)*1.e-6)
    return ref,now,event


def permit(log,held,hd):
    if not PERMIT(log,held,hd):
        return False
    if hd!=END or 'normal_check' not in held[END]:
        return True
    evidence = held[END]
    proof = evidence['normal_check']
    check('open_check' not in evidence and all(log[k]['check']['consistent'] for k in (START,END))
          and proof['ids']==evidence['ids'] and proof['images'][0]==log[START]['images'][0]
          and proof['images'][-2:]==[log[START]['images'][5],log[END]['images'][5]]
          and evidence['reply']['current']==current(proof),'different local or wide observation')
    return True
