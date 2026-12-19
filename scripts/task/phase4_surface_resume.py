"""Confirm a missing local surface twice at rest before returning to the ordinary stroke."""
from contextlib import contextmanager
from time import perf_counter_ns
from unittest.mock import patch

import phase4_open_registered as control
import phase4_surface_witness as witness
from phase4_surface_witness import signed,check,surface,review
from phase4_open_registered import active,bridge,eye,repeat,TAGS,START,END

FIRST,SECOND = active.TAGS
MEASURE,OPEN,PERMIT = control.measure,control.observe,control.permit


def observation(loaded,axis,views,held,now,old,second):
    anchors = [(views[k],held[k]['reply']['current']) for k in TAGS[:2]]
    check(all(held[k]['timing']['functional'] and old['ids'][0]==held[k]['ids'][0] and
          held[k]['ids'][1]==eye.source.sensor.optics.fingerprint(eye.reference(views,k))
          for k in TAGS[:2]) and old['ids'][0]==eye.source.sensor.optics.fingerprint(
          eye.reference({'base':loaded},'base')) and old['ids'][1]==eye.source.sensor.optics.fingerprint(
          eye.reference({'now':now},'now')),'changed support images')
    matched = surface.compare((loaded,old.get('initial_reply',old['reply'])),anchors,now,axis)
    selected = witness.corroborate(matched,old,[x[1] for x in anchors])
    if selected:
        here = old['supplement']['spans']['initial']
    elif second and old['timing']['functional']:
        here = old['reply']['current']
        info = review.original(old)
        selected = bool(all(t['action'] in ('in_band','missing') for t in info['branches'].values())
                        and surface.agrees_with_flow(matched,here))
    else:
        here = old['reply']['current']
    if selected and second:
        a = held[FIRST]['reply']['current']
        between = eye.span(a,here)
        selected = bool(between['action']=='in_band' and between['rows']==matched['rows']
                        and surface.agreed(surface.points(a),surface.points(here),matched['rows']))
    if selected:
        check(eye.source.sensor.visibility.inspect(here)['good'] and here['measurement']==eye.span(
              old.get('initial_reply',old['reply']),here),'unverified support signal')
    return here,dict(selected=selected,shadow=active.core(old),surface=matched,
                     original=old['timing']['functional'],second=second,authority=False)


def measure(seq,ask,reference,previous,arrays,eligible):
    t0 = perf_counter_ns()
    # An independently confirmed pair can supply the two earlier accepted references to the
    # existing open-arrival registration. No other call path is changed.
    if getattr(seq,'index',0)==5 and getattr(seq,'surface_pair',False):
        ref,now,old = active.measure(seq,ask,reference,previous,arrays,eligible)
        if eye.fault(old) is None:
            return ref,now,old
        check(list(seq.held)==list(TAGS[:5]) and all(seq.held[k]['surface_check']['selected']
              for k in active.TAGS) and seq.held[START]['ids'][1]==eye.source.sensor.optics.fingerprint(previous),
              'missing registered approach')
        loaded,axis = control.LOADING.get()
        proposal = eye.register(ask,ref,loaded,seq.held,seq.views,arrays,axis,old)
        receipt = dict(shadow=active.core(old),proposal=proposal)
        if not proposal['usable']:
            return ref,now,dict(old,open_check=receipt)
        initial = old['initial_reply']
        check(proposal['current']['measurement']==eye.span(initial,proposal['current'])
              and proposal['current']['measurement']['action']=='in_band','invalid registration')
        return ref,now,dict(ids=old['ids'],initial_reply=initial,reply=dict(initial,current=proposal['current']),
                            open_check=receipt,timing=repeat.clock.assess(True,(perf_counter_ns()-t0)*1.e-6))
    ref,now,old = MEASURE(seq,ask,reference,previous,arrays,eligible)
    i = seq.index-1
    if i==0:
        seq.surface_pair = False
    if not (i==2 and witness.missing(old) or i==3 and seq.surface_pair):
        return ref,now,old
    loaded,axis = control.LOADING.get()
    here,proof = observation(loaded,axis,seq.views,seq.held,arrays,old,i==3)
    ok = seq.surface_pair = proof['selected']
    item = dict(old,surface_check=proof,timing=repeat.clock.assess(ok,(perf_counter_ns()-t0)*1.e-6))
    if ok and not proof['original']:
        initial = old['initial_reply']
        item = dict(ids=old['ids'],initial_reply=initial,reply=dict(initial,current=here),
                    surface_check=proof,timing=item['timing'])
    seq.held[TAGS[i]] = item
    return ref,now,item


def evidence(d,images,loaded,hd,direct,radii):
    """The fresh HD and wide exposures are primary. Passive noise repeats never enter a vote."""
    signed.verified(d)
    check(radii==signed.RADII and hd in (FIRST,SECOND,START,END),'unregistered support check')
    last = d['recovery']['observed'][-1]
    wide = 'dual_'+hd
    a = d['observations']['arrival']
    held = d['cycles']['2']['hold'][hd]
    check(d[wide]['paired_digest']==d[hd]['digest']==d[hd]['decision']['digest'] and d[hd]['consumed']
          and d[wide]['steps']==d[hd]['steps'] and d[wide]['stamp']==d[hd]['stamp']
          and held['timing']['functional'] and held['ids'][1]==eye.source.sensor.optics.fingerprint(
              eye.reference(images,hd)),'mismatched current pair')
    value = eye.witness(a['call']['result'],d['hold']['arrival']['reply'],loaded,active.origin_frames(d,images),
                        (images[hd],images[wide]),direct,radii)
    keys = ('second_park',active.dual.key(0),last,d['dual_evidence'][last]['wide'],hd,wide)
    check(value['images']==[a['digest'],*(d[k]['digest'] for k in keys)],'reused primary camera')
    proof = witness.verify_wide(value['report'],value['movement'],signed.reconstruct(d))
    return dict(value,check=proof)


def stationary(log,held,hd):
    keys = (FIRST,SECOND)[:1+int(hd==SECOND)]
    check(hd in keys and list(log)==list(keys),'unexpected stationary check')
    ids = []
    for k in keys:
        vote = log[k]
        proof = held[k]['surface_check']
        image = vote['images']
        check(not (vote['authority'] or vote['check']['authority'] or proof['authority'])
              and image[:5]==log[FIRST]['images'][:5] and image[-2]==proof['surface']['images'][-1]
              and proof['surface']['images'][:3]==held[FIRST]['surface_check']['surface']['images'][:3]
              and proof['second']==(k==SECOND) and proof['selected'] and proof['surface']['usable'],
              'missing or different surface pair')
        ids.extend(image[5:])
    check(len(set(ids+log[FIRST]['images'][:5]))==len(ids)+5,'repeated pair')
    return all(log[k]['check']['consistent'] for k in keys)


def observe(d,images,loaded,hd,direct,radii):
    if 'surface_evidence' not in d:
        return OPEN(d,images,loaded,hd,direct,radii)
    check(hd in (START,END) and stationary(d['surface_evidence'],d['cycles']['2']['hold'],SECOND),
          'unconfirmed placement')
    return evidence(d,images,loaded,hd,direct,radii)


def permit(log,held,hd):
    if 'check' not in log[hd]:
        return PERMIT(log,held,hd)
    check(list(log)==[START,END][:1+int(hd==END)] and all(not x['authority'] and not x['check']['authority']
          for x in log.values()),'missing open proof')
    if not all(x['check']['consistent'] for x in log.values()):
        return False
    if hd==START:
        return True
    check(log[START]['images'][:5]==log[END]['images'][:5] and
          len(set(log[START]['images']+log[END]['images']))==9,'stale open exposure')
    receipt = held[END].get('open_check')
    if not receipt:
        return True
    q = receipt['proposal']
    check(q['ids']==held[END]['ids'] and q.get('current')==held[END]['reply']['current']
          and not q['authority'] and q['images']==[log[START]['images'][0],
          log[START]['images'][5],log[END]['images'][5]],'invalid open registration')
    return q['usable']


@contextmanager
def optics():
    with patch.object(repeat.Sequence,'__call__',measure),patch.multiple(control,observe=observe,permit=permit):
        yield


class Trial(signed.Trial):
    def observe_chain(self,n,i,model):
        if n!=2 or i not in (2,3):
            return super().observe_chain(n,i,model)
        start = perf_counter_ns()
        d = self.data
        with control.loading(self.loaded_work,d['observations']['arrival']['call']['result']):
            super().observe_chain(n,i,model)
        hd = TAGS[i]
        held = d['cycles']['2']['hold']
        proof = held[hd].get('surface_check')
        if not proof:
            check('surface_evidence' not in d,'missing second surface check')
            return
        def fixed():
            check(self.port.closed() and self.port.closures==2,'incorrect cut count')
            return self.ensure(n,bridge.chain.STEPS[i],i+1,2)
        pose = fixed()
        log = d.setdefault('surface_evidence',{})
        check(proof['selected'] and hd not in log,'rejected or repeated support')
        _,direct = repeat.primary.PRIMARY(self.ask_hold,None,self.open_images[hd])
        check(direct['ids'][0]==held[hd]['ids'][1],'unpaired direct support')
        log[hd] = evidence(d,self.open_images,self.loaded_work,hd,direct['reply'],
                           self.batch['binding']['dual_confirmation']['radii'])
        ok = stationary(log,held,hd)
        log[hd]['clock'] = repeat.clock.assess(ok,(perf_counter_ns()-start)*1.e-6)
        print('surface observation',hd,ok,flush=True)
        check(ok and fixed()==pose,'unconfirmed visual support')

    def execute(self,n,i):
        d = self.data
        if n==2 and i==2 and 'surface_evidence' in d:
            log = d['surface_evidence']
            check(stationary(log,d['cycles']['2']['hold'],SECOND) and all(
                  q['clock']['functional'] for q in log.values()) and d[SECOND]['steps']==d[FIRST]['steps']+1,
                  'opening without stationary confirmation')
        return super().execute(n,i)
