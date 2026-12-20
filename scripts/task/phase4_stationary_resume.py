"""Fresh native surface on the same bearings, only for a missing stationary fourth repeat."""
from time import perf_counter_ns

import numpy as np

import phase4_rim_resume as live
import phase4_stationary_rays as rays
from phase4_rim_resume import TAGS,RETURNS,END,check,identities,prior,repeat,optics,envelope

LOCAL,OBSERVE,VERIFY = live.local_check,live.observe,live.verify
PAIRS = {TAGS[1]:TAGS[0],TAGS[3]:TAGS[2]}


def unavailable(proof):
    """Never override a usable surface, a contradictory span or a motion veto."""
    o = proof['local']
    summary = o['summary']
    if proof['accepted'] or o['accepted'] or o['current'] is not None or not summary or summary['distinct']:
        return False
    if not envelope.verify(proof['rim'],proof['normal']) or not o['direct'] or (
            o['direct']['distinct'] and not o['direct']['normal']):
        return False
    if summary['mm'] is not None and (max(map(abs,summary['mm']))>.12 or max(summary['mad'])>.15):
        return False
    return bool(len(o['stations'])>=3 and all((m['match']['accepted'] and m['mm'] is not None
                or m['match']['forward'] is None) and (m['agreement_px'] is None or m['agreement_px']<=1.)
                for m in o['stations']))


def supplement(pooled,returns,arrays,old,proof,tag,first):
    if tag not in PAIRS or not first or not unavailable(proof):
        return proof
    hd = PAIRS[tag]
    name,frame,earlier = first
    check(hd==name and prior.missing(old) and earlier['timing']['functional']
          and earlier['rim_check']['accepted'] and earlier['rim_check']['local']['accepted']
          and earlier['rim_check']['images'][:-1]==proof['images'][:-1] and
          earlier['ids'][0]==old['ids'][0] and identities(frame)==(
              earlier['rim_check']['images'][-1],earlier['ids'][1])
          and identities(arrays)==(proof['images'][-1],old['ids'][1]) and
          old['adjacent']['ids']==[earlier['ids'][1],old['ids'][1]],'unbound stationary pair')
    refs = {'arrival':old['initial_reply'],END:pooled[-1]['reply']['current'],
            **{k:returns[k][1]['reply']['current'] for k in RETURNS},hd:earlier['reply']['current']}
    direct = old['supplement']['direct']
    result = rays.observe(frame,arrays,refs,direct)
    check(result['rows']==proof['local']['rows']==earlier['rim_check']['local']['rows'] and
          result['images']==[earlier['rim_check']['images'][-1],proof['images'][-1]],'different rows')
    rec = dict(proof,stationary_rays=result,prior_tag=hd)
    if result['accepted']:
        weights = result['widths']
        spans = {k:dict(width=weights[k],accepted=True) for k in RETURNS}
        here = result['current']
        check(here['measurement']==optics.support.primary.span(refs['arrival'],here)
              and here['measurement']['action']=='in_band','different loaded support')
        complete = dict(method='stationary_rays',current=here,rows=result['rows'],accepted=True,
                        widths=[weights[k] for k in ('arrival',END)],images=result['images'],authority=False)
        rec.update(local=complete,transport=proof['local'],spans=spans,accepted=True)
    return rec


def measure(seq,ask,reference,previous,arrays,eligible):
    start = perf_counter_ns()
    ref,now,old = live.measure(seq,ask,reference,previous,arrays,eligible)
    i = seq.index-1
    if i==0:
        seq.stationary_ref = None
    if i in (8,10):
        seq.stationary_ref = None
        if old.get('rim_check',{}).get('accepted') and old['timing']['functional']:
            seq.stationary_ref = TAGS[i-8],arrays,old
    if i not in (9,11) or 'rim_check' not in old or not seq.stationary_ref:
        return ref,now,old
    original = old['rim_check']
    item = supplement(seq.pooled,seq.returns,arrays,old,original,TAGS[i-8],seq.stationary_ref)
    seq.stationary_ref = None
    if item is original:
        return ref,now,old
    event = dict(old,rim_check=item)
    if item['accepted']:
        initial = old['initial_reply']
        event = dict(ids=old['ids'],initial_reply=initial,rim_check=item,
                     reply=dict(initial,current=item['local']['current']))
    event['timing'] = repeat.clock.assess(item['accepted'],(perf_counter_ns()-start)*1.e-6)
    return ref,now,event


def bound(d,hd):
    key = PAIRS[hd]
    a,b = d[key],d[hd]
    previous = d['rim_evidence'][key]
    check(a['steps']+1==b['steps'] and abs(b['stamp']-a['stamp']-.05)<1.e-7 and a['consumed']
          and a['q']==b['q'] and a['jaws']==b['jaws'] and previous['accepted'] and previous['clock']['functional']
          and previous['pair']['view']['images'][-2:]==[a['digest'],d['dual_'+key]['digest']]
          and live.decision(previous,live.signed.reconstruct(d)),'unverified prior stationary view')
    return key


def stable(test,ids,axis):
    check(test['images']==ids and not test['authority'] and test['negative_controls']==4 and
          np.array_equal(test['axis'],axis) and all(test[k]==v for k,v in
          optics.peak.screen(test['pairs'],np.asarray(axis)).items()),'unbound adjacent wide views')
    return test['bracket']


def observe(d,frames,loaded,hd,models):
    prior_view = OBSERVE(d,frames,loaded,hd,models)
    evidence = d['cycles']['3']['hold'][hd]['rim_check']
    if 'stationary_rays' not in evidence:
        return prior_view
    key = bound(d,hd)
    a,b = 'dual_'+key,'dual_'+hd
    rays_read = evidence['stationary_rays']
    check(rays_read['accepted'] and rays_read['images']==[d[key]['digest'],d[hd]['digest']] and
          evidence['prior_tag']==key and rays_read['current']==evidence['local']['current'],'unpaired rays')
    axis = d['observations']['arrival']['call']['result']['u']
    test = optics.peak.observe(frames[a],frames[b],np.array(axis))
    quiet = stable(test,[d[a]['digest'],d[b]['digest']],axis)
    return dict(prior_view,adjacent_wide=test,accepted=bool(prior_view['accepted'] and quiet))


def verify(d):
    VERIFY(d)
    for hd,r in d.get('rim_evidence',{}).items():
        proof = d['cycles']['3']['hold'][hd]['rim_check']
        check(('adjacent_wide' in r)==('stationary_rays' in proof),'missing stationary decision')
        if 'adjacent_wide' in r:
            key = bound(d,hd)
            check(proof['stationary_rays']['accepted'] and stable(r['adjacent_wide'],
                  [d['dual_'+j]['digest'] for j in (key,hd)],d['observations']['arrival']['call']['result']['u']),
                  'movement between confirmations')
