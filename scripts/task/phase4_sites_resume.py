"""Cutter opening with two independently remeasured, stationary post-cut support references."""
from time import perf_counter_ns

import numpy as np

import phase4_approach_resume as old
import phase4_return_sites as sites
from phase4_approach_resume import (live,stationary,check,prior,repeat,optics,envelope,identities,
                                    RETURNS,END,TAGS,ANCHORS,APPROACH)

CLOSED = APPROACH[:2]
OPEN = APPROACH[2:]


def references(pooled,returns,anchors,initial):
    return dict(arrival=initial,third_arrival=pooled[-1]['reply']['current'],
                **{k:v[1]['reply']['current'] for k,v in {**returns,**anchors}.items()})


def prepare(refs,closed):
    """Determine site change before opening. Both returns must confirm it, then stay put."""
    check(tuple(refs)==sites.guard.BASES and tuple(closed)==CLOSED,'wrong preparation')
    rows = refs[RETURNS[1]]['measurement']['rows']
    if not all(refs[j]['measurement']['rows']==rows for j in (*RETURNS,END,*ANCHORS)):
        return None
    def sample(r):
        return sites.points(r)[np.asarray(rows)-4]
    def motion(a,b):
        return sites.site.motion(sample(refs[a]),sample(refs[b]))
    jump = [motion(END,j) for j in RETURNS]
    still = motion(*RETURNS)
    if not (still and still['every'] and all(x and x['median_mm'][0]>.12 for x in jump)):
        return None
    ids = []
    for k,(frame,event) in closed.items():
        v = event['history_check']
        check(v['accepted'] and v['result']['accepted'] and event['timing']['functional']
              and v['assessment']['accepted'] and event['reply']['current']==v['result']['current']
              and identities(frame)==(v['result']['images'][-1],event['ids'][1]),'unbound closed view')
        ids.append(v['result']['images'][-1])
    check(len(set(ids))==2,'reused closed frame')
    return dict(rows=rows,images=ids,jump=jump,still=still,authority=False)


def historical(proof):
    """Do not count a quantized long-range peak as evidence of stationarity."""
    rim,normal = proof['rim'],proof['normal']
    old_bound = envelope.verify(rim,normal)
    flat = len(normal['common'])>=3 and all(r['verdict']['tests']['normal'] for r in normal['comparisons'])
    bands = all(len(v)>=3 for v in rim['votes']['shared'].values())
    px = rim['pitch']/rim['scale']
    metrics = [r['distances'] for v in rim['levels'].values() for seq in v.values() for r in seq]
    # Definite excessive motion at either old epoch always vetoes. Even ambiguous cases
    # require two full recent envelopes, all absolute 3D fits, plus six wide motion witnesses.
    ok = bool(flat and bands and metrics and all(d and d['mean']*px<=.12 and
              (d['peak']-1.)*px<=.12 for d in metrics))
    return dict(full=old_bound,flat=flat,bands=bands,not_contradicted=ok)


def compatible(proof):
    """Only the pre-cut proxy may have lost correspondence. No new recovery or veto reversal."""
    long = proof['extra']
    loc = long['local']
    test = proof['result']
    if not (loc.get('current') and all(loc.get(k) for k in ('visible','identity','contours','agree')) and
            all(x['accepted'] for x in long['spans'].values()) and test.get('available') and
            test['separate'] and test['visible'] and test['aligned'] and all(test['agreed'].values())):
        return False
    if not optics.agreement.agreed(sites.points(test['current']),sites.points(loc['current']),test['rows']):
        return False
    for m in (loc['summary'],loc['direct']):
        if not m or m['mm'] is None and m['distinct']:
            return False
        if m['mm'] is not None and (abs(m['mm'][0])>.12 or m['mm'][1]<-.12 or max(m['mad'])>.15):
            return False
    for k,w in [*test['widths'].items(),*zip(('arrival',END),loc['widths'],strict=True)]:
        if (w['rows']!=test['rows'] or w['pair']!=[1,14] or not w['usable'] or
                (w['action']!='in_band' and not (k==END and w['action']=='would_pull'))):
            return False
    # Check every comparable history even when a pre-cut support was not comparable.
    widths = {k:w for k,w in test['widths'].items() if k!=END}
    series = sites.guard.history.history(widths,test['rows'])
    values = np.asarray(list(series.values()))
    i,j = np.triu_indices(values.shape[1],1)
    return bool(sites.guard.margins(values)['bounded'] and
                sites.guard.margins(values[:,i]-values[:,j])['bounded'])


def corroborated(proof,pair):
    """Even the flagged legacy measurements must agree with each new estimate within one band."""
    loc = proof['extra']['local']
    if not pair['accepted'] or not loc.get('current') or not proof['result'].get('available'):
        return False
    views = [loc['summary']['mm'],loc['direct']['mm']]
    for k in (END,'arrival'):
        stale = [v[0 if k=='arrival' else 1] for v in views if v is not None]
        stale.append(proof['result']['widths'][k]['e_out_mm'])
        for fit in pair['pair'].values():
            if not all(abs(v-fit['widths'][k]['e_out_mm'])<=.12 for v in stale):
                return False
    return True


def reconstruct(pooled,returns,anchors,closed,arrays,before,hd,ready):
    previous = before['history_check']
    raw = dict(previous['shadow'],timing=dict(functional=False))
    check(hd in OPEN and prior.missing(raw) and previous['extra'] and
          previous['extra']['shadow']==previous['shadow'] and not previous['authority']
          and previous['accepted']==before['timing']['functional'],'wrong primary observation')
    refs = references(pooled,returns,anchors,before['initial_reply'])
    check(ready and prepare(refs,closed)==ready,'unverified pre-opening change')
    frames = [closed[k][0] for k in CLOSED]
    rim = envelope.observe(frames,arrays,pooled[1])
    normal = envelope.surface.observe(frames,arrays,pooled[1])
    stable = envelope.verify(rim,normal)
    past = [historical(x) for x in (previous['extra'],previous)]
    preserved = compatible(previous)
    test = sites.observed_pair({k:returns[k][0] for k in RETURNS},arrays,refs)
    agreement = corroborated(previous,test)
    current = sites.current(test,raw['supplement']['direct'],refs)
    check(rim['images']==[*ready['images'],previous['rim']['images'][-1]] and
          all(r['images']==[previous['extra']['rim']['images'][i],rim['images'][-1]]
          and r['rows']==ready['rows'] for i,r in enumerate(test['pair'].values())),
          'unmatched support exposures')
    aligned = False
    spans = {}
    if current:
        aligned = all(optics.agreement.agreed(sites.points(current),sites.points(y),ready['rows'])
                      for y in (previous['extra']['local'].get('current'),previous['result'].get('current'))
                      if y is not None)
        spans = {k:optics.support.primary.span(v[1]['reply']['current'],current) for k,v in closed.items()}
    ok = bool(stable and preserved and agreement and all(v['not_contradicted'] for v in past) and aligned and
              current and all(v['action']=='in_band' and v['rows']==ready['rows'] for v in spans.values()))
    return dict(shadow=live.active.core(before),ready=ready,rim=rim,normal=normal,stable=stable,
                past=past,preserved=preserved,corroborated=agreement,test=test,current=current,aligned=aligned,
                spans=spans,accepted=ok,authority=False)


def measure(seq,ask,reference,previous,arrays,eligible):
    start = perf_counter_ns()
    ref,now,event = old.measure(seq,ask,reference,previous,arrays,eligible)
    i = seq.index-1
    if i==0:
        seq.closed_pair = {}
        seq.ready = None
    if i in (10,11) and event.get('history_check',{}).get('accepted') and event['timing']['functional']:
        seq.closed_pair[TAGS[i-8]] = arrays,event
        if i==11 and tuple(seq.closed_pair)==CLOSED:
            refs = references(seq.pooled,seq.returns,seq.anchors,event['initial_reply'])
            seq.ready = prepare(refs,seq.closed_pair)
    if i not in (12,13) or not seq.ready or 'history_check' not in event:
        return ref,now,event
    proof = reconstruct(seq.pooled,seq.returns,seq.anchors,seq.closed_pair,arrays,event,TAGS[i-8],seq.ready)
    initial = event['initial_reply']
    raw = proof['shadow']['history_check']['shadow']
    out = dict(raw,site_check=proof)
    if proof['accepted']:
        out = dict(ids=event['ids'],initial_reply=initial,reply=dict(initial,current=proof['current']),
                   site_check=proof)
    out['timing'] = repeat.clock.assess(proof['accepted'],(perf_counter_ns()-start)*1.e-6)
    return ref,now,out


def decision(d,hd,item):
    axis = d['observations']['arrival']['call']['result']['u']
    check(tuple(item['closed'])==CLOSED,'missing pre-opening witness')
    ok = [stationary.stable(x,[d['dual_'+j]['digest'] for j in (k,hd)],axis) for k,x in item['closed'].items()]
    return bool(old.decision(d,hd,item) and all(ok))


def observe(d,frames,loaded,hd,models):
    old.verify(d)
    stationary.verify(d)
    live.signed.verified(d)
    axes = d['observations']['arrival']['call']['result']
    wide = 'dual_'+hd
    event = d['cycles']['3']['hold'][hd]
    proof = event['site_check']
    a,b = [d[k] for k in CLOSED]
    check(hd in OPEN and all(d[j]['consumed'] and d['history_evidence'][j]['accepted'] for j in CLOSED)
          and a['steps']+1==b['steps'] and a['q']==b['q'] and a['jaws']==b['jaws']==[0.,0.]
          and abs(b['stamp']-a['stamp']-.05)<1.e-7 and stationary.bound(d,ANCHORS[-1])==ANCHORS[0]
          and event['timing']['functional'] and d[hd]['consumed']
          and identities(loaded)==(axes['digest'],event['ids'][0])
          and identities(frames[hd])==(d[hd]['digest'],event['ids'][1])
          and d[hd]['steps']==d[wide]['steps']==d[RETURNS[-1]]['steps']+live.bridge.chain.STEPS[TAGS.index(hd)]
          and d[wide]['hd']==hd and d[wide]['stamp']==d[hd]['stamp'] and d[wide]['paired_digest']==d[hd]['digest']
          and proof['rim']['images']==[d[k]['digest'] for k in (*CLOSED,hd)]
          and proof['accepted'] and proof['test']['accepted'] and proof['preserved']
          and envelope.verify(proof['rim'],proof['normal']) and event['reply']['current']==proof['current'],
          'unconfirmed opening')
    pair = live.fixed.measure_pair(d,frames,loaded,hd,models)
    def motion(keys):
        return {k:optics.peak.observe(frames['dual_'+k],frames[wide],np.array(axes['u'])) for k in keys}
    record = dict(pair=pair,stationary=motion(RETURNS),approach=motion(ANCHORS),closed=motion(CLOSED),authority=False)
    return dict(record,accepted=decision(d,hd,record))


def verify(d):
    held = d['cycles']['3']['hold']
    log = d.get('site_evidence',{})
    check([k for k in OPEN if k in held and 'site_check' in held[k]]==list(log),'missing open evidence')
    for k,item in log.items():
        check(d[k]['consumed'] and held[k]['site_check']['accepted'] and held[k]['timing']['functional']
              and item['accepted'] and item['clock']['functional'] and decision(d,k,item),'unverified open motion')


class Trial(old.Trial):
    def observe_chain(self,n,i,model):
        start = perf_counter_ns()
        super().observe_chain(n,i,model)
        if n!=3 or TAGS[i] not in OPEN:
            return
        d,hd = self.data,TAGS[i]
        if 'site_check' not in d['cycles']['3']['hold'][hd]:
            return
        def fixed():
            check(not self.port.closed() and self.port.closures==3,'changed scissors')
            return self.ensure(n,live.bridge.chain.STEPS[i],i+1,i-1)
        before = fixed()
        log = d.setdefault('site_evidence',{})
        check(hd not in log,'repeated shutter')
        models = self.batch['binding']['dual_confirmation']['return_models']
        item = log[hd] = observe(d,self.open_images,self.loaded_work,hd,models)
        item['clock'] = repeat.clock.assess(item['accepted'],(perf_counter_ns()-start)*1.e-6)
        print('open site confirmation',hd,item['accepted'],flush=True)
        check(item['accepted'] and fixed()==before,'wide site confirmation refused')
        verify(d)

    def execute(self,n,i):
        if n==3:
            verify(self.data)
        return super().execute(n,i)
