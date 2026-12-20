"""A fixed, verified pre-motion reference pair for the cutter-only fourth approach."""
from time import perf_counter_ns

import numpy as np

import phase4_stationary_resume as stationary
import phase4_chord_contrast as guard
from phase4_stationary_resume import live,check,prior,repeat,optics,envelope,identities,rays,RETURNS,END

TAGS = live.bridge.chain.tags(3)
NEAR,CONFIRM = TAGS[:2]
ANCHORS = (NEAR,CONFIRM)
APPROACH = TAGS[2:6]


def distant(proof):
    """Keep raw long-baseline displacement, coverage, surface and readable vetoes."""
    rim,normal = proof['rim'],proof['normal']
    original = envelope.verify(rim,normal)
    coverage = all(len(v)>=3 for v in rim['votes']['shared'].values())
    peaks = [None if x['distances'] is None else x['distances']['peak']*rim['pitch']/rim['scale']
             for levels in rim['levels'].values() for tests in levels.values() for x in tests]
    bound = bool(coverage and peaks and all(p is not None and 0.<=p<=.12 for p in peaks))
    flat = len(normal['common'])>=3 and all(x['verdict']['tests']['normal'] for x in normal['comparisons'])
    o = proof['local']
    if o['current'] is not None:
        consistent = o['accepted'] and all(s['accepted'] for s in proof['spans'].values())
    else:
        v = o['summary']
        consistent = bool(not o['accepted'] and v and not v['distinct'] and o['direct'] and
            (not o['direct']['distinct'] or o['direct']['normal']) and
            (v['mm'] is None or max(map(abs,v['mm']))<=.12 and max(v['mad'])<=.15) and
            len(o['stations'])>=3 and all((m['match']['accepted'] and m['mm'] is not None or
            m['match']['forward'] is None) and (m['agreement_px'] is None or m['agreement_px']<=1.)
            for m in o['stations']))
    return dict(original=original,peaks=peaks,bound=bound,flat=flat,consistent=consistent,
                accepted=bool(bound and flat and consistent))


def reconstruct(pooled,returns,anchors,arrays,old,hd):
    check(hd in APPROACH and list(anchors)==list(ANCHORS) and prior.missing(old)
          and not old['timing']['functional'],'not an eligible missing observation')
    loaded,axes,arrival,held = pooled
    long = old.get('rim_check')
    if long is None:
        long = stationary.LOCAL(pooled,returns,arrays,old)
    check(not long['accepted'] and 'stationary_rays' not in long and
          long['shadow']==live.active.core({k:v for k,v in old.items() if k!='rim_check'}),
          'different original rejection')
    refs = {'arrival':old['initial_reply'],END:held['reply']['current'],
            **{k:returns[k][1]['reply']['current'] for k in RETURNS}}
    frames = []
    for k,(frame,event) in anchors.items():
        rec = event['rim_check']
        check(event['timing']['functional'] and rec['accepted'] and rec['local']['accepted']
              and rec['images'][:-1]==long['images'][:-1] and event['ids'][0]==old['ids'][0]
              and identities(frame)==(rec['images'][-1],event['ids'][1]) and
              rec['local']['current']==event['reply']['current'],'invalid reference')
        refs[k] = event['reply']['current']
        frames.append(frame)
    confirmed = anchors[CONFIRM][1]['rim_check']
    check(confirmed['prior_tag']==NEAR and confirmed['stationary_rays']['accepted'] and
          confirmed['stationary_rays']['current']==refs[CONFIRM] and
          confirmed['stationary_rays']['images']==[anchors[k][1]['rim_check']['images'][-1] for k in ANCHORS]
          and identities(arrays)==(long['images'][-1],old['ids'][1]),'unpaired reference')
    rim = envelope.observe(frames,arrays,axes)
    normal = envelope.surface.observe(frames,arrays,axes)
    stable = envelope.verify(rim,normal)
    result = rays.observe(frames[-1],arrays,refs,old['supplement']['direct'])
    check(result['images']==rim['images'][1:] and rim['images'][:-1]==confirmed['stationary_rays']['images']
          and result['rows']==confirmed['local']['rows']==long['local']['rows'],'unmatched exposure')
    distance = distant(long)
    consistent = False
    assessment = None
    if result['accepted']:
        here = result['current']
        check(here['measurement']==optics.support.primary.span(refs['arrival'],here)
              and here['measurement']['action']=='in_band','changed loading')
        assessment = guard.evaluate(guard.history.history(result['widths'],result['rows']))
        other = long['local']['current']
        consistent = other is None or optics.agreement.agreed(optics.points(here),optics.points(other),result['rows'])
    accepted = bool(stable and distance['accepted'] and consistent and assessment and assessment['accepted'])
    return dict(shadow=live.active.core(old),extra=long if 'rim_check' not in old else None,
                distance=distance,rim=rim,normal=normal,stable=stable,result=result,consistent=consistent,
                assessment=assessment,accepted=accepted,authority=False)


def measure(seq,ask,reference,previous,arrays,eligible):
    start = perf_counter_ns()
    ref,now,old = stationary.measure(seq,ask,reference,previous,arrays,eligible)
    i = seq.index-1
    if i==0:
        seq.anchors = {}
    if i in (8,9) and old.get('rim_check',{}).get('accepted') and old['timing']['functional']:
        proof = old['rim_check']
        if i==8 or (proof.get('prior_tag')==NEAR and proof['stationary_rays']['accepted']):
            seq.anchors[TAGS[i-8]] = arrays,old
    if (i not in range(10,14) or list(seq.anchors)!=list(ANCHORS) or seq.pooled is None
            or list(seq.returns)!=list(RETURNS) or old['timing']['functional'] or
            'stationary_rays' in old.get('rim_check',{}) or not prior.missing(old)):
        return ref,now,old
    proof = reconstruct(seq.pooled,seq.returns,seq.anchors,arrays,old,TAGS[i-8])
    event = {k:v for k,v in old.items() if k!='rim_check'}
    if proof['accepted']:
        initial = old['initial_reply']
        event = dict(ids=old['ids'],initial_reply=initial,reply=dict(initial,current=proof['result']['current']))
    event['history_check'] = proof
    event['timing'] = repeat.clock.assess(proof['accepted'],(perf_counter_ns()-start)*1.e-6)
    return ref,now,event


def decision(d,hd,record):
    axis = d['observations']['arrival']['call']['result']['u']
    wide = 'dual_'+hd
    tests = {**record['stationary'],**record['approach']}
    check(list(tests)==[*RETURNS,*ANCHORS] and list(record['approach'])==list(ANCHORS) and
          record['pair']['view']['images'][-2:]==[d[hd]['digest'],d[wide]['digest']],'changed pair')
    quiet = [stationary.stable(test,[d['dual_'+k]['digest'],d[wide]['digest']],axis)
             for k,test in tests.items()]
    return bool(live.decision(record,live.signed.reconstruct(d)) and all(quiet))


def observe(d,frames,loaded,hd,models):
    stationary.verify(d)
    live.signed.verified(d)
    axes = d['observations']['arrival']['call']['result']
    wide = 'dual_'+hd
    event = d['cycles']['3']['hold'][hd]
    proof = event['history_check']
    check(hd in APPROACH and stationary.bound(d,CONFIRM)==NEAR and d['rim_evidence'][CONFIRM]['accepted']
          and event['timing']['functional'] and d[hd]['consumed']
          and identities(loaded)==(axes['digest'],event['ids'][0])
          and identities(frames[hd])==(d[hd]['digest'],event['ids'][1])
          and d[hd]['steps']==d[wide]['steps']==d[RETURNS[-1]]['steps']+live.bridge.chain.STEPS[TAGS.index(hd)]
          and d[wide]['hd']==hd and d[wide]['stamp']==d[hd]['stamp'] and d[wide]['paired_digest']==d[hd]['digest']
          and proof['rim']['images']==[d[k]['digest'] for k in (*ANCHORS,hd)]
          and proof['accepted'] and proof['result']['accepted'] and proof['distance']['accepted']
          and proof['assessment']['accepted'] and envelope.verify(proof['rim'],proof['normal'])
          and event['reply']['current']==proof['result']['current'],'unconfirmed exposure')
    pair = live.fixed.measure_pair(d,frames,loaded,hd,models)
    def motion(keys):
        return {k:optics.peak.observe(frames['dual_'+k],frames[wide],np.array(axes['u'])) for k in keys}
    record = dict(pair=pair,stationary=motion(RETURNS),approach=motion(ANCHORS),authority=False)
    return dict(record,accepted=decision(d,hd,record))


def verify(d):
    held = d['cycles']['3']['hold']
    log = d.get('history_evidence',{})
    check([k for k in APPROACH if k in held and 'history_check' in held[k]]==list(log),'missing paired view')
    for k,item in log.items():
        check(d[k]['consumed'] and held[k]['history_check']['accepted'] and held[k]['timing']['functional']
              and item['accepted'] and item['clock']['functional'] and decision(d,k,item),'unverified motion')


class Trial(live.Trial):
    def observe_chain(self,n,i,model):
        if n!=3 or TAGS[i] not in APPROACH:
            return super().observe_chain(n,i,model)
        start = perf_counter_ns()
        d,hd = self.data,TAGS[i]
        def fixed():
            check(self.port.closed()==(i<4) and self.port.closures==3,'unexpected blade state')
            return self.ensure(n,live.bridge.chain.STEPS[i],i+1,(2,2,3,4)[i-2])
        try:
            super().observe_chain(n,i,model)
        finally:
            if i>=4 and hd in d and hd in self.open_images:
                self.take_confirmation_view('dual_'+hd,hd,30+i,fixed)
        if 'history_check' not in d['cycles']['3']['hold'][hd]:
            return
        before = fixed()
        log = d.setdefault('history_evidence',{})
        check(hd not in log,'duplicate wide confirmation')
        models = self.batch['binding']['dual_confirmation']['return_models']
        item = log[hd] = observe(d,self.open_images,self.loaded_work,hd,models)
        item['clock'] = repeat.clock.assess(item['accepted'],(perf_counter_ns()-start)*1.e-6)
        print('approach confirmation',hd,item['accepted'],flush=True)
        check(item['accepted'] and fixed()==before,'wide approach confirmation refused')
        verify(d)

    def execute(self,n,i):
        if n==3:
            verify(self.data)
        return super().execute(n,i)
