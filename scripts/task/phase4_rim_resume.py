"""Fresh fourth-approach observations with two independent return references. Never carry depth."""
from time import perf_counter_ns

import numpy as np

import phase4_pooled_identity as fixed
import phase4_pooled_resume as previous
import phase4_rim_envelope as envelope
from phase4_pooled_identity import prior,optics,active,check,repeat,signed,POST,PARK,END,identities
from phase4_pooled_resume import bridge,witness

RETURNS = (POST,PARK)
TAGS = bridge.chain.tags(3)[:4]


def local_check(pooled,returns,now,old):
    loaded,axes,arrival,held = pooled
    anchor = old['initial_reply']
    check(list(returns)==list(RETURNS) and prior.missing(old) and
          identities(loaded)==(axes['digest'],old['ids'][0]) and old['ids'][0]==held['ids'][0] and
          identities(arrival)==(held['normal_check']['images'][-1],held['ids'][1]) and
          identities(now)[1]==old['ids'][1] and all(held['reply'][k]==anchor[k]
          for k in ('facts','measurement','points')),'unbound missing observation')
    frames = [returns[k][0] for k in RETURNS]
    axis = np.array(axes['u'])
    loc = optics.observe([(loaded,anchor),(arrival,held['reply']['current'])],now,
                         old['supplement']['direct'],axis,np.array(axes['v']))
    rim = envelope.observe(frames,now,axes)
    normal = envelope.surface.observe(frames,now,axes)
    stable = envelope.verify(rim,normal)
    ids = [axes['digest'],held['normal_check']['images'][-1],*rim['images']]
    check(loc['images']==ids[:2]+ids[-1:] and len(set(ids))==5,'unbound approach')
    spans = {}
    for j,(k,(im,event)) in enumerate(returns.items()):
        result = event['pooled_check']['result']
        before = event['reply']['current']
        check(identities(im)==(ids[2+j],event['ids'][1]) and event['ids'][0]==old['ids'][0]
              and result['accepted'] and event['timing']['functional'] and result['current']==before
              and result['images']==ids[:2]+[ids[2+j]],'invalid return reference')
        width,ok = None,False
        if loc['current']:
            width = optics.support.primary.span(before,loc['current'])
            ok = bool(width['action']=='in_band' and width['rows']==loc['rows']==result['rows'] and
                      optics.agreement.agreed(optics.points(before),optics.points(loc['current']),loc['rows']))
        spans[k] = dict(width=width,accepted=ok)
    accepted = bool(loc['accepted'] and stable and all(s['accepted'] for s in spans.values()))
    return dict(shadow=active.core(old),local=loc,rim=rim,normal=normal,spans=spans,images=ids,
                accepted=accepted,authority=False)


def measure(seq,ask,reference,previous_frame,arrays,eligible):
    start = perf_counter_ns()
    ref,now,old = fixed.measure(seq,ask,reference,previous_frame,arrays,eligible)
    i = seq.index-1
    if i==0:
        seq.returns = {}
    if i in (6,7) and old.get('pooled_check',{}).get('result',{}).get('accepted') and old['timing']['functional']:
        seq.returns[RETURNS[i-6]] = arrays,old
    if i not in range(8,12) or len(seq.returns)!=2 or seq.pooled is None or not prior.missing(old):
        return ref,now,old
    proof = local_check(seq.pooled,seq.returns,arrays,old)
    event = dict(old,rim_check=proof)
    if proof['accepted']:
        anchor = old['initial_reply']
        here = proof['local']['current']
        check(here['measurement']==optics.support.primary.span(anchor,here) and
              here['measurement']['action']=='in_band','wrong loaded measurement')
        event = dict(ids=old['ids'],initial_reply=anchor,reply=dict(anchor,current=here),rim_check=proof)
    event['timing'] = repeat.clock.assess(proof['accepted'],(perf_counter_ns()-start)*1.e-6)
    return ref,now,event


def decision(record,history):
    pair = record['pair']
    check(pair['accepted']==previous.decision(pair,history) and not pair['authority']
          and list(record['stationary'])==list(RETURNS) and not record['authority'],'different wide estimate')
    view = pair['view']
    quiet = view['uncertainty']['labels']['combined']=='quiet' or witness.recheck(history,view)
    # Never discard a readable but adverse lip. The alternative only covers occlusion.
    lip = pair['accepted'] or not pair['bank']['available']
    for test in record['stationary'].values():
        check(not test['authority'] and test['images'][1]==view['images'][-1] and
              test['negative_controls']==4 and all(test[k]==v for k,v in
              optics.peak.screen(test['pairs'],np.array(test['axis'])).items()),'changed jaw motion')
    return bool(quiet and lip and pair['movement']['bracket'] and
                all(t['bracket'] for t in record['stationary'].values()))


def observe(d,frames,loaded,hd,models):
    previous.confirmed(d)
    signed.verified(d)
    axes = d['observations']['arrival']['call']['result']
    wide = 'dual_'+hd
    old = d['cycles']['3']['hold'][hd]
    proof = old['rim_check']
    check(hd in TAGS and old['timing']['functional'] and d[hd]['consumed'] and
          identities(loaded)==(axes['digest'],old['ids'][0]) and identities(frames[hd])==(d[hd]['digest'],old['ids'][1])
          and d[hd]['steps']==d[wide]['steps']==d[PARK]['steps']+bridge.chain.STEPS[TAGS.index(hd)]
          and d[wide]['hd']==hd and d[wide]['stamp']==d[hd]['stamp'] and d[wide]['paired_digest']==d[hd]['digest']
          and proof['images']==[axes['digest'],*(d[k]['digest'] for k in (END,POST,PARK,hd))]
          and proof['accepted'] and proof['local']['accepted'] and envelope.verify(proof['rim'],proof['normal'])
          and old['reply']['current']==proof['local']['current'],'unconfirmed support or exposure')
    pair = fixed.measure_pair(d,frames,loaded,hd,models)
    checks = {k:optics.peak.observe(frames['dual_'+k],frames[wide],np.array(axes['u'])) for k in RETURNS}
    check(all(t['images']==[d['dual_'+k]['digest'],d[wide]['digest']] for k,t in checks.items()),
          'different wide returns')
    result = dict(pair=pair,stationary=checks,authority=False)
    return dict(result,accepted=decision(result,signed.reconstruct(d)))


def verify(d):
    held = d['cycles']['3']['hold']
    expected = [k for k in TAGS if k in held and 'rim_check' in held[k]]
    log = d.get('rim_evidence',{})
    check(expected==list(log),'missing wide check')
    if not expected:
        return
    previous.confirmed(d)
    history = signed.reconstruct(d)
    for k,r in log.items():
        check(r['clock']['functional'] and r['accepted'] and decision(r,history)
              and r['pair']['view']['images'][-2:]==[d[k]['digest'],d['dual_'+k]['digest']]
              and all(t['images'][0]==d['dual_'+j]['digest'] for j,t in r['stationary'].items())
              and held[k]['rim_check']['accepted'] and held[k]['timing']['functional'] and d[k]['consumed'],
              'movement without paired evidence')


class Trial(previous.Trial):
    def observe_chain(self,n,i,model):
        start = perf_counter_ns()
        super().observe_chain(n,i,model)
        if n!=3 or i>=len(TAGS):
            return
        d,hd = self.data,TAGS[i]
        if 'rim_check' not in d['cycles']['3']['hold'][hd]:
            return
        def still():
            check(self.port.closed() and self.port.closures==3,'unexpected blade state')
            return self.ensure(n,bridge.chain.STEPS[i],i+1,1+i//2)
        before = still()
        log = d.setdefault('rim_evidence',{})
        check(hd not in log,'duplicate confirmation')
        models = self.batch['binding']['dual_confirmation']['return_models']
        item = log[hd] = observe(d,self.open_images,self.loaded_work,hd,models)
        item['clock'] = repeat.clock.assess(item['accepted'],(perf_counter_ns()-start)*1.e-6)
        print('rim confirmation',hd,item['accepted'],flush=True)
        check(item['accepted'] and still()==before,'wide return confirmation refused')
        verify(d)

    def execute(self,n,i):
        if n==3:
            verify(self.data)
        return super().execute(n,i)
