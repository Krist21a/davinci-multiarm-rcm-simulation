"""A fresh closed-return measurement after confirmed arrival. No access to material state."""
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter_ns

import numpy as np

import phase4_normal_resume as prior
import phase4_pooled_return as optics
from phase4_normal_resume import active,check,control,repeat,END
from phase4_surface_resume import signed,witness,bridge

POST,PARK = bridge.chain.tags(2)[6:]
AXES = ContextVar('pooled_axes',default=None)
LOADING = control.loading


@contextmanager
def loading(frame,axes):
    with LOADING(frame,axes):
        token = AXES.set(axes)
        try:
            yield
        finally:
            AXES.reset(token)


def measure(seq,ask,reference,previous,arrays,eligible):
    start = perf_counter_ns()
    ref,now,old = prior.measure(seq,ask,reference,previous,arrays,eligible)
    i = seq.index-1
    if i==0:
        seq.pooled = None
    if i==5 and old.get('normal_check',{}).get('usable') and old['timing']['functional']:
        loaded,u = control.LOADING.get()
        axes = AXES.get()
        check(axes['u']==u and axes['digest']==old['ids'][0] and old['reply']['current']==
              prior.current(old['normal_check']),'unverified pre-cut reference')
        seq.pooled = (loaded,axes,arrays,old)
    if i not in (6,7) or seq.pooled is None or not prior.missing(old):
        return ref,now,old
    loaded,axes,arrival,held = seq.pooled
    anchor = old['initial_reply']
    check(old['ids'][0]==held['ids'][0]==axes['digest'] and all(held['reply'][key]==anchor[key]
          for key in ('facts','measurement','points')),'changed loaded width')
    result = optics.observe([(loaded,anchor),(arrival,held['reply']['current'])],arrays,
                            old['supplement']['direct'],np.asarray(axes['u']),np.asarray(axes['v']))
    check(result['images']==[axes['digest'],held['ids'][1],old['ids'][1]],'unbound surface')
    receipt = dict(shadow=active.core(old),result=result)
    event = dict(old,pooled_check=receipt)
    if result['accepted']:
        here = result['current']
        check(here['measurement']==optics.support.primary.span(anchor,here) and
              here['measurement']['action']=='in_band','wrong reference')
        event = dict(ids=old['ids'],initial_reply=anchor,reply=dict(anchor,current=here),pooled_check=receipt)
    event['timing'] = repeat.clock.assess(result['accepted'],(perf_counter_ns()-start)*1.e-6)
    return ref,now,event


def decision(record,history):
    bank,view,motion = (record[k] for k in ('bank','view','movement'))
    check(not any(v['authority'] for v in (bank,view,motion)) and bank['ids']==view['images'][1:] and
          view['images'][:3]==history[-1][1]['images'][:3] and
          motion['images']==[history[-1][1]['images'][-1],bank['ids'][-1]] and
          motion['negative_controls']==4 and all(motion[k]==v for k,v in
          optics.peak.screen(motion['pairs'],np.array(motion['axis'])).items()),'unbound paired checks')
    witness.values(view)
    confirmed = view['uncertainty']['labels']['combined']=='quiet' or witness.recheck(history,view)
    return bool(confirmed and optics.channels(bank,motion['bracket']))


def observe(d,frames,loaded,hd,models):
    signed.verified(d)
    a = d['observations']['arrival']['call']['result']
    wide = 'dual_'+hd
    held = d['cycles']['2']['hold']
    event = held[hd]
    last = d['dual_evidence'][d['recovery']['observed'][-1]]['wide']
    check(hd in (POST,PARK) and prior.permit(d['open_evidence'],held,END) and
          d[hd]['consumed'] and d[hd]['steps']==d[wide]['steps'] and d[wide]['hd']==hd and
          d[hd]['stamp']==d[wide]['stamp'] and d[hd]['digest']==d[wide]['paired_digest']
          and event['timing']['functional'] and event['ids']==[a['digest'],d[hd]['digest']]
          and event['reply']['current']['measurement']['action']=='in_band','invalid shutter or support')
    keys = ('second_park','split_wide_0',hd,wide)
    pair = [frames[k] for k in keys]
    axes = {k:a[k] for k in ('front_m','u','v','length_mm','half_mm')}
    view = active.dual.read_pair(a,d['hold']['arrival']['reply'],[loaded,*pair],signed.RADII)
    observed = optics.bank.observe(pair,axes,models)
    stationary = optics.peak.observe(frames[last],frames[wide],np.asarray(a['u']))
    check(view['images']==[a['digest'],*(d[k]['digest'] for k in keys)] and
          stationary['images'][0]==d[last]['digest'],'wrong optical history')
    record = dict(bank=observed,view=view,movement=stationary,authority=False)
    return dict(record,accepted=decision(record,signed.reconstruct(d)))


def confirmed(d):
    log = d['pooled_evidence']
    history = signed.reconstruct(d)
    check(list(log)==[POST,PARK] and d[PARK]['steps']==d[POST]['steps']+1 and
          d[PARK]['q']==d[POST]['q'] and d[PARK]['jaws']==d[POST]['jaws'] and
          len({v for r in log.values() for v in r['bank']['ids'][2:]})==4 and
          all(r['clock']['functional'] and r['accepted'] and decision(r,history) and
              r['bank']['ids'][2:]==[d[hd]['digest'],d['dual_'+hd]['digest']] for hd,r in log.items()),
          'unconfirmed closed return')


class Trial(prior.baseline.Trial):
    def observe_chain(self,n,i,model):
        start = perf_counter_ns()
        super().observe_chain(n,i,model)
        if n!=2 or i not in (6,7):
            return
        d = self.data
        hd = (POST,PARK)[i-6]
        held = d['cycles']['2']['hold']
        if 'pooled_check' not in held[hd] and 'pooled_evidence' not in d:
            return
        def fixed():
            check(self.port.closed() and self.port.closures==3,'unexpected state')
            return self.ensure(n,bridge.chain.STEPS[i],i+1,8)
        before = fixed()
        log = d.setdefault('pooled_evidence',{})
        check(hd not in log and len(log)==i-6,'unscheduled check')
        models = self.batch['binding']['dual_confirmation']['return_models']
        item = log[hd] = observe(d,self.open_images,self.loaded_work,hd,models)
        item['clock'] = repeat.clock.assess(item['accepted'],(perf_counter_ns()-start)*1.e-6)
        print('pooled return',hd,item['accepted'],flush=True)
        check(item['accepted'] and fixed()==before,'unconfirmed closed return')
        if hd==PARK:
            confirmed(d)

    def execute(self,n,i):
        if n==3 and 'pooled_evidence' in self.data:
            confirmed(self.data)
        return super().execute(n,i)
