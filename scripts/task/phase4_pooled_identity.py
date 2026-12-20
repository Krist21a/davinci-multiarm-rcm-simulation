"""Verify the full-resolution and reader-coordinate identities on their own pixel arrays."""
from time import perf_counter_ns

import numpy as np

from phase4_pooled_resume import (prior,optics,active,check,control,repeat,END,signed,POST,PARK,AXES,decision)


def identities(frame):
    image = prior.eye.reference({'source':frame},'source')
    fingerprint = prior.eye.source.sensor.optics.fingerprint
    return fingerprint(frame),fingerprint(image)


def measure(seq,ask,reference,previous,arrays,eligible):
    start = perf_counter_ns()
    ref,now,old = prior.measure(seq,ask,reference,previous,arrays,eligible)
    i = seq.index-1
    if i==0:
        seq.pooled = None
    if i==5 and old.get('normal_check',{}).get('usable') and old['timing']['functional']:
        loaded,u = control.LOADING.get()
        axes = AXES.get()
        proof = old['normal_check']
        check(axes['u']==u and axes['digest']==proof['images'][0] and old['ids']==proof['ids'] and
              identities(loaded)==(axes['digest'],old['ids'][0]) and
              identities(arrays)==(proof['images'][-1],old['ids'][1]) and old['reply']['current']==
              prior.current(old['normal_check']),'unverified pre-cut reference')
        seq.pooled = (loaded,axes,arrays,old)
    if i not in (6,7) or seq.pooled is None or not prior.missing(old):
        return ref,now,old
    loaded,axes,arrival,held = seq.pooled
    anchor = old['initial_reply']
    check(old['ids'][0]==held['ids'][0] and identities(loaded)==(axes['digest'],old['ids'][0])
          and identities(arrays)[1]==old['ids'][1] and all(held['reply'][key]==anchor[key]
          for key in ('facts','measurement','points')),'changed loaded width')
    result = optics.observe([(loaded,anchor),(arrival,held['reply']['current'])],arrays,
                            old['supplement']['direct'],np.asarray(axes['u']),np.asarray(axes['v']))
    check(result['images']==[axes['digest'],held['normal_check']['images'][-1],identities(arrays)[0]],'unbound surface')
    receipt = dict(shadow=active.core(old),result=result)
    event = dict(old,pooled_check=receipt)
    if result['accepted']:
        here = result['current']
        check(here['measurement']==optics.support.primary.span(anchor,here) and
              here['measurement']['action']=='in_band','wrong reference')
        event = dict(ids=old['ids'],initial_reply=anchor,reply=dict(anchor,current=here),pooled_check=receipt)
    event['timing'] = repeat.clock.assess(result['accepted'],(perf_counter_ns()-start)*1.e-6)
    return ref,now,event


def observe(d,frames,loaded,hd,models):
    signed.verified(d)
    a = d['observations']['arrival']['call']['result']
    wide = 'dual_'+hd
    held = d['cycles']['2']['hold']
    event = held[hd]
    check(hd in (POST,PARK) and prior.permit(d['open_evidence'],held,END) and
          d[hd]['consumed'] and d[hd]['steps']==d[wide]['steps'] and d[wide]['hd']==hd and
          d[hd]['stamp']==d[wide]['stamp'] and d[hd]['digest']==d[wide]['paired_digest']
          and event['timing']['functional'] and identities(loaded)==(a['digest'],event['ids'][0]) and
          identities(frames[hd])==(d[hd]['digest'],event['ids'][1])
          and event['reply']['current']['measurement']['action']=='in_band','invalid shutter or support')
    return measure_pair(d,frames,loaded,hd,models)


def measure_pair(d,frames,loaded,hd,models):
    a = d['observations']['arrival']['call']['result']
    wide = 'dual_'+hd
    last = d['dual_evidence'][d['recovery']['observed'][-1]]['wide']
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
