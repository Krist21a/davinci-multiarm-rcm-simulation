"""Missing-only passive support on a closed fourth return, before independent terminal review."""
from time import perf_counter_ns

import numpy as np

import phase4_passive_banks as banks
import phase4_sites_resume as old
import phase4_terminal_hold as terminal
from phase4_sites_resume import (check,prior,repeat,optics,stationary,identities,live,
                                 RETURNS,ANCHORS,CLOSED,OPEN,TAGS)

FINAL = TAGS[-2:]
REFERENCE = (*RETURNS,*ANCHORS,*CLOSED,*OPEN)


def reconstruct(park,arrival,now,event):
    """Only optical pixels, optical measurements and immutable frame identities enter this test."""
    check(prior.missing(event) and not event['timing']['functional'],'not a missing support')
    refs = []
    initial = event['initial_reply']
    direct = event['supplement']['direct']
    for frame,ref in (park,arrival):
        check(ref['timing']['functional'] and ref['ids'][0]==event['ids'][0]
              and identities(frame)[1]==ref['ids'][1] and
              all(ref['reply'][k]==initial[k] for k in ('facts','measurement','points')),
              'changed or unbound reference')
        refs.append((frame,ref['reply']['current']))
    proof = arrival[1]['site_check']
    check(proof['accepted'] and proof['current']==refs[1][1]
          and proof['test']['pair'][RETURNS[-1]]['images']==[identities(v[0])[0] for v in refs]
          and identities(now)[1]==event['ids'][1],'wrong return references')
    report = banks.local(initial,refs,now,direct)
    out = dict(shadow=live.active.core(event),local=report,current=None,accepted=False,authority=False)
    if not report['accepted']:
        return out
    xyz = np.zeros((4,4,3))
    for hit in report['hits']:
        xyz[hit['row']-4,0] = hit['xyz']
    value = optics.support.paired(dict(points=direct['points'],facts=dict(xyz=xyz)),direct)
    width = value['measurement'] = optics.support.primary.span(initial,value)
    bounds = report['test']['bounds']['limits']['loaded']
    ok = bool(width['usable'] and width['rows']==report['test']['rows'] and width['pair']==[1,14]
              and terminal.no_pull(width['action'],width['e_out_mm'],width['MAD_out_mm'])
              and bounds['low']-1.e-9<=width['e_out_mm']<=bounds['high']+1.e-9
              and width['MAD_out_mm']<=bounds['max_mad']+1.e-9)
    return dict(out,current=value,accepted=ok)


def measure(seq,ask,reference,previous,arrays,eligible):
    start = perf_counter_ns()
    ref,now,event = old.measure(seq,ask,reference,previous,arrays,eligible)
    i = seq.index-1
    if i==0:
        seq.pre_cut = None
    if i==13 and event.get('site_check',{}).get('accepted') and event['timing']['functional']:
        seq.pre_cut = arrays,event
    if i not in (14,15) or not seq.pre_cut or event['timing']['functional'] or not prior.missing(event):
        return ref,now,event
    proof = reconstruct(seq.returns[RETURNS[-1]],seq.pre_cut,arrays,event)
    if not proof['accepted']:
        return ref,now,dict(event,passive_check=proof)
    initial = event['initial_reply']
    # No active authorization. Only the existing closed, passive terminal reader can accept this.
    out = dict(ids=event['ids'],initial_reply=initial,reply=dict(initial,current=proof['current']),
               passive_check=proof,timing=repeat.clock.assess(False,(perf_counter_ns()-start)*1.e-6))
    return ref,now,out


def references(d,k):
    last = d['dual_evidence'][d['recovery']['observed'][-1]]['wide']
    return (last,*('dual_'+j for j in REFERENCE+FINAL[:FINAL.index(k)]))


def decision(d,k,record):
    view = record['pair']
    axis = d['observations']['arrival']['call']['result']['u']
    wide = 'dual_'+k
    ids = [d[j]['digest'] for j in ('second_park','split_wide_0',k,wide)]
    check(view['bank']['ids']==view['view']['images'][1:]==ids and
          tuple(record['motion'])==references(d,k) and not record['authority'],'different passive exposure')
    flags = [stationary.stable(v,[d[j]['digest'],d[wide]['digest']],axis) for j,v in record['motion'].items()]
    family = record['family']
    check(family['fits']==banks.family(view['bank']) and family['labels']==view['view']['uncertainty']['labels']
          and not family['authority'] and family['accepted']==bool(family['shape'] and family['quiet'] and
          banks.passive(family['fits'])),'different bank models')
    return bool(all(flags) and family['accepted'] and record['consistent'])


def observe(d,frames,loaded,k,models):
    old.verify(d)
    old.old.verify(d)
    stationary.verify(d)
    live.signed.verified(d)
    held = d['cycles']['3']['hold']
    terminal.stationary(d)
    event = held[k]
    wide = 'dual_'+k
    a = d['observations']['arrival']['call']['result']
    proof = event.get('passive_check')
    check(k in FINAL and all(d[j]['consumed'] and d['site_evidence'][j]['accepted'] for j in OPEN)
          and identities(loaded)==(a['digest'],event['ids'][0]) and
          identities(frames[k])==(d[k]['digest'],event['ids'][1]) and
          d[k]['consumed'] and d[k]['jaws']==[0.,0.] and d[wide]['hd']==k
          and d[wide]['steps']==d[k]['steps']==d[RETURNS[-1]]['steps']+live.bridge.chain.STEPS[TAGS.index(k)]
          and d[k]['stamp']==d[wide]['stamp'] and d[wide]['paired_digest']==d[k]['digest']
          and event['passive']==terminal.permission(dict(event,timing=event['active_test']),35+FINAL.index(k),False)
          and event['passive']['accepted'] and event['passive']['requested_m']==0.
          and event['timing']['functional'],'unsupported terminal view')
    if proof:
        check(proof['accepted'] and proof['local']['accepted'] and not event['active_test']['functional']
              and proof['local']['test']['images']==[d[j]['digest'] for j in (RETURNS[-1],OPEN[-1],k)]
              and proof['current']==event['reply']['current'],'unbound terminal measurement')
    relative = None
    if k==FINAL[1]:
        first = FINAL[0]
        check(d[first]['consumed'] and d[first]['steps']+1==d[k]['steps'] and d[k]['q']==d[first]['q']
              and d[first]['jaws']==d[k]['jaws'] and abs(d[k]['stamp']-d[first]['stamp']-.05)<1.e-7,
              'not a stationary repeat')
        relative = optics.support.primary.span(held[first]['reply']['current'],event['reply']['current'])
    pair = live.fixed.measure_pair(d,frames,loaded,k,models)
    motion = {j:optics.peak.observe(frames[j],frames[wide],np.asarray(a['u'])) for j in references(d,k)}
    family = banks.compare(pair,frames[k],a)
    record = dict(pair=pair,motion=motion,family=family,relative=relative,authority=False,
                  consistent=relative is None or relative['action']=='in_band')
    return dict(record,accepted=decision(d,k,record))


def verify(d,complete=False):
    held = d['cycles']['3']['hold']
    keys = [k for k in FINAL if k in held]
    log = d.get('terminal_evidence',{})
    changed = any('passive_check' in held[k] for k in keys)
    required = keys if 'passive_check' in held.get(FINAL[0],{}) else [
        k for k in keys if 'passive_check' in held[k]]
    check((not complete or keys==list(FINAL)) and required==list(log),'missing paired support')
    if not changed:
        return
    for k,v in log.items():
        check(v['clock']['functional'] and v['accepted'] and decision(d,k,v)
              and d[k]['consumed'] and held[k]['passive']['accepted'] and
              held[k]['passive']['requested_m']==0.,'no joint terminal evidence')


class Trial(old.Trial):
    def observe_chain(self,n,i,model):
        if n!=3 or i<6:
            return super().observe_chain(n,i,model)
        start = perf_counter_ns()
        d,k = self.data,TAGS[i]
        if i==7:
            verify(d)
        super().observe_chain(n,i,model)
        event = d['cycles']['3']['hold'][k]
        if 'passive_check' not in event and 'terminal_evidence' not in d:
            return
        def fixed():
            check(self.port.closed() and self.port.closures==4,'unexpected cutter motion')
            return self.ensure(n,live.bridge.chain.STEPS[i],i+1,8)
        before = fixed()
        log = d.setdefault('terminal_evidence',{})
        check(k not in log,'repeated terminal visit')
        models = self.batch['binding']['dual_confirmation']['return_models']
        item = log[k] = observe(d,self.open_images,self.loaded_work,k,models)
        item['clock'] = repeat.clock.assess(item['accepted'],(perf_counter_ns()-start)*1.e-6)
        print('passive confirmation',k,item['accepted'],flush=True)
        check(item['accepted'] and before==fixed(),'paired terminal support refused')
        verify(d,i==7)

    def finish(self):
        verify(self.data,True)
        return super().finish()
