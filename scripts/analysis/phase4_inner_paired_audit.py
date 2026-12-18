"""Paired prefix proof only after sealing the generated observations of all four new executions."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_inner_resume_stopped as audit
from phase4_inner_resume_stopped import exp,read,sha,check,base,independent,recovery,route
from phase4_inner_resume_replay import v9,historical

source = exp.previous
EVALUATE = independent.evaluate


def prefix(old,current,name):
    sealed = read(source.HOME/source.ID/'lock.json')
    check(sha(source.OUT/'lock.json')==sha(source.HOME/source.ID/'lock.json'),'changed baseline')
    raw = read(current/'lock.json')
    def get(folder,files,key):
        path = folder/name/key
        check(sha(path)==files[name+'/'+key],'changed comparison input')
        return path
    a,b = (read(get(folder,files,'run.json')) for folder,files in ((old,sealed),(current,raw)))
    r,s = (read(get(folder,files,'result.json')) for folder,files in ((old,sealed),(current,raw)))
    n = len(r['monitor'])
    with (np.load(get(old,sealed,'support.npz'),allow_pickle=False) as x,
          np.load(get(current,raw,'support.npz'),allow_pickle=False) as y):
        arrays = {k:np.array_equal(x[k],y[k][:n]) for k in ('nodes','tcp')}
    images = [k for k in sealed if k.startswith(name+'/') and k.endswith('.npz')
              and not Path(k).name.startswith(('psm1_','psm3_')) and Path(k).name!='support.npz']
    check(images and all(sha(old/k)==sealed[k] for k in images),'changed original view')
    mismatched = [k for k in images if raw.get(k)!=sealed[k] or sha(current/k)!=raw[k]]
    old_rec,new_rec = a.get('recovery',{}),b.get('recovery',{})
    increments = old_rec.get('increments',[])
    probes = []
    for tag in old_rec.get('observed',[]):
        if tag not in b:
            probes.append(False)
            continue
        c,d = a[tag],b[tag]
        orig = c['event']['reply']['current']
        new = d['event']['reply']['current']
        receipt = dict(new['transverse'])
        receipt.pop('inner')
        unchanged = route.prior(new['baseline'],receipt)==orig
        equivalent = c['consumed']==d['consumed'] and orig['measurement']==new['measurement']
        added = (not c['consumed'] and orig['measurement']['action']=='missing' and c['steps']==n
                 and d['consumed'] and new['mode']=='native_inner')
        probes.append(unchanged and (equivalent or added) and c['digest']==d['digest']
                      and c['steps']==d['steps'] and c['arms']==d['arms'])
    flags = dict(arrays,seed=a['seed']==b['seed'],pixels=not mismatched,
        motion=r['moves']==s['moves'][:len(r['moves'])],
        support=increments==new_rec.get('increments',[])[:len(increments)],
        readings=all(probes),elapsed=len(s['monitor'])>=n)
    return dict(steps=n,images=len(images),mismatched=mismatched,flags=flags,matched=all(flags.values()),
                old_error=r['error'],additional_steps=len(s['monitor'])-n,prior_increments=len(increments))


def evaluate(module,name,*args):
    item = EVALUATE(module,name,*args)
    proof = item['prefix'] = prefix(source.OUT,module.OUT,name)
    a = item['recovery']
    probes = [x for x in a['shots'] if x['tick']==proof['steps'] and x['mode']=='native_inner'
              and x['consumed'] and x['decision']['transition']=='RECOVER_TENSION']
    proof['requested'] = bool(probes)
    proof['correct'] = bool(probes and probes[0]['physical']['span'] and probes[0]['physical']['span']['agrees'])
    proof['executed'] = False
    if probes:
        count = 2*len(probes[0]['decision']['micro_m'])
        moves = [v for v in a['events'] if v['start']>=proof['steps']][:count]
        proof['executed'] = bool(len(moves)==count and moves[0]['start']==proof['steps']
            and all(v['readback'] and v['accepted'] for v in moves)
            and len(a['increments'])>proof['prior_increments'] and a['movement']['verified_pairs']*2>=
                sum(v['start']<proof['steps'] for v in a['events'])+count)
    return item


def summarize(rows,batch):
    result = audit.summarize(rows,batch)
    proofs = [r['prefix'] for r in rows.values()]
    check(all(p['matched']==all(p['flags'].values()) and p['steps']+p['additional_steps']==r['support']['steps']
              for p,r in zip(proofs,rows.values(),strict=True)),'wrong paired record')
    same = sum(x['matched'] for x in proofs)
    effect = same==4 and sum(p['requested'] for p in proofs)==1 and any(
        p['old_error']=='insufficient optical span' and p['correct'] and p['executed'] for p in proofs)
    return dict(result,matched=same,original_steps=sum(p['steps'] for p in proofs),
        original_images=sum(p['images'] for p in proofs),paired_effect=bool(effect),
        independent_trials=0,paired_auditor=sha(Path(__file__)))


def score(module,pin):
    with (patch.multiple(base.review6,missing=audit.missing,initial=audit.initial_entry),
          patch.object(independent.independent,'recovery',recovery),
          patch.multiple(independent,evaluate=evaluate,summarize=summarize)):
        independent.score(module,pin)
