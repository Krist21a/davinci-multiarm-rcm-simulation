"""Audit identical prefixes, every repeat decision and five visual widths at the recorded steps."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_calibrated_resume_audit as base
from phase4_calibrated_resume_audit import prior,check,sha,read,independent,recovery,audit
import phase4_repeat_screen as screen
from phase4_repeat_screen import exp,chain,optical


def decisions(d):
    items = dict(d['hold'])
    for tag in d['recovery']['observed']:
        items[tag] = d[tag]['event']
    for c in d['cycles'].values():
        items.update(c['hold'])
    return {k:{p:q for p,q in v.get('repeat',{}).get('rejected',v).items()
               if p in ('ids','initial_reply','reply','adjacent','supplement')} for k,v in items.items()}


def prefix(module,name,d):
    old = exp.OUT
    sealed = read(exp.HOME/exp.ID/'lock.json')
    check(sha(old/'lock.json')==sha(exp.HOME/exp.ID/'lock.json'),'different V3 source')
    new = module.OUT
    fresh = read(new/'lock.json')
    def path(root,index,key):
        p = root/name/key
        check(sha(p)==index[name+'/'+key],'changed comparison file')
        return p
    original = read(path(old,sealed,'run.json'))
    a,b = [read(path(root,idx,'result.json')) for root,idx in ((old,sealed),(new,fresh))]
    n = len(a['monitor'])
    with (np.load(path(old,sealed,'support.npz'),allow_pickle=False) as x,
          np.load(path(new,fresh,'support.npz'),allow_pickle=False) as y):
        arrays = {k:np.array_equal(x[k],y[k][:n]) for k in ('nodes','tcp')}
    images = [k for k in sealed if k.startswith(name+'/') and k.endswith('.npz')
              and not Path(k).name.startswith(('psm1_','psm3_')) and Path(k).name!='support.npz']
    check(images and all(sha(old/k)==sealed[k] for k in images),'changed baseline frames')
    mismatched = [k for k in images if fresh.get(k)!=sealed[k] or sha(new/k)!=fresh[k]]
    before,after = decisions(original),decisions(d)
    flags = dict(arrays,seed=original['seed']==d['seed'],pixels=not mismatched,
                 movements=a['moves']==b['moves'][:len(a['moves'])],
                 increments=original['recovery']['increments']==d['recovery']['increments'],
                 readings=all(after.get(k)==v for k,v in before.items()),elapsed=len(b['monitor'])>=n)
    return dict(steps=n,additional_steps=len(b['monitor'])-n,images=len(images),mismatched=mismatched,
                comparisons=len(before),matched=all(flags.values()),flags=flags,old_error=a['error'])


def evaluate(module,name,batch,first,second,extra,repeat,runtime):
    r = base.evaluate(module,name,batch,first,second,extra,repeat,runtime)
    d = read(module.OUT/name/'run.json')
    r['prefix'] = prefix(module,name,d)
    tests = r['stationary'] = {}
    for key,cycle in d['cycles'].items():
        n = int(key)
        near,confirm = chain.tags(n)[:2]
        for tag,event in cycle['hold'].items():
            proof = event.get('repeat')
            check(proof==extra['cycles'][key]['hold'][tag].get('repeat'),'different repeat evidence')
            if proof is None:
                continue
            original = dict(proof['rejected'],timing=dict(functional=False))
            a = cycle['hold'][near]
            again = proof['again']
            stage = chain.adjacent(n,0)
            check(tag==confirm and d[near]['consumed'] and r['hold'][stage]['functional']
                  and a['adjacent']['ids'][0]==r['hold'][stage]['ids'][1]
                  and event['ids']==original['ids'] and proof['accepted']==event['timing']['functional']
                  and optical.proof(a,original,again)==proof['accepted'],'unbound late measurement')
            result = tests[tag] = dict(tick=d[tag]['steps'],accepted=proof['accepted'],
                source=stage,ids=again['ids'],verified=False,additional_motion=False)
            if not proof['accepted']:
                continue
            check(event['reply']['current']==again['anchored'] and r['hold'][tag]['functional'],
                  'different measured width')
            metrics = screen.checks(a,again)
            with np.load(module.OUT/name/'support.npz',allow_pickle=False) as pack:
                material = screen.compare(metrics,pack['nodes'],d,n)
            check(material['second']==r['hold'][tag]['physical'],'changed same-row score')
            result.update(metrics=metrics,material=material,
                verified=bool(all(z and z['agrees'] for z in material.values()) and
                              r['hold'][near]['verified'] and r['hold'][tag]['verified']),
                additional_motion=bool(d[tag]['consumed'] and len(cycle['actions'])>=2 and
                                       cycle['actions'][1]['steps']>d[tag]['steps']))
            check(result['verified'] or not r['verified'],'invalid repeat credited')
    return r


def summarize(rows,batch):
    report = base.summarize(rows,batch)
    matched = steps = images = additions = verified = motion = 0
    for r in rows.values():
        p = r['prefix']
        check(p['matched']==all(p['flags'].values()) and p['steps']+p['additional_steps']==r['support']['steps']
              and p['flags']['pixels']==(not p['mismatched']),'invalid paired evidence')
        matched += p['matched']
        steps += p['steps']
        images += p['images']
        for tag,test in r['stationary'].items():
            check(tag in (chain.tags(2)[1],chain.tags(3)[1]) and test['accepted']==r['hold'][tag]['functional']
                  and test['verified']==bool(test['accepted'] and len(test['material'])==5 and
                      all(x and x['agrees'] for x in test['material'].values()) and r['hold'][tag]['verified']
                      and r['hold'][tag.replace('_confirm','_near')]['verified']),'wrong repeat credit')
            additions += test['accepted']
            verified += test['verified']
            motion += bool(test['verified'] and test['additional_motion'] and test['tick']==p['steps']
                           and p['old_error']=='support refused at '+tag and p['additional_steps']>0)
    return dict(report,matched=matched,original_steps=steps,original_images=images,added=additions,
                verified_additions=verified,continued_motion=motion,independent_trials=0,
                paired_effect=matched==4 and motion>0 and verified==additions,paired_auditor=sha(Path(__file__)))


def score(module,pin):
    with (patch.multiple(base.base.review6,missing=audit.missing,initial=audit.initial_entry),
          patch.object(independent.independent,'recovery',recovery),
          patch.multiple(independent,evaluate=evaluate,summarize=summarize)):
        independent.score(module,pin)
