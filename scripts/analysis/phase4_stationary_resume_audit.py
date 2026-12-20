"""Independent replay, fixed-bearing provenance, original stop and adjacent material comparison."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_stationary_resume as live
import phase4_rim_resume_audit as prior
import run_phase4_rim_resume_v1 as origin
from phase4_rim_resume_audit import (parent,dual,base,sync,previous,ROOT,check,read,evidence,sha,material,
                                     TAGS,RETURNS,in_band,shutter)


def plan(exp,pin):
    spec = prior.plan(exp,pin)
    paths = [Path(__file__),*(Path(m.__file__) for m in (live,live.rays,live.rays.tracking,
             live.rays.tracking.local,prior,origin))]
    for p in paths:
        spec['inputs'][p.relative_to(ROOT).as_posix()] = sha(p)
    return spec


def observe(folder,files,axes,radii):
    # Recreate the one-step reference from the sealed primary replay, never from the new result.
    d = read(evidence(folder,files,'run.json'))
    seq = read(folder.parent/'chain/predictions.json')[folder.name].get('cycles',{})
    entries = seq.get('3',{}).get('hold',{})
    lookup = {d[k]['digest']:k for k in TAGS if k in entries}
    check(len(lookup)==sum(k in entries for k in TAGS),'reused approach')
    def rebuild(pooled,returns,arrays,old):
        before = live.LOCAL(pooled,returns,arrays,old)
        k = lookup[before['images'][-1]]
        if k not in live.PAIRS:
            return before
        key = live.PAIRS[k]
        event = entries[key]
        first = None
        if event.get('rim_check',{}).get('accepted') and event['timing']['functional']:
            check(d[key]['consumed'],'unconfirmed prior')
            first = key,dual.image(folder,files,key,d[key]['digest']),event
        return live.supplement(pooled,returns,arrays,old,before,k,first)
    with patch.object(live.live,'local_check',rebuild):
        rows = prior.observe(folder,files,axes,radii)
    for k,item in rows.items():
        test = item.get('rim_check',{}).get('stationary_rays')
        if test is None:
            continue
        key = live.PAIRS[k]
        check(test['images']==[d[key]['digest'],d[k]['digest']] and not test['authority'] and
              test['accepted']==entries[k]['timing']['functional'] and entries[k]['rim_check']['prior_tag']==key
              and entries[key]['timing']['functional'] and rows[key]['rim_pair']['accepted'],
              'changed source, outcome or exposure')
        if 'rim_pair' in item:
            check(test['accepted'] and 'adjacent_wide' in item['rim_pair'],'missing wide evidence')
    return rows


def restore(event):
    """Recreate the unmodified missing reading for comparison only."""
    proof = event['rim_check']
    if 'stationary_rays' not in proof:
        return live.live.active.core(event)
    restored = {k:v for k,v in proof.items() if k not in ('transport','stationary_rays','prior_tag')}
    if proof['accepted']:
        restored.update(local=proof['transport'],accepted=False,
                        spans={k:dict(width=None,accepted=False) for k in RETURNS})
    check(live.unavailable(restored),'invalid original rejection')
    return dict(proof['shadow'],rim_check=restored)


def prefix(exp,name,d):
    result = prior.prefix(exp,name,d)
    copy = deepcopy(d)
    near,confirm = TAGS[:2]
    if confirm in d:
        held = copy['cycles']['3']['hold']
        held[confirm] = restore(held[confirm])
    with patch.object(dual.baseline,'exp',origin):
        p = sync.PREFIX(exp,name,copy)
    files = read(origin.OUT/'lock.json')
    old = read(evidence(origin.OUT/name,files,'run.json'))
    a = read(evidence(origin.OUT/name,files,'result.json'))
    b = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'result.json'))
    n,flags = p['steps'],p['flags']
    check(n==len(a['monitor']) and n in (464,483,604),'changed parent endpoint')
    flags.update(contacts=a['monitor']==b['monitor'][:n],tracking=a['tracking']==b['tracking'][:n],
                 commands=old['recovery']['events']==d['recovery']['events'],
                 signed=old['return_checks']==d['return_checks'])
    if confirm in old:
        x,y = [z['cycles']['3'] for z in (old,copy)]
        check(n==604 and old[near]['consumed'] and not old[confirm]['consumed']
              and a['error']=='support refused at '+confirm and len(x['actions'])==1,'different control')
        flags.update(actions=x['actions']==y['actions'][:1],near=x['hold'][near]['rim_check']==y['hold'][near]['rim_check'],
                     missing=live.live.active.core(x['hold'][confirm])==y['hold'][confirm],
                     returns=all(old['cycles']['2']['hold'][k]['pooled_check']==d['cycles']['2']['hold'][k]['pooled_check']
                                 for k in RETURNS))
    p.update(matched=all(flags.values()),retained=n==len(b['monitor']) and a['error']==b.get('error'),
             source=origin.ID)
    result['bearings'] = p
    return result


def grade(exp,name,pred,b):
    result = prior.grade(exp,name,pred,b)
    log = result['bearings'] = {}
    for k,key in live.PAIRS.items():
        test = pred.get(k,{}).get('rim_check',{}).get('stationary_rays')
        if test is None:
            continue
        r = result['rim'][k]
        first = result['rim'][key]
        t = r['tick']
        with np.load(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'support.npz'),allow_pickle=False) as f:
            nodes,tcp = f['nodes'],f['tcp']
        check(first['tick']+1==t and first['accepted'] and np.array_equal(tcp[t-2],tcp[t-1])
              and test['images']==[first['images'][0],r['images'][0]] and test['accepted']==r['local'],
              'unconfirmed observation pair')
        actual = material.spans(nodes[t-2],nodes[t-1])
        wide = pred[k].get('rim_pair',{}).get('adjacent_wide')
        if wide:
            check(wide['images']==[first['images'][1],r['images'][1]],'different reference shutter')
        ok = r['accepted']
        check(not ok or wide and wide['bracket'],'unverified stationarity')
        log[k] = dict(tick=t,images=test['images'],rows=test['rows'],stations=test['stations'],
                      local=test['accepted'],accepted=ok,clock=r['clock'],adjacent=actual,
                      widths=test.get('widths'),stationary=bool(wide and wide['bracket']),
                      verified=bool(r['verified'] and first['verified'] and in_band(actual)))
    return result


def summarize(rows):
    s = prior.summarize(rows)
    old = read(origin.HOME/origin.ID/'dual/scores.json')
    matched = retained = advanced = verified = refused = steps = images = errors = 0
    times = []
    for n,r in rows.items():
        p = r['prefix']['bearings']
        stop = old[n]
        flags = {'nodes','tcp','seed','pixels','movements','increments','readings','elapsed',
                 'contacts','tracking','commands','signed'}
        if p['steps']==604:
            flags.update(('actions','near','missing','returns'))
        check(set(p['flags'])==flags and p['source']==origin.ID and p['matched']==all(p['flags'].values())
              and p['steps']==stop['steps'] and p['old_error']==stop['error'] and p['additional_steps']>=0
              and r['steps']==p['steps']+p['additional_steps'] and p['flags']['pixels']==(not p['mismatched'])
              and p['retained']==(not p['additional_steps'] and r['error']==stop['error']),'different control')
        matched += p['matched']
        retained += int(p['steps']<604 and p['retained'])
        steps += p['steps']
        images += p['images']
        log = r['bearings']
        check(list(log)==[k for k in live.PAIRS if k in log] and (not log or p['steps']==604),
              'unscheduled stationary check')
        for k,item in log.items():
            key = live.PAIRS[k]
            a,b = r['rim'][key],r['rim'][k]
            ok = item['accepted']
            check(item['tick']==b['tick']==a['tick']+1 and item['images']==[a['images'][0],b['images'][0]]
                  and item['clock']==b['clock'] and ok==b['accepted'] and item['local']==b['local']
                  and item['rows']==b['rows']==a['rows'] and [x['row'] for x in item['stations']]==item['rows']
                  and item['verified']==bool(b['verified'] and a['verified'] and in_band(item['adjacent']))
                  and (not ok or item['stationary'] and len(item['rows'])>=3 and all(
                      x['inner'] and x['hit'] and x['hit']['accepted'] and max(x['hit']['errors_mm'])<=.12
                      for x in item['stations']) and list(item['widths'])==['arrival',live.END,*RETURNS,key]
                      and all(w['action']=='in_band' and w['rows']==item['rows'] for w in item['widths'].values())),
                  'different depths or stationarity')
            times.append(item['clock']['ms'])
            verified += int(item['verified'])
            refused += int(not ok)
            errors += int(ok and not item['verified'])
        advanced += int(p['steps']==604 and p['additional_steps']>0 and log.get(TAGS[1],{}).get('verified',False))
    return dict(s,bearing_steps=steps,bearing_images=images,bearing_matched=matched,bearing_retained=retained,
                bearing_advanced=advanced,bearing_verified=verified,bearing_refused=refused,bearing_errors=errors,
                bearing_ms=times,bearing_within_200_ms=sum(x<=200. for x in times),bearing_progress=bool(
                    s['rim_progress'] and matched==4 and advanced==retained==2 and not errors and not s['off_axis']))


def predict(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=base.schedule,observe=observe):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix),patch.object(exp.independent,'movement',previous.movement):
        dual.score(exp,pin)


def compare(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=base.schedule,shutter=shutter,grade=grade,summarize=summarize):
        dual.compare(exp,pin)
