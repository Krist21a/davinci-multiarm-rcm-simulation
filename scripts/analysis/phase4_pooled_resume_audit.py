"""Replay the paired return before comparing nodes, motions, damage or stopping points."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import phase4_normal_resume_audit as reference
import phase4_pooled_resume as live
import run_phase4_normal_resume_v1 as origin
from phase4_normal_resume_audit import (parent,dual,base,sync,previous,ROOT,check,read,evidence,sha,END)
from phase4_pooled_resume import POST,PARK

TAGS = (POST,PARK)


def plan(exp,pin):
    s = reference.plan(exp,pin)
    for m in (reference,origin,live,live.optics,live.optics.bank,live.optics.peak,live.optics.eye,
              live.witness,live.signed,live.optics.agreement):
        p = Path(m.__file__)
        s['inputs'][p.relative_to(ROOT).as_posix()] = sha(p)
    s['inputs'][Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    return s


def observe(folder,files,axes,radii):
    rows = reference.observe(folder,files,axes,radii)
    d = read(evidence(folder,files,'run.json'))
    log = d.get('pooled_evidence',{})
    if POST not in rows:
        check(not log,'unexpected post-cut approval')
        return rows
    held = d['cycles']['2']['hold']
    fresh = read(folder.parent/'chain/predictions.json')[folder.name]['cycles']['2']['hold']
    models = read(folder.parent/'registration.json')['binding']['dual_confirmation']['return_models']
    seen = []
    for k in TAGS:
        if k not in rows:
            continue
        proof = fresh[k].get('pooled_check')
        check(proof==held[k].get('pooled_check') and fresh[k]['ids']==held[k]['ids'] and
              fresh[k]['reply']==held[k]['reply'],'optical mismatch')
        if proof:
            shadow = dict(proof['shadow'],timing=dict(functional=False))
            obs = proof['result']
            check(live.prior.missing(shadow) and fresh[k]['ids']==shadow['ids'] and
                  obs['images']==[axes['digest'],d[END]['digest'],d[k]['digest']] and
                  not obs['authority'] and obs['accepted']==fresh[k]['timing']['functional'] and
                  (not obs['accepted'] or fresh[k]['reply']['current']==obs['current']),
                  'changed local veto or reference')
            rows[k]['pooled_check'] = proof
        if not d[k]['consumed']:
            check(k not in log,'unconfirmed local support')
            continue
        if not (proof or seen):
            check(k not in log,'unscheduled approval')
            continue
        last = d['dual_evidence'][d['recovery']['observed'][-1]]['wide']
        frames = {j:dual.image(folder,files,j,d[j]['digest'])
                  for j in ('second_park','split_wide_0',k,'dual_'+k,last)}
        loaded = dual.image(folder,files,'arrival',axes['digest'])
        rec = live.observe(d,frames,loaded,k,models)
        clock = log[k]['clock']
        check(base.content(rec)==base.content({a:v for a,v in log[k].items() if a!='clock'})
              and base.content(rec['view'])==base.content(rows[k]['view'])
              and clock==live.repeat.clock.assess(rec['accepted'],clock['ms'])
              and clock['ms']>=d[k]['clock']['ms'],'unreproduced paired stop')
        rows[k]['paired_return'] = rec
        seen.append(k)
    check(seen==list(log),'missing simultaneous observation')
    if PARK in log and log[PARK]['accepted']:
        live.confirmed(d)
    elif log:
        check('3' not in d['cycles'] and 'fourth' not in d,'action after refusal')
    return rows


def prefix(exp,name,d):
    result = reference.prefix(exp,name,d)
    shadow = deepcopy(d)
    if POST in d:
        h = shadow['cycles']['2']['hold']
        if 'pooled_check' in h[POST]:
            h[POST] = h[POST]['pooled_check']['shadow']
    with patch.object(dual.baseline,'exp',origin):
        p = sync.PREFIX(exp,name,shadow)
    index = read(origin.OUT/'lock.json')
    old = read(evidence(origin.OUT/name,index,'run.json'))
    a = read(evidence(origin.OUT/name,index,'result.json'))
    b = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'result.json'))
    n,flags = p['steps'],p['flags']
    check(n==len(a['monitor']) and n in (464,483,587),'different baseline stop')
    flags.update(contacts=a['monitor']==b['monitor'][:n],tracking=a['tracking']==b['tracking'][:n],
                 commands=old['recovery']['events']==d['recovery']['events'],
                 signed=old['return_checks']==d['return_checks'])
    if POST in old:
        x,y = [r['cycles']['2'] for r in (old,shadow)]
        check(n==587 and not old[POST]['consumed'] and a['error']=='support refused at '+POST and
              len(x['actions'])==8,'different post control')
        flags.update(actions=x['actions']==y['actions'],shadow=live.active.core(x['hold'][POST])==
                     live.active.core(y['hold'][POST]),arrival=old[END]['digest']==d[END]['digest'],
                     normal=x['hold'][END]['normal_check']==y['hold'][END]['normal_check'])
    p.update(matched=all(flags.values()),retained=n==len(b['monitor']) and a['error']==b.get('error'),
             source=origin.ID)
    result['pooled'] = p
    return result


def grade(exp,name,pred,b):
    result = reference.grade(exp,name,pred,b)
    d = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'run.json'))
    log = result['pooled'] = {}
    for row in result['rows']:
        k = row['tag']
        if k not in TAGS:
            continue
        test = pred[k].get('pooled_check')
        proof = pred[k].get('paired_return')
        local = b['hold'][k]
        if test:
            check(test==d['cycles']['2']['hold'][k]['pooled_check'] and
                  test['result']['accepted']==local['functional'],'different post decision')
        if not proof:
            check(not row['consumed'] and row['tick']==result['steps'] and not result['verified'],
                  'motion without closed checks')
            continue
        clock = d['pooled_evidence'][k]['clock']
        ok = proof['accepted']
        check(row['images']==proof['bank']['ids'][2:] and row['consumed'] and
              clock['functional']==ok and (ok or row['tick']==result['steps'] and not result['verified'])
              and (not ok or local['functional'] and row['local']=='in_band' and proof['movement']['bracket']),
              'unverified or changed movement')
        normal = all(v['action']=='in_band' for v in row['loaded'].values())
        relative = row['relative']['full']['action']=='in_band'
        o = test['result'] if test else None
        log[k] = dict(tick=row['tick'],images=row['images'],rows=local['rows'],clock=clock,accepted=ok,
                      pooled=bool(test),local_verified=local['verified'],loaded_normal=normal,
                      relative_normal=relative,verified=bool(ok and local['verified'] and normal and relative),
                      widths=o['widths'] if o else None,stationary=proof['movement']['bracket'])
    return result


def summarize(rows):
    s = reference.summarize(rows)
    baseline = read(origin.HOME/origin.ID/'dual/scores.json')
    matched = unchanged = steps = frames = verified = errors = 0
    times = []
    for name,r in rows.items():
        p = r['prefix']['pooled']
        old = baseline[name]
        keys = {'nodes','tcp','seed','pixels','movements','increments','readings','elapsed',
                'contacts','tracking','commands','signed'}
        if p['steps']==587:
            keys.update(('actions','shadow','arrival','normal'))
        check(set(p['flags'])==keys and p['matched']==all(p['flags'].values()) and p['source']==origin.ID
              and p['steps']==old['steps'] and p['old_error']==old['error'] and p['additional_steps']>=0
              and p['steps']+p['additional_steps']==r['steps'] and p['flags']['pixels']==(not p['mismatched'])
              and p['retained']==(not p['additional_steps'] and r['error']==old['error']),'unbound prefix')
        matched += p['matched']
        unchanged += int(p['steps']<587 and p['retained'])
        steps += p['steps']
        frames += p['images']
        seq = r['pooled']
        check(list(seq)==list(TAGS[:len(seq)]) and (not seq or p['steps']==587 and r['normal']['verified']),
              'wrong return order')
        records = {v['tag']:v for v in r['rows']}
        for i,(k,t) in enumerate(seq.items()):
            row = records[k]
            normal = all(x['action']=='in_band' for x in row['loaded'].values())
            relative = row['relative']['full']['action']=='in_band'
            ok = t['accepted']
            check(t['tick']==row['tick']==587+i and t['images']==row['images'] and t['loaded_normal']==normal
                  and t['relative_normal']==relative and t['verified']==bool(ok and t['local_verified']
                  and normal and relative) and ok==t['clock']['functional'] and (ok or r['steps']==t['tick'])
                  and (not ok or t['stationary'] and row['local']=='in_band') and
                  (not t['pooled'] or len(t['widths'])==2 and all(q['rows']==t['rows'] and
                  q['action']=='in_band' for q in t['widths'])),'inconsistent physical confirmation')
            errors += int(ok and not t['verified'])
            times.append(t['clock']['ms'])
        both = len(seq)==2 and all(x['verified'] for x in seq.values())
        check((r['closures']<4 and not r['verified']) or both,'unverified fourth closure')
        verified += int(both)
    advanced = bool(s['arrival_progress'] and matched==4 and unchanged==verified==2 and
                    not errors and not s['off_axis'])
    return dict(s,return_matched=matched,return_steps=steps,return_images=frames,return_retained=unchanged,
                return_verified=verified,return_errors=errors,return_ms=times,return_progress=advanced,
                return_within_200_ms=sum(t<=200. for t in times))


def predict(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=base.schedule,observe=observe):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix),patch.object(exp.independent,'movement',previous.movement):
        dual.score(exp,pin)


def compare(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=base.schedule,grade=grade,summarize=summarize):
        dual.compare(exp,pin)
