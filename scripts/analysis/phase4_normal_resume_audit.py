"""Reconstruct both normal-flow models before grading material correspondence or closures."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_surface_resume_audit as parent
import run_phase4_surface_resume_v2 as previous_run
import phase4_normal_resume as live
import phase4_outer_normal_screen as screen
from phase4_surface_resume_audit import (dual,base,sync,previous,ROOT,check,read,evidence,sha,START,END)
from phase4_normal_resume import normal,TAGS

REFERENCE = previous_run


def plan(exp,pin):
    s = parent.plan(exp,pin)
    path = Path(__file__)
    s['inputs'][path.relative_to(ROOT).as_posix()] = sha(path)
    for module in (parent,previous_run,live,normal,normal.fit,normal.matched,normal.matched.base,
                   screen,screen.prior.assessment):
        p = Path(module.__file__)
        s['inputs'][p.relative_to(ROOT).as_posix()] = sha(p)
    return s


def observe(folder,files,axes,radii):
    results = parent.observe(folder,files,axes,radii)
    d = read(evidence(folder,files,'run.json'))
    if END not in results:
        return results
    point = results[END]
    h = d['cycles']['2']['hold']
    fresh = read(folder.parent/'chain/predictions.json')[folder.name]['cycles']['2']['hold']
    proof = fresh[END].get('normal_check')
    check(proof==h[END].get('normal_check'),'changed late optical observation')
    if not proof:
        check(not live.missing(fresh[END]),'unreported missing support')
        return results
    shadow = dict(proof['shadow'],timing=dict(functional=False))
    check(live.missing(shadow) and proof['ids']==fresh[END]['ids']==shadow['ids']
          and proof['usable']==live.consistent(proof)==fresh[END]['timing']['functional']
          and proof['images']==[axes['digest'],*(d[k]['digest'] for k in TAGS)]
          and proof['near']['images']==[axes['digest'],*(d[k]['digest'] for k in TAGS[:2]),d[END]['digest']]
          and not point.get('registration') and shadow['adjacent']['ids'][0]==fresh[START]['ids'][1],
          'wrong arrival, branch or references')
    if proof['usable']:
        check(live.current(proof)==h[END]['reply']['current']==fresh[END]['reply']['current'],
              'different registered support')
    if point.get('open'):
        check(d[END]['consumed'] and proof['usable'] and
              point['open']['accepted']==live.permit(d['open_evidence'],h,END),'unconfirmed optical release')
    point['normal'] = proof
    return results


def prefix(exp,name,d):
    result = parent.prefix(exp,name,d)
    # Only replace the new endpoint decision for the old-branch comparison.
    old = REFERENCE
    copy = deepcopy(d)
    if END in d:
        held = copy['cycles']['2']['hold']
        if 'normal_check' in held[END]:
            held[END] = held[END]['normal_check']['shadow']
    with patch.object(dual.baseline,'exp',old):
        p = sync.PREFIX(exp,name,copy)
    files = read(old.OUT/'lock.json')
    original = read(evidence(old.OUT/name,files,'run.json'))
    a = read(evidence(old.OUT/name,files,'result.json'))
    b = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'result.json'))
    n,flags = p['steps'],p['flags']
    check(n==len(a['monitor']) and n in (464,483,534),'changed parent endpoint')
    flags.update(contacts=a['monitor']==b['monitor'][:n],tracking=a['tracking']==b['tracking'][:n],
                 commands=original['recovery']['events']==d['recovery']['events'],
                 signed=original['return_checks']==d['return_checks'])
    if END in original:
        before,after = [x['cycles']['2'] for x in (original,d)]
        check(n==534 and not original[END]['consumed'] and len(before['actions'])==4
              and a['error']=='support refused at '+END,'different rejected approach')
        flags.update(actions=before['actions']==after['actions'][:4],
                     opening=original[START]['digest']==d[START]['digest'],
                     readings_before=all(live.active.core(before['hold'][k])==
                     live.active.core(after['hold'][k]) for k in TAGS[:-1]),
                     shadow=live.active.core(before['hold'][END])==live.active.core(copy['cycles']['2']['hold'][END]))
    p.update(matched=all(flags.values()),retained=n==len(b['monitor']) and a['error']==b.get('error'),
             source=old.ID)
    result['normal'] = p
    return result


def grade(exp,name,pred,b):
    result = parent.grade(exp,name,pred,b)
    item = pred.get(END,{}).get('normal')
    result['normal'] = None
    if not item:
        check(not result['third_cut'],'closure without paired evidence')
        return result
    folder,files = exp.OUT/name,read(exp.OUT/'lock.json')
    d = read(evidence(folder,files,'run.json'))
    with np.load(evidence(folder,files,'support.npz'),allow_pickle=False) as src:
        nodes = src['nodes']
    t = d[END]['steps']
    check(t==534 and item==d['cycles']['2']['hold'][END]['normal_check']
          and item['usable']==live.consistent(item),'different deployed optics')
    ticks = {k:d[k]['steps'] for k in TAGS[:-1]}
    verdict = result['surface'][END]
    checks = {}
    for mode,method in item['methods'].items():
        test = []
        for r in method['registration']:
            grades = screen.prior.assessment.assess(r,nodes,t,ticks)
            test.append(screen.prior.assessment.verified(grades,'registered'))
        checks[mode] = test
    physical = (list(checks)==list(normal.MODES) and all(len(z)==5 and all(z) for z in checks.values()))
    ok = bool(item['usable'] and verdict['verified'] and physical)
    if verdict['authorized']:
        verdict['verified'] = result['opening'][END]['verified'] = ok
    result['normal'] = dict(tick=t,images=item['images'],accepted=verdict['authorized'],verified=ok,
        registered=checks,usable=item['usable'],physical=physical,local=verdict['local'],
        ms=d['open_evidence'][END]['clock']['ms'] if END in d['open_evidence'] else None)
    return result


def summarize(rows):
    s = parent.summarize(rows)
    matched = steps = frames = unchanged = accepted = verified = 0
    baseline = read(REFERENCE.HOME/REFERENCE.ID/'dual/scores.json')
    check(list(rows)==list(baseline),'different paired slots')
    for name,row in rows.items():
        p = row['prefix']['normal']
        old = baseline[name]
        keys = {'nodes','tcp','seed','pixels','movements','increments','readings','elapsed',
                'contacts','tracking','commands','signed'}
        if p['steps']==534:
            keys.update(('actions','opening','readings_before','shadow'))
        check(set(p['flags'])==keys and p['steps']==old['steps'] and p['old_error']==old['error']
              and p['additional_steps']>=0 and p['retained']==(p['steps']==row['steps']
              and old['error']==row['error']),'incomplete paired history')
        check(p['source']==REFERENCE.ID and p['matched']==all(p['flags'].values())
              and p['steps']+p['additional_steps']==row['steps'] and
              p['flags']['pixels']==(not p['mismatched']),'incomplete paired record')
        matched += p['matched']
        unchanged += int(p['steps']<534 and p['retained'])
        steps += p['steps']
        frames += p['images']
        k = row['normal']
        if k is None:
            check(not row['third_cut'],'unverified cut')
            continue
        check(p['steps']==k['tick']==534 and len(k['images'])==len(set(k['images']))==7
              and k['images'][-1]==row['surface'][END]['images'][0]
              and k['physical']==(list(k['registered'])==list(normal.MODES) and
              all(len(z)==5 and all(z) for z in k['registered'].values()))
              and k['verified']==row['surface'][END]['verified'] and
              k['accepted']==row['surface'][END]['authorized'] and
              (k['accepted'] or not row['third_cut']) and (not k['verified'] or
              k['accepted'] and k['physical'] and k['usable'] and k['local']=='in_band' and
              list(k['registered'])==list(normal.MODES) and all(len(t)==5 and all(t)
              for t in k['registered'].values()) and row['surface'][END]['verified'] and
              k['ms']==row['surface'][END]['clock']['ms']),'invalid open arrival validation')
        accepted += k['accepted']
        verified += k['verified']
    ok = bool(matched==4 and unchanged==accepted==verified==s['exact_third']==2 and s['progress'])
    return dict(s,normal_matched=matched,normal_steps=steps,normal_images=frames,normal_retained=unchanged,
                normal_accepted=accepted,normal_verified=verified,arrival_progress=ok)


def predict(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=base.schedule,observe=observe):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix),patch.object(exp.independent,'movement',previous.movement):
        dual.score(exp,pin)


def compare(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=base.schedule,grade=grade,summarize=summarize):
        dual.compare(exp,pin)
