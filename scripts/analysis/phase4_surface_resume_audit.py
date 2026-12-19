"""Replay each surface check from native frames, then evaluate the sealed decisions physically."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_signed_reserve_audit as prior
import phase4_surface_resume as live
from phase4_signed_reserve_audit import dual,base,sync,sha,read,ROOT,check,evidence,SLOTS,previous
from phase4_surface_resume import FIRST,SECOND,START,END

CLOSED = (FIRST,SECOND)


def plan(exp,pin):
    result = prior.plan(exp,pin)
    for m in (prior,live,live.witness,live.surface,live.active):
        path = Path(m.__file__)
        result['inputs'][path.relative_to(ROOT).as_posix()] = sha(path)
    return result


def observe(folder,files,axes,radii):
    rows = prior.observe(folder,files,axes,radii)
    d = read(evidence(folder,files,'run.json'))
    if FIRST not in rows:
        check('surface_evidence' not in d,'unexpected stationary support')
        return rows
    active = d['cycles']['2']['hold']
    fresh = read(folder.parent/'chain/predictions.json')[folder.name]['cycles']['2']['hold']
    def frame(key):
        return dual.image(folder,files,key,d[key]['digest'])
    last = d['recovery']['observed'][-1]
    images = {k:frame(k) for k in ('second_park',dual.session.key(0),last,d['dual_evidence'][last]['wide'])}
    loaded = dual.image(folder,files,'arrival',axes['digest'])
    log = {}
    hd = base.study.exp.hd
    with (patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        check(hd.hold.WORKER==base.study.flow.CALIBRATED,'different station reader')
        for k in CLOSED:
            if k not in rows:
                continue
            proof = fresh[k].get('surface_check')
            check(proof==active[k].get('surface_check'),'unreproduced observation')
            if not proof:
                check('surface_evidence' not in d,'missing stationary record')
                continue
            check(proof['selected']==fresh[k]['timing']['functional'] and not proof['authority']
                  and proof['surface']['images']==[axes['digest'],*(d[z]['digest'] for z in live.TAGS[:2]),
                  d[k]['digest']],'different references')
            rows[k]['surface_check'] = proof
            if not d[k]['consumed']:
                continue
            images[k],images['dual_'+k] = frame(k),frame('dual_'+k)
            _,direct = live.repeat.primary.PRIMARY(ask,None,images[k])
            check(direct['ids'][0]==fresh[k]['ids'][1] and proof['selected'],'unconfirmed current frame')
            v = log[k] = live.evidence(d,images,loaded,k,direct['reply'],radii)
            ok = live.stationary(log,fresh,k)
            record = d['surface_evidence'][k]
            clock = record['clock']
            check(base.content(v)==base.content({a:b for a,b in record.items() if a!='clock'})
                  and base.content(v['report']['pairs']['park'])==base.content(rows[k]['view'])
                  and base.content(v['movement'])==base.content(rows[k]['sync'][0]['motion'])
                  and clock==live.repeat.clock.assess(ok,clock['ms']) and clock['ms']>=d[k]['clock']['ms'],
                  'different surface confirmation')
            rows[k]['closed'] = dict(v,accepted=ok)
    check(list(log)==list(d.get('surface_evidence',{})) and
          (START not in rows or live.stationary(log,fresh,SECOND)),'motion without both confirmations')
    return rows


def prefix(exp,name,d):
    result = prior.prefix(exp,name,d)
    old = exp.reference
    # Reconstruct the rejected branch for comparison. The new decision is graded separately.
    shadow = deepcopy(d)
    if FIRST in d:
        items = shadow['cycles']['2']['hold']
        if 'surface_check' in items[FIRST]:
            items[FIRST] = items[FIRST]['surface_check']['shadow']
    with patch.object(dual.baseline,'exp',old):
        p = sync.PREFIX(exp,name,shadow)
    files = read(old.OUT/'lock.json')
    original = read(evidence(old.OUT/name,files,'run.json'))
    before = read(evidence(old.OUT/name,files,'result.json'))
    after = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'result.json'))
    n,flags = p['steps'],p['flags']
    flags.update(contacts=before['monitor']==after['monitor'][:n],tracking=before['tracking']==after['tracking'][:n],
                 optical=prior.local(original)==prior.local(d),signed=original['return_checks']==d['return_checks'],
                 commands=original['recovery']['events']==d['recovery']['events'])
    check(n in (464,483,515) and n==len(before['monitor']),'changed endpoint')
    p.update(matched=all(flags.values()),retained=n==len(after['monitor']) and before['error']==after['error'],
             source=old.ID)
    result['surface'] = p
    return result


def grade(exp,name,pred,b):
    result = prior.grade(exp,name,pred,b)
    d = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'run.json'))
    checks = result['surface'] = {}
    by_name = {r['tag']:r for r in result['rows']}
    for k in (*CLOSED,START,END):
        if k not in pred:
            continue
        raw = by_name[k]
        closed = k in CLOSED
        item = pred[k]
        proof = item.get('closed' if closed else 'open')
        t = raw['tick']
        local = b['hold'][k]
        check(t==live.control.TICKS[live.TAGS.index(k)] and raw['consumed']==bool(proof)
              and (proof or t==result['steps'] and not result['verified']),'unverified stationary progress')
        state = checks[k] = dict(tick=t,consumed=raw['consumed'],label=raw['label'],local=raw['local'],
                                 authorized=False,verified=False,images=raw['images'])
        if closed:
            a = item.get('surface_check')
            check(a is not None and a==d['cycles']['2']['hold'][k]['surface_check'],'absent surface replay')
            state.update(original=a['original'],reason=a['surface']['reason'],selected=a['selected'],
                         rows=a['surface']['rows'],widths=[[x['loaded']['mm'],x['relative']['mm']]
                         for x in a['surface']['paths']])
        if not proof:
            continue
        decision = proof['check']
        accepted = proof['accepted']
        optical = d['cycles']['2']['images'][k]['result']
        # Closed checks use the chart receipt. The ordinary independent replay additionally
        # re-evaluates chain.path.observe and the paired staged plan before opening.
        check(optical['bound'] and optical['digest']==d[k]['digest']==raw['images'][0] and
              optical['jaw']==('closed' if closed else 'open') and
              (closed or d[k]['decision']['digest']==optical['digest'] and d[k]['decision']['encoder_mm']<=.40),
              'unbound cutter image')
        clock = d['surface_evidence' if closed else 'open_evidence'][k]['clock']
        check(clock['functional']==accepted and proof['images'][-2:]==raw['images']
              and accepted==decision['consistent'] and not decision['authority']
              and (accepted or t==result['steps'] and not result['verified'])
              and (not accepted or raw['consumed'] and local['functional'] and raw['local']=='in_band'
              and raw['sync'][0]['bracket']),
              'invalid motion authorization')
        healthy = all(v['action']=='in_band' for v in raw['loaded'].values())
        relative = raw['relative']['full']['action']=='in_band'
        verified = bool(accepted and local['verified'] and healthy and relative)
        if closed:
            check(not accepted or state['selected'] and len(state['widths'])==4 and
                  local['rows']==state['rows'] and all(abs(x)<=.12 for pair in state['widths'] for x in pair),
                  'invalid native support')
        else:
            x = result['opening'][k]
            x['raw_verified'] = x['verified']
            verified = bool(verified and x['fixed'] and x['normal'] and x.get('registered',True))
            x['verified'] = verified
        state.update(authorized=accepted,verified=verified,decision=decision,clock=clock,
                     loaded_normal=healthy,relative_normal=relative,local_verified=local['verified'])
    if checks:
        actions = d['cycles']['2']['actions']
        check(len(actions)>=2 and (len(actions)==2 or checks[SECOND]['authorized'])
              and (not result['third_cut'] or checks[END]['authorized']),'unexplained cutting motion')
        if SECOND in checks:
            check(all(d[FIRST][k]==d[SECOND][k] for k in ('q','jaws')) and
                  checks[SECOND]['tick']==checks[FIRST]['tick']+1,'moved during confirmation')
    return result


def summarize(rows):
    report = prior.summarize(rows)
    matched = steps = images = retained = closed = opening = errors = 0
    times = []
    for item in rows.values():
        p = item['prefix']['surface']
        check(p['matched']==all(p['flags'].values()) and p['steps']+p['additional_steps']==item['steps']
              and p['flags']['pixels']==(not p['mismatched']),'inconsistent paired trial')
        matched += p['matched']
        steps += p['steps']
        images += p['images']
        if p['steps']<515:
            retained += p['retained']
        group = item['surface']
        check(list(group)==list(live.TAGS[2:2+len(group)]) and
              (not group or p['steps']==515),'different exposure order')
        for i,(k,x) in enumerate(group.items(),2):
            check(x['tick']==live.control.TICKS[i] and (x['authorized'] or x['tick']==item['steps'])
                  and (not x['verified'] or x['authorized'] and x['relative_normal'] and x['loaded_normal']
                       and x['local_verified'] and x['decision']['consistent'] and x['clock']['functional']),
                  'unconfirmed surface use')
            errors += int(x['authorized'] and not x['verified'])
            if 'clock' in x:
                times.append(x['clock']['ms'])
        closed += int(all(k in group and group[k]['verified'] for k in CLOSED))
        opening += int(START in group)
    ok = bool(matched==4 and retained==report['paired_confirmations']==closed==report['exact_third']==2
              and not errors and not report['off_axis'] and not report['false_added'])
    return dict(report,surface_matched=matched,surface_steps=steps,surface_images=images,earlier_stops=retained,
                stationary_verified=closed,reached_open=opening,unverified_decisions=errors,
                support_ms=times,support_within_200_ms=sum(t<=200. for t in times),progress=ok)


def predict(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=base.schedule,observe=observe):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix),patch.object(exp.independent,'movement',previous.movement):
        dual.score(exp,pin)


def compare(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=base.schedule,grade=grade,summarize=summarize):
        dual.compare(exp,pin)
