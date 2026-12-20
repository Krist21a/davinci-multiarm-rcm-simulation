"""Reconstruct passive terminal evidence before evaluating native contact, stroke and release."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_passive_resume as live
import phase4_sites_resume_audit as prior
import run_phase4_sites_resume_v1 as origin
from phase4_sites_resume_audit import (parent,dual,base,sync,previous,ROOT,check,read,evidence,sha,
                                       material,schedule,shutter,session,PARK)
from phase4_passive_resume import (REFERENCE,RETURNS,OPEN,FINAL,TAGS,terminal,banks)


def plan(exp,pin):
    spec = prior.plan(exp,pin)
    for p in (Path(__file__),*(Path(m.__file__) for m in
              (live,live.old,banks,banks.rays,banks.ray,banks.bank,terminal,prior,origin))):
        spec['inputs'][p.relative_to(ROOT).as_posix()] = sha(p)
    return spec


def observe(folder,files,axes,radii):
    rows = prior.observe(folder,files,axes,radii)
    d = read(evidence(folder,files,'run.json'))
    log = d.get('terminal_evidence',{})
    if FINAL[0] not in d:
        check(not log,'unscheduled terminal check')
        return rows
    replay = read(folder.parent/'chain/predictions.json')[folder.name]['cycles']
    models = read(folder.parent/'registration.json')['binding']['dual_confirmation']['return_models']
    held = d['cycles']['3']['hold']
    current = replay['3']['hold']
    def image(k):
        return dual.image(folder,files,k,d[k]['digest'])
    loaded = dual.image(folder,files,'arrival',axes['digest'])
    frames = {k:image(k) for k in ('second_park','split_wide_0',PARK,OPEN[-1],*live.references(d,FINAL[0]))}
    park = frames[PARK],replay['2']['hold'][PARK]
    arrival = frames[OPEN[-1]],current[OPEN[-1]]
    checked = []
    for j,k in enumerate(FINAL):
        if k not in d:
            continue
        frames[k],frames['dual_'+k] = image(k),image('dual_'+k)
        fresh = current[k]
        event = held[k]
        proof = fresh.get('passive_check')
        check(proof==event.get('passive_check') and fresh['ids']==event['ids']
              and fresh['reply']==event['reply'] and fresh['passive']==event['passive']
              and fresh['passive']==terminal.permission(dict(fresh,timing=fresh['active_test']),35+j,False)
              and fresh['passive']['requested_m']==0. and fresh['timing']['functional']==fresh['passive']['accepted'],
              'changed passive reading')
        if proof:
            primary = dict(proof['shadow'],timing=dict(functional=False))
            rec = live.reconstruct(park,arrival,frames[k],primary)
            check(rec==proof and not rec['authority'] and rec['accepted']==fresh['timing']['functional']
                  and not fresh['active_test']['functional'] and
                  (not rec['accepted'] or fresh['reply']['current']==rec['current'])
                  and all(rows[x]['site_pair']['accepted'] for x in OPEN),'different post-cut surface')
            rows[k]['passive_check'] = rec
        if not d[k]['consumed']:
            check(k not in log and list(held)[-1]==k and 'fifth' not in d,'activity after refusal')
            continue
        if proof is None and not checked:
            check(k not in log,'unexpected intervention')
            continue
        item = live.observe(d,frames,loaded,k,models)
        clock = log[k]['clock']
        check(base.content(item)==base.content({a:v for a,v in log[k].items() if a!='clock'})
              and base.content(item['pair']['view'])==base.content(rows[k]['view'])
              and clock==live.repeat.clock.assess(item['accepted'],clock['ms'])
              and clock['ms']>=d[k]['clock']['ms'],'changed evidence or clock')
        rows[k]['passive_pair'] = item
        checked.append(k)
    check(checked==list(log),'unexpected paired evidence')
    if any(not v['accepted'] for v in log.values()):
        check(not log[checked[-1]]['accepted'] and list(held)[-1]==checked[-1] and 'fifth' not in d,
              'continued past wide veto')
    if 'fifth' in d or 'withdrawal' in d:
        live.verify(d,True)
    return rows


def prefix(exp,name,d):
    result = prior.prefix(exp,name,d)
    copy = deepcopy(d)
    k = FINAL[0]
    if k in d:
        held = copy['cycles']['3']['hold']
        if 'passive_check' in held[k]:
            held[k] = held[k]['passive_check']['shadow']
    with patch.object(dual.baseline,'exp',origin):
        p = sync.PREFIX(exp,name,copy)
    files = read(origin.OUT/'lock.json')
    old = read(evidence(origin.OUT/name,files,'run.json'))
    a = read(evidence(origin.OUT/name,files,'result.json'))
    b = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'result.json'))
    n,flags = p['steps'],p['flags']
    check(n==len(a['monitor']) and n in (464,483,691),'changed parent endpoint')
    flags.update(contacts=a['monitor']==b['monitor'][:n],tracking=a['tracking']==b['tracking'][:n],
                 commands=old['recovery']['events']==d['recovery']['events'],
                 signed=old['return_checks']==d['return_checks'])
    if k in old:
        x,y = [z['cycles']['3'] for z in (old,copy)]
        check(n==691 and all(old[j]['consumed'] for j in OPEN) and not old[k]['consumed']
              and a['error']=='support refused at '+k and len(x['actions'])==8,'different control')
        raw = {j:v for j,v in live.live.active.core(x['hold'][k]).items() if j not in ('active_test','passive')}
        flags.update(actions=x['actions']==y['actions'],
                     openings=all(x['hold'][j]['site_check']==y['hold'][j]['site_check'] for j in OPEN),
                     missing=raw==y['hold'][k],
                     original_cut=a['tissue']['cut_events']==b['tissue']['cut_events'])
    p.update(matched=all(flags.values()),retained=n==len(b['monitor']) and a['error']==b.get('error'),
             source=origin.ID)
    result['passive'] = p
    return result


def truth(row):
    return bool(row['loaded']['full']['action']=='in_band' and
                all(v['action'] in ('in_band','overstretch_veto') for v in row['loaded'].values()))


def grade(exp,name,pred,b):
    result = prior.grade(exp,name,pred,b)
    log = result['passive'] = {}
    result['reviewed'] = False
    if FINAL[0] not in pred:
        return result
    folder,files = exp.OUT/name,read(exp.OUT/'lock.json')
    d = read(evidence(folder,files,'run.json'))
    result['reviewed'] = 'fifth' in d
    result['review'] = dict(accepted=d.get('fifth',{}).get('accepted',False),
                            receipt=b['visits'].get('fifth'),complete=d.get('released',False))
    with np.load(evidence(folder,files,'support.npz'),allow_pickle=False) as f:
        tcp = f['tcp']
    for row in result['rows']:
        k = row['tag']
        if k not in FINAL:
            continue
        local = b['hold'][k]
        held = d['cycles']['3']['hold'][k]
        t = row['tick']
        proof = pred[k].get('passive_check')
        pair = pred[k].get('passive_pair')
        ok = bool(pair and pair['accepted'])
        motion = {j:v['bracket'] for j,v in pair['motion'].items()} if pair else {}
        start = d[d['recovery']['observed'][-1]]['steps']
        check(t==d[PARK]['steps']+session.bridge.chain.STEPS[TAGS.index(k)]
              and np.all(tcp[start-1:t]==tcp[start-1]) and row['consumed']==bool(pair)
              and row['local']==held['passive']['action'] and proof==held.get('passive_check')
              and (ok or t==result['steps'] and not result['verified'] and not result['reviewed']),
              'changed chronology or unconfirmed movement')
        clock = d['terminal_evidence'][k]['clock'] if pair else d[k]['clock']
        check(clock['functional']==ok and (not ok or local['functional'] and
              row['images']==pair['pair']['view']['images'][-2:]),'different decision')
        verified = bool(ok and local['verified'] and truth(row))
        limit = proof and proof['local']['test'].get('bounds')
        log[k] = dict(tick=t,images=row['images'],accepted=ok,paired=bool(pair),local=local['functional'],
                      local_verified=local['verified'],clock=clock,verified=verified,
                      replaced=proof is not None,limits=limit,reading=held['reply']['current']['measurement'],
                      passive=held['passive'],family=pair['family'] if pair else None,motion=motion,
                      relative=pair['relative'] if pair else None,material=local.get('physical'))
    return result


def supported(item,k):
    m = item['reading']
    family = item['family']
    check(item['local'] and item['paired'] and item['passive']['accepted'] and item['passive']['requested_m']==0.
          and item['passive']['transition']==('CONFIRM_SECOND_READ' if k==FINAL[0] else 'COMPLETE')
          and terminal.no_pull(m['action'],m['e_out_mm'],m['MAD_out_mm'])
          and item['passive']['action']==m['action'] and family['accepted'] and not family['authority']
          and family['labels']['direct']=='quiet' and all(x in ('quiet','unresolved') for x in family['labels'].values())
          and family['bands']['near']['visible'] and family['bands']['middle']['visible']
          and not family['bands']['beyond']['visible'] and banks.passive(family['fits'])
          and len(item['motion'])==1+len(REFERENCE)+FINAL.index(k) and all(item['motion'].values()) and
          list(item['motion'])[1:]==['dual_'+v for v in REFERENCE+FINAL[:FINAL.index(k)]]
          and (item['relative'] is None if k==FINAL[0] else item['relative']['action']=='in_band'),
          'unconfirmed passive observation')
    if item['replaced']:
        bounds = item['limits']
        x = bounds['limits']['loaded']
        check(bounds['passive'] and not bounds['authority'] and bounds['combinations']>0 and
              tuple(bounds['limits'])==banks.rays.CHANNELS and x['low']-1.e-9<=m['e_out_mm']<=x['high']+1.e-9
              and m['MAD_out_mm']<=x['max_mad']+1.e-9 and all(y['low']<=y['high']<=.12 and
              y['passive'] and 0.<=y['max_mad']<=.15 for y in bounds['limits'].values()),'unsupported ray limits')


def review_receipt(r,log):
    receipt = r.get('review',{}).get('receipt')
    check(r['reviewed']==(receipt is not None),'missing or invented terminal review')
    if not r['reviewed']:
        check(not r['withdrawn'] and not r['released'] and not r['verified'],'release without review')
        return
    check(tuple(log)==FINAL and all(v['accepted'] for v in log.values())
          and log[FINAL[1]]['tick']==log[FINAL[0]]['tick']+1
          and r['review']['complete']==r['released'] and r['review']['accepted']==receipt['accepted']
          and len(receipt['measurements'])==4 and receipt['matched']==bool(receipt['accepted']
          and receipt['prefix']==9 and all(abs(v-9.)<=.80 for v in receipt['measurements']))
          and (not r['withdrawn'] or receipt['accepted']) and (not r['released'] or r['withdrawn']),
          'unconfirmed terminal review')
    if r['verified']:
        check(receipt['matched'] and r['released'] and all(v['verified'] for v in log.values())
              and r['lost']==18 and not r['off_axis'] and r['exact'],'unverified withdrawal')


def summarize(rows):
    s = prior.summarize(rows)
    old = read(origin.HOME/origin.ID/'dual/scores.json')
    matched = retained = advanced = verified = refused = steps = images = errors = 0
    times = []
    for n,r in rows.items():
        p = r['prefix']['passive']
        stop = old[n]
        flags = {'nodes','tcp','seed','pixels','movements','increments','readings','elapsed',
                 'contacts','tracking','commands','signed'}
        if p['steps']==691:
            flags.update(('actions','openings','missing','original_cut'))
        check(set(p['flags'])==flags and p['source']==origin.ID and p['matched']==all(p['flags'].values())
              and p['steps']==stop['steps'] and p['old_error']==stop['error'] and p['additional_steps']>=0
              and r['steps']==p['steps']+p['additional_steps'] and p['flags']['pixels']==(not p['mismatched'])
              and p['retained']==(not p['additional_steps'] and r['error']==stop['error']),'different control')
        matched += p['matched']
        retained += int(p['steps']<691 and p['retained'])
        steps += p['steps']
        images += p['images']
        log = r['passive']
        data = {v['tag']:v for v in r['rows']}
        check(list(log)==[k for k in FINAL if k in data] and bool(log)==(p['steps']==691),
              'unscheduled passive observations')
        for k,item in log.items():
            row = data[k]
            ok = item['accepted']
            check(item['tick']==row['tick'] and item['images']==row['images'] and
                  item['paired']==row['consumed'] and ok==item['clock']['functional']
                  and (ok or row['tick']==r['steps'] and not r['reviewed'] and not r['verified'])
                  and item['verified']==bool(ok and item['local_verified'] and truth(row)),
                  'inconsistent passive verification')
            if ok:
                supported(item,k)
            times.append(item['clock']['ms'])
            verified += int(item['verified'])
            refused += int(not ok)
            errors += int(ok and not item['verified'])
        review_receipt(r,log)
        advanced += int(p['steps']==691 and p['additional_steps']>0 and log[FINAL[0]]['verified'])
    return dict(s,passive_steps=steps,passive_images=images,passive_matched=matched,passive_retained=retained,
                passive_advanced=advanced,passive_verified=verified,passive_refused=refused,passive_errors=errors,
                passive_ms=times,passive_within_200_ms=sum(x<=200. for x in times),
                reviewed=sum(r['reviewed'] for r in rows.values()),
                passive_progress=bool(s['sites_progress'] and matched==4 and advanced==retained==2
                                      and not errors and not s['off_axis']))


def predict(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=schedule,observe=observe):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix),patch.object(exp.independent,'movement',previous.movement):
        dual.score(exp,pin)


def compare(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=schedule,shutter=shutter,grade=grade,summarize=summarize):
        dual.compare(exp,pin)
