"""Rebuild the causal site test from locked images before checking contacts and material."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_terminal_growth as slit
import phase4_sites_resume as live
import phase4_approach_resume_audit as prior
import run_phase4_approach_resume_v1 as origin
from phase4_approach_resume_audit import (parent,dual,base,sync,previous,ROOT,check,read,evidence,sha,
                                          material,in_band,schedule,shutter,session,PARK)
from phase4_sites_resume import TAGS,ANCHORS,RETURNS,END,CLOSED,OPEN

REFERENCE = (*RETURNS,*ANCHORS,*CLOSED)


def plan(exp,pin):
    spec = prior.plan(exp,pin)
    for p in (Path(__file__),*(Path(m.__file__) for m in
              (live,live.sites,live.sites.site,live.old,prior,origin,slit,slit.prior,slit.eye,slit.prior.split))):
        spec['inputs'][p.relative_to(ROOT).as_posix()] = sha(p)
    return spec


def aperture(folder,d):
    """Read before scoring. Include every available return, even without a consumed decision."""
    tags = {k:d[k]['steps'] for k in (*RETURNS,*slit.FINAL) if k in d}
    check(tuple(tags)==(*RETURNS,*slit.FINAL)[:len(tags)],'missing intervening return')
    raw = slit.prior.observe(folder.parent.name,folder.name,tags)
    return dict(raw=raw,pairs=slit.pairs(raw),authority=False)


def contrast(folder,d,pred,b,nodes,tcp):
    source = RETURNS[0]
    if source not in d:
        return {}
    record = pred[source]['aperture']
    check(record==aperture(folder,d) and not record['authority'],'different aperture replay')
    result = {}
    for k,x in record['pairs'].items():
        j,t = (v-1 for v in x['ticks'])
        i = 4 if k in slit.FINAL else 3
        e = b['damage']['events'][i-1]
        q = record['raw'][k]
        check(x['ids'][1:]==[d[z]['digest'] for z in (source,k)] and t+1==d[k]['steps']
              and j+1==d[source]['steps'] and q['tick']==t+1 and not x['result']['authority']
              and all(v['n']==0 for v in slit.validate(q['blank']).values()),'different terminal evidence')
        result[k] = dict(x,bands=slit.validate(q['reading']),edges=e['edges'],exact=e['exact'],
                         consumed=d[k]['consumed'],motion=not np.array_equal(tcp[j:t+1],np.broadcast_to(tcp[j],tcp[j:t+1].shape)),
                         physical=slit.prior.split.compare(nodes[j],nodes[t]))
    return result


def observe(folder,files,axes,radii):
    rows = prior.observe(folder,files,axes,radii)
    d = read(evidence(folder,files,'run.json'))
    if RETURNS[0] in d:
        rows[RETURNS[0]]['aperture'] = aperture(folder,d)
    active = d.get('site_evidence',{})
    if OPEN[0] not in d:
        check(not active,'unexpected site confirmation')
        return rows
    replay = read(folder.parent/'chain/predictions.json')[folder.name]['cycles']
    models = read(folder.parent/'registration.json')['binding']['dual_confirmation']['return_models']
    held = d['cycles']['3']['hold']
    current = replay['3']['hold']
    latest = d['dual_evidence'][d['recovery']['observed'][-1]]['wide']
    def image(k):
        return dual.image(folder,files,k,d[k]['digest'])
    loaded = dual.image(folder,files,'arrival',axes['digest'])
    frames = {k:image(k) for k in ('second_park','split_wide_0',latest,END,*REFERENCE,
                                     *('dual_'+j for j in REFERENCE))}
    earlier = replay['2']['hold']
    pooled = loaded,axes,frames[END],earlier[END]
    refs = {j:(frames[j],earlier[j]) for j in RETURNS}
    anchors = {j:(frames[j],current[j]) for j in ANCHORS}
    closed = {j:(frames[j],current[j]) for j in CLOSED}
    ready = live.prepare(live.references(pooled,refs,anchors,current[CLOSED[-1]]['initial_reply']),closed)
    check(all(rows[j]['history_pair']['accepted'] for j in CLOSED),'missing pre-opening witness')
    checked = []
    for k in OPEN:
        if k not in d:
            continue
        fresh = current[k]
        proof = fresh.get('site_check')
        check(fresh['ids']==held[k]['ids'] and fresh['reply']==held[k]['reply'] and
              proof==held[k].get('site_check'),'different site replay')
        if proof is None:
            check(k not in active and not (ready and 'history_check' in fresh),'skipped intervention')
            continue
        frames[k],frames['dual_'+k] = image(k),image('dual_'+k)
        before = proof['shadow']
        original = before['history_check']
        primary = dict(original['shadow'],timing=dict(functional=False))
        history = live.old.reconstruct(pooled,refs,anchors,frames[k],primary,k)
        check(history==original and not history['authority'] and before['ids']==primary['ids']
              and before['initial_reply']==primary['initial_reply'] and
              before['reply']==(dict(before['initial_reply'],current=original['result']['current'])
              if original['accepted'] else primary['reply']),'different original approach')
        event = dict(before,timing=dict(functional=history['accepted']))
        rec = live.reconstruct(pooled,refs,anchors,closed,frames[k],event,k,ready)
        check(rec==proof and not proof['authority'] and rec['accepted']==fresh['timing']['functional']
              and (not rec['accepted'] or fresh['reply']['current']==rec['current']),
              'different optical registration')
        rows[k]['site_check'] = rec
        if not d[k]['consumed']:
            check(k not in active and list(held)[-1]==k,'continued after refusal')
            continue
        pair = live.observe(d,frames,loaded,k,models)
        clock = active[k]['clock']
        check(base.content(pair)==base.content({a:v for a,v in active[k].items() if a!='clock'})
              and base.content(pair['pair']['view'])==base.content(rows[k]['view'])
              and clock==live.repeat.clock.assess(pair['accepted'],clock['ms'])
              and clock['ms']>=d[k]['clock']['ms'],'unbound shaft comparison')
        rows[k]['site_pair'] = pair
        checked.append(k)
    check(checked==list(active),'missing or additional wide checks')
    if any(not item['accepted'] for item in active.values()):
        key = checked[-1]
        check(not active[key]['accepted'] and len(d['cycles']['3']['actions'])==3+OPEN.index(key)
              and list(held)[-1]==key,'motion after wide refusal')
    elif all(d[k]['consumed'] for k in OPEN if k in d):
        live.verify(d)
    return rows


def prefix(exp,name,d):
    result = prior.prefix(exp,name,d)
    copy = deepcopy(d)
    if OPEN[0] in d:
        held = copy['cycles']['3']['hold']
        for k in OPEN:
            if 'site_check' in held.get(k,{}):
                held[k] = held[k]['site_check']['shadow']
    with patch.object(dual.baseline,'exp',origin):
        p = sync.PREFIX(exp,name,copy)
    files = read(origin.OUT/'lock.json')
    old = read(evidence(origin.OUT/name,files,'run.json'))
    a = read(evidence(origin.OUT/name,files,'result.json'))
    b = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'result.json'))
    n,flags = p['steps'],p['flags']
    check(n==len(a['monitor']) and n in (464,483,623,638),'changed parent endpoint')
    flags.update(contacts=a['monitor']==b['monitor'][:n],tracking=a['tracking']==b['tracking'][:n],
                 commands=old['recovery']['events']==d['recovery']['events'],
                 signed=old['return_checks']==d['return_checks'])
    if OPEN[0] in old:
        x,y = [z['cycles']['3'] for z in (old,copy)]
        end = OPEN[(623,638).index(n)]
        count = 3+OPEN.index(end)
        check(all(old[j]['consumed'] for j in CLOSED) and not old[end]['consumed']
              and a['error']=='support refused at '+end and len(x['actions'])==count,'different parent')
        flags.update(actions=x['actions']==y['actions'][:count],
                     closed=all(x['hold'][j]['history_check']==y['hold'][j]['history_check'] for j in CLOSED),
                     readings_open=all(live.live.active.core(x['hold'][j])==y['hold'][j]
                                       for j in OPEN if j in x['hold']),
                     returns=all(old['cycles']['2']['hold'][j]['pooled_check']==d['cycles']['2']['hold'][j]['pooled_check']
                                 for j in RETURNS))
    p.update(matched=all(flags.values()),retained=n==len(b['monitor']) and a['error']==b.get('error'),
             source=origin.ID)
    result['sites'] = p
    return result


def grade(exp,name,pred,b):
    result = prior.grade(exp,name,pred,b)
    log = result['sites'] = {}
    result['aperture'] = {}
    if RETURNS[0] not in pred:
        return result
    folder,files = exp.OUT/name,read(exp.OUT/'lock.json')
    d = read(evidence(folder,files,'run.json'))
    with np.load(evidence(folder,files,'support.npz'),allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
    result['aperture'] = contrast(folder,d,pred,b,nodes,tcp)
    for row in result['rows']:
        k = row['tag']
        if k not in OPEN or 'site_check' not in pred[k]:
            continue
        item = pred[k]['site_check']
        local,pair,t = b['hold'][k],pred[k].get('site_pair'),row['tick']
        check(item==d['cycles']['3']['hold'][k]['site_check'] and item['accepted']==local['functional']
              and row['consumed']==bool(pair) and t==d[PARK]['steps']+session.bridge.chain.STEPS[TAGS.index(k)]
              and all(np.array_equal(tcp[t-1],tcp[d[j]['steps']-1]) for j in REFERENCE),
              'unverified intervention or traction motion')
        ok = bool(pair and pair['accepted'])
        check(ok or t==len(nodes)==result['steps'] and not result['verified'],'motion after refusal')
        clock = d['site_evidence'][k]['clock'] if pair else d[k]['clock']
        refs = {j:material.spans(nodes[d[j]['steps']-1],nodes[t-1]) for j in (END,*REFERENCE)}
        check(clock['functional']==ok and (not ok or local['functional'] and row['local']=='in_band'
              and row['images']==pair['pair']['view']['images'][-2:]),'changed outcome')
        verified = bool(ok and local['verified'] and in_band(row['loaded']) and
                        all(in_band(v) for v in refs.values()) and row['relative']['full']['action']=='in_band')
        past = item['shadow']['history_check']
        fits = {j:{a:f.get(a) for a in ('images','widths','rows','assessment','accepted','same','separate')}
                for j,f in item['test']['pair'].items()}
        motion = {j:v['bracket'] for group in ('stationary','approach','closed')
                  for j,v in pair[group].items()} if pair else {}
        log[k] = dict(tick=t,images=row['images'],accepted=ok,paired=bool(pair),local=item['accepted'],
                      local_verified=local['verified'],references=refs,clock=clock,verified=verified,
                      original=past['accepted'],proxy=past['result'].get('widths',{}).get(END),
                      ready=item['ready'],stable=item['stable'],past=item['past'],preserved=item['preserved'],
                      corroborated=item['corroborated'],aligned=item['aligned'],spans=item['spans'],
                      fits=fits,agreement=item['test']['agreement'],motion=motion,sites=item['test']['stable'])
    return result


def supported(item,data):
    ready = item['ready']
    check(item['local'] and item['paired'] and item['stable'] and item['preserved'] and
          item['corroborated'] and item['aligned'] and item['agreement'] and item['sites']['every']
          and len(item['past'])==2 and all(v['not_contradicted'] for v in item['past'])
          and ready['images']==[data[j]['images'][0] for j in CLOSED] and ready['still']['every']
          and len(ready['jump'])==2 and all(v['median_mm'][0]>.12 for v in ready['jump'])
          and tuple(item['motion'])==REFERENCE and all(item['motion'].values())
          and tuple(item['spans'])==CLOSED and all(v['action']=='in_band' and v['rows']==ready['rows']
          for v in item['spans'].values()) and tuple(item['fits'])==RETURNS,'invalid site confirmation')
    for k,v in item['fits'].items():
        widths = v['widths']
        guard = live.sites.guard
        check(v['accepted'] and v['rows']==ready['rows'] and v['separate'] and all(v['same'].values())
              and v['images']==[data[k]['images'][0],item['images'][0]]
              and tuple(widths)==guard.BASES and all(w['action']=='in_band' for w in widths.values())
              and abs(widths[END]['e_out_mm']-item['proxy']['e_out_mm'])<=.12
              and v['assessment']['accepted'] and
              guard.evaluate(guard.history.history(widths,v['rows']))==v['assessment'],'invalid site fit')


def check_aperture(r,data):
    keys = [k for k in (RETURNS[-1],*slit.FINAL) if k in data]
    check(list(r['aperture'])==keys,'missing paired return')
    for k,v in r['aperture'].items():
        start = data[RETURNS[0]]
        x = v['result']
        check(v['ticks']==[start['tick'],data[k]['tick']] and v['start']==RETURNS[0]
              and v['ids']==[r['first'][0],start['images'][0],data[k]['images'][0]]
              and not x['authority'] and not v['motion'] and v['consumed']==data[k]['consumed']
              and x['agreement']==(x['single'] and x['robust']) and not any(v['deleted'][m] for m in slit.METHODS)
              and all(abs(a['total_mm']-sum(a['terms_mm'].values()))<1.e-9 for a in v['physical'].values())
              and (k not in slit.FINAL or v['edges']['newly_dead_edges']==r['lost'] and r['closures']==4),
              'inconsistent aperture contrast')


def summarize(rows):
    s = prior.summarize(rows)
    old = read(origin.HOME/origin.ID/'dual/scores.json')
    matched = retained = advanced = verified = refused = steps = images = errors = 0
    times = []
    for n,r in rows.items():
        p = r['prefix']['sites']
        stop = old[n]
        flags = {'nodes','tcp','seed','pixels','movements','increments','readings','elapsed',
                 'contacts','tracking','commands','signed'}
        if p['steps'] in (623,638):
            flags.update(('actions','closed','readings_open','returns'))
        check(set(p['flags'])==flags and p['source']==origin.ID and p['matched']==all(p['flags'].values())
              and p['steps']==stop['steps'] and p['old_error']==stop['error'] and p['additional_steps']>=0
              and r['steps']==p['steps']+p['additional_steps'] and p['flags']['pixels']==(not p['mismatched'])
              and p['retained']==(not p['additional_steps'] and r['error']==stop['error']),'different control')
        matched += p['matched']
        retained += int(p['steps']<623 and p['retained'])
        steps += p['steps']
        images += p['images']
        log = r['sites']
        check(list(log)==[k for k in OPEN if k in log] and bool(log)==(p['steps'] in (623,638)),
              'unscheduled site check')
        data = {v['tag']:v for v in r['rows']}
        check_aperture(r,data)
        for k,item in log.items():
            row = data[k]
            ok = item['accepted']
            check(item['tick']==row['tick'] and item['images']==row['images']
                  and item['paired']==row['consumed'] and ok==item['clock']['functional']
                  and (ok or row['tick']==r['steps'] and not r['verified'])
                  and tuple(item['references'])==(END,*REFERENCE)
                  and item['verified']==bool(ok and item['local_verified'] and in_band(row['loaded'])
                  and row['relative']['full']['action']=='in_band' and all(in_band(x)
                  for x in item['references'].values())),'inconsistent material comparison')
            if ok:
                supported(item,data)
            times.append(item['clock']['ms'])
            verified += int(item['verified'])
            refused += int(not ok)
            errors += int(ok and not item['verified'])
        if p['steps'] in (623,638):
            key = OPEN[(623,638).index(p['steps'])]
            advanced += int(p['additional_steps']>0 and log.get(key,{}).get('verified',False))
    end = [v for r in rows.values() for k,v in r['aperture'].items() if k in slit.FINAL]
    return dict(s,terminal_views=len(end),terminal_complete_edges=sum(v['edges']['newly_dead_edges']==18 for v in end),
                terminal_signals={m:sum(v['result'][m] for v in end) for m in slit.METHODS},terminal_authority=False,
                sites_steps=steps,sites_images=images,sites_matched=matched,sites_retained=retained,
                sites_advanced=advanced,sites_verified=verified,sites_refused=refused,sites_errors=errors,
                sites_ms=times,sites_within_200_ms=sum(x<=200. for x in times),sites_progress=bool(
                    s['approach_progress'] and matched==4 and advanced==retained==2 and not errors and not s['off_axis']))


def predict(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=schedule,observe=observe):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix),patch.object(exp.independent,'movement',previous.movement):
        dual.score(exp,pin)


def compare(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=schedule,shutter=shutter,grade=grade,summarize=summarize):
        dual.compare(exp,pin)
