"""Sealed optical replay and separate physical comparisons for the pre-motion support check."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_approach_resume as live
import phase4_stationary_resume_audit as prior
import run_phase4_stationary_resume_v1 as origin
from phase4_stationary_resume_audit import (parent,dual,base,sync,previous,ROOT,check,read,evidence,sha,
                                            material,in_band)
from phase4_rim_resume_audit import ORIGINAL,review,camera,packet,START,session,PARK
from phase4_approach_resume import TAGS,ANCHORS,APPROACH,RETURNS,END

STAGE = APPROACH[0]


def plan(exp,pin):
    spec = prior.plan(exp,pin)
    for p in (Path(__file__),*(Path(m.__file__) for m in
              (live,live.guard,live.guard.history,live.stationary,prior,origin))):
        spec['inputs'][p.relative_to(ROOT).as_posix()] = sha(p)
    return spec


def schedule(d):
    with patch.object(dual.session,'LATE',tuple(range(8))):
        return base.SCHEDULE(d)


def shutter(d,r,files,name,hd,key,serial):
    if 'fourth' not in d:
        return ORIGINAL(d,r,files,name,hd,key,serial)
    review(d)
    target = d['fourth']
    tick,stamp = d[hd]['steps'],d[hd]['stamp']
    park = d[PARK]['steps']
    tags = session.bridge.chain.tags(3)
    if hd not in tags:
        check(tick<=park and stamp<=target['stamp'],'earlier view after fourth review')
        return ORIGINAL(dict(d,station_audit=d['before_fourth']),r,files,name,hd,key,serial)
    i = tags.index(hd)
    v = d[key]
    p,lens = v['before'],v['lens']
    check(i in range(8) and key=='dual_'+hd and serial==30+i
          and tick==park+session.bridge.chain.STEPS[i] and ('fifth' not in d or stamp<=d['fifth']['stamp'])
          and v['paired_digest']==d[hd]['digest'] and v['hd']==hd and v['serial']==serial
          and v['steps']==tick and v['stamp']==stamp==r['monitor'][tick-1]['time_s']
          and abs(stamp-d['third']['stamp']-.05*(tick-START))<1.e-7
          and abs(stamp-target['stamp']-.05*(tick-park))<1.e-7 and
          v['entropy']==[d['seed'],463,serial] and p==v['after'] and
          v['clock']==camera.assess(True,v['clock']['ms']) and v['sha256']==files[name+'/'+key+'.npz'],
          'unbound fourth shutter')
    session.wide.validate(p,target,stamp)
    matrix = np.asarray(p['head']).reshape(3,4)
    pose = matrix[:,:3],matrix[:,3]
    after = d['before_fifth'] if 'fifth' in d else d['station_audit']
    check(packet.s.station(pose)==target['returned']==after and lens['start']==stamp
          and lens['restored'] is True and packet.base.matches(lens['original'],packet.REVIEW)
          and packet.base.matches(lens['wide'],packet.FIELD) and lens['wide']==[*p['size'],p['angle']]
          and packet.base.matches(lens['final'],tuple(lens['original'])),'fourth camera changed')
    return v['clock']['ms']


def observe(folder,files,axes,radii):
    rows = prior.observe(folder,files,axes,radii)
    d = read(evidence(folder,files,'run.json'))
    active = d.get('history_evidence',{})
    if STAGE not in d:
        check(not active,'unexpected approach confirmation')
        return rows
    replay = read(folder.parent/'chain/predictions.json')[folder.name]['cycles']
    models = read(folder.parent/'registration.json')['binding']['dual_confirmation']['return_models']
    held = d['cycles']['3']['hold']
    current = replay['3']['hold']
    latest = d['dual_evidence'][d['recovery']['observed'][-1]]['wide']
    def image(k):
        return dual.image(folder,files,k,d[k]['digest'])
    loaded = dual.image(folder,files,'arrival',axes['digest'])
    frames = {k:image(k) for k in ('second_park','split_wide_0',latest,END,*RETURNS,*ANCHORS,
                                     *('dual_'+j for j in (*RETURNS,*ANCHORS)))}
    earlier = replay['2']['hold']
    pooled = loaded,axes,frames[END],earlier[END]
    refs = {j:(frames[j],earlier[j]) for j in RETURNS}
    anchors = {j:(frames[j],current[j]) for j in ANCHORS}
    checked = []
    for k in APPROACH:
        if k not in d:
            continue
        fresh = current[k]
        proof = fresh.get('history_check')
        check(fresh['ids']==held[k]['ids'] and fresh['reply']==held[k]['reply'] and
              proof==held[k].get('history_check'),'different current measurement')
        if proof is None:
            check(k not in active,'unexpected intervention')
            continue
        frames[k],frames['dual_'+k] = image(k),image('dual_'+k)
        shadow = dict(proof['shadow'],timing=dict(functional=False))
        direct = {a:v for a,v in shadow.items() if a!='rim_check'}
        original = live.stationary.LOCAL(pooled,refs,frames[k],direct)
        check(('rim_check' in shadow)==(k in APPROACH[:2]) and
              original==shadow.get('rim_check',proof['extra']) and not original['accepted']
              and all(rows[j]['rim_pair']['accepted'] for j in ANCHORS),'different original surface')
        rec = live.reconstruct(pooled,refs,anchors,frames[k],shadow,k)
        check(rec==proof and not proof['authority'] and rec['accepted']==fresh['timing']['functional']
              and (not rec['accepted'] or fresh['reply']['current']==rec['result']['current']),
              'different ray, chord or motion estimate')
        rows[k]['history_check'] = rec
        if not d[k]['consumed']:
            check(k not in active,'continued after a refusal')
            continue
        pair = live.observe(d,frames,loaded,k,models)
        clock = active[k]['clock']
        check(base.content(pair)==base.content({a:v for a,v in active[k].items() if a!='clock'})
              and base.content(pair['pair']['view'])==base.content(rows[k]['view'])
              and clock==live.repeat.clock.assess(pair['accepted'],clock['ms'])
              and clock['ms']>=d[k]['clock']['ms'],'unbound wide pair or clock')
        rows[k]['history_pair'] = pair
        checked.append(k)
    check(checked==list(active),'missing or additional confirmations')
    if any(not item['accepted'] for item in active.values()):
        key = checked[-1]
        check(not active[key]['accepted'] and len(d['cycles']['3']['actions'])==(2,2,3,4)[APPROACH.index(key)]
              and list(held)[-1]==key,'motion after wide refusal')
    elif all(d[k]['consumed'] for k in APPROACH if k in d):
        live.verify(d)
    return rows


def prefix(exp,name,d):
    result = prior.prefix(exp,name,d)
    copy = deepcopy(d)
    if STAGE in d:
        held = copy['cycles']['3']['hold']
        held[STAGE] = held[STAGE]['history_check']['shadow']
    with patch.object(dual.baseline,'exp',origin):
        p = sync.PREFIX(exp,name,copy)
    files = read(origin.OUT/'lock.json')
    old = read(evidence(origin.OUT/name,files,'run.json'))
    a = read(evidence(origin.OUT/name,files,'result.json'))
    b = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'result.json'))
    n,flags = p['steps'],p['flags']
    check(n==len(a['monitor']) and n in (464,483,619),'changed parent endpoint')
    flags.update(contacts=a['monitor']==b['monitor'][:n],tracking=a['tracking']==b['tracking'][:n],
                 commands=old['recovery']['events']==d['recovery']['events'],
                 signed=old['return_checks']==d['return_checks'])
    if STAGE in old:
        x,y = [z['cycles']['3'] for z in (old,copy)]
        check(n==619 and all(old[j]['consumed'] for j in ANCHORS) and not old[STAGE]['consumed']
              and a['error']=='support refused at '+STAGE and len(x['actions'])==2,'different parent')
        flags.update(actions=x['actions']==y['actions'][:2],
                     anchors=all(x['hold'][j]['rim_check']==y['hold'][j]['rim_check'] for j in ANCHORS),
                     missing=live.live.active.core(x['hold'][STAGE])==y['hold'][STAGE],
                     returns=all(old['cycles']['2']['hold'][j]['pooled_check']==d['cycles']['2']['hold'][j]['pooled_check']
                                 for j in RETURNS))
    p.update(matched=all(flags.values()),retained=n==len(b['monitor']) and a['error']==b.get('error'),
             source=origin.ID)
    result['approach'] = p
    return result


def grade(exp,name,pred,b):
    result = prior.grade(exp,name,pred,b)
    log = result['approach'] = {}
    if STAGE not in pred:
        return result
    folder,files = exp.OUT/name,read(exp.OUT/'lock.json')
    d = read(evidence(folder,files,'run.json'))
    with np.load(evidence(folder,files,'support.npz'),allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
    for row in result['rows']:
        k = row['tag']
        if k not in APPROACH or 'history_check' not in pred[k]:
            continue
        item = pred[k]['history_check']
        local,pair,t = b['hold'][k],pred[k].get('history_pair'),row['tick']
        check(item==d['cycles']['3']['hold'][k]['history_check'] and item['accepted']==local['functional']
              and row['consumed']==bool(pair) and t==d[PARK]['steps']+session.bridge.chain.STEPS[TAGS.index(k)]
              and all(np.array_equal(tcp[t-1],tcp[d[j]['steps']-1]) for j in (*RETURNS,*ANCHORS)),
              'unverified intervention or traction motion')
        ok = bool(pair and pair['accepted'])
        check(ok or t==len(nodes)==result['steps'] and not result['verified'],'motion after refusal')
        clock = d['history_evidence'][k]['clock'] if pair else d[k]['clock']
        refs = {j:material.spans(nodes[d[j]['steps']-1],nodes[t-1]) for j in (END,*RETURNS,*ANCHORS)}
        check(clock['functional']==ok and (not ok or local['functional'] and row['local']=='in_band'
              and row['images']==pair['pair']['view']['images'][-2:]),'changed outcome')
        verified = bool(ok and local['verified'] and in_band(row['loaded']) and
                        all(in_band(refs[j]) for j in (*RETURNS,*ANCHORS))
                        and row['relative']['full']['action']=='in_band')
        r = item['result']
        log[k] = dict(tick=t,images=row['images'],accepted=ok,paired=bool(pair),local=item['accepted'],
                      local_verified=local['verified'],references=refs,clock=clock,verified=verified,
                      distance=item['distance'],stable=item['stable'],surface=item['rim']['votes'],
                      normal=item['normal']['common'],consistent=item['consistent'],assessment=item['assessment'],
                      rows=r['rows'],stations=r['stations'],widths=r.get('widths'),readable=r['accepted'],
                      motion={j:v['bracket'] for j,v in {**pair['stationary'],**pair['approach']}.items()}
                      if pair else {})
    return result


def summarize(rows):
    s = prior.summarize(rows)
    old = read(origin.HOME/origin.ID/'dual/scores.json')
    matched = retained = advanced = verified = refused = steps = images = errors = 0
    times = []
    for n,r in rows.items():
        p = r['prefix']['approach']
        stop = old[n]
        flags = {'nodes','tcp','seed','pixels','movements','increments','readings','elapsed',
                 'contacts','tracking','commands','signed'}
        if p['steps']==619:
            flags.update(('actions','anchors','missing','returns'))
        check(set(p['flags'])==flags and p['source']==origin.ID and p['matched']==all(p['flags'].values())
              and p['steps']==stop['steps'] and p['old_error']==stop['error'] and p['additional_steps']>=0
              and r['steps']==p['steps']+p['additional_steps'] and p['flags']['pixels']==(not p['mismatched'])
              and p['retained']==(not p['additional_steps'] and r['error']==stop['error']),'different control')
        matched += p['matched']
        retained += int(p['steps']<619 and p['retained'])
        steps += p['steps']
        images += p['images']
        log = r['approach']
        check(list(log)==[k for k in APPROACH if k in log] and bool(log)==(p['steps']==619),
              'unscheduled history check')
        data = {v['tag']:v for v in r['rows']}
        for k,item in log.items():
            row = data[k]
            ok = item['accepted']
            check(item['tick']==row['tick'] and item['images']==row['images']
                  and item['paired']==row['consumed'] and ok==item['clock']['functional']
                  and item['verified']==bool(ok and item['local_verified'] and in_band(row['loaded'])
                  and row['relative']['full']['action']=='in_band' and all(in_band(item['references'][j])
                  for j in (*RETURNS,*ANCHORS))),'inconsistent material comparison')
            if ok:
                status = live.guard.evaluate(live.guard.history.history(item['widths'],item['rows']))
                check(item['local'] and item['paired'] and item['readable'] and item['consistent']
                      and item['stable'] and item['distance']['accepted'] and status==item['assessment']
                      and status['accepted'] and list(item['motion'])==[*RETURNS,*ANCHORS]
                      and all(item['motion'].values()),'unsupported approach')
            times.append(item['clock']['ms'])
            verified += int(item['verified'])
            refused += int(not ok)
            errors += int(ok and not item['verified'])
        advanced += int(p['steps']==619 and p['additional_steps']>0 and log.get(STAGE,{}).get('verified',False))
    return dict(s,approach_steps=steps,approach_images=images,approach_matched=matched,approach_retained=retained,
                approach_advanced=advanced,approach_verified=verified,approach_refused=refused,approach_errors=errors,
                approach_ms=times,approach_within_200_ms=sum(x<=200. for x in times),approach_progress=bool(
                    s['bearing_progress'] and matched==4 and advanced==retained==2 and not errors and not s['off_axis']))


def predict(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=schedule,observe=observe):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix),patch.object(exp.independent,'movement',previous.movement):
        dual.score(exp,pin)


def compare(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=schedule,shutter=shutter,grade=grade,summarize=summarize):
        dual.compare(exp,pin)
