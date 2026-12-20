"""Independent camera-visit, local support, wide corroboration and matched motion audit."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_pooled_resume_audit as prior
import phase4_pooled_visit_audit as visits
import run_phase4_pooled_resume_v2 as origin
import phase4_rim_resume as live
from phase4_pooled_resume_audit import parent,dual,base,sync,previous,ROOT,check,read,evidence,sha
from phase4_dual_confirmation_audit import camera,packet,session,START,material
from phase4_rim_resume import TAGS,RETURNS,END,PARK

ORIGINAL = dual.shutter


def plan(exp,pin):
    s = prior.plan(exp,pin)
    for m in (prior,visits,origin,live,live.fixed,live.envelope,live.envelope.surface,live.envelope.rim):
        path = Path(m.__file__)
        s['inputs'][path.relative_to(ROOT).as_posix()] = sha(path)
    path = Path(__file__)
    s['inputs'][path.relative_to(ROOT).as_posix()] = sha(path)
    return s


def review(d):
    """Third-park and fourth-park exposures precede the review at their respective timestamps."""
    if 'fifth' not in d:
        visits.visits(d)
        return
    fourth,fifth = d['fourth'],d['fifth']
    park = d['fourth_park']
    check(fourth['returned']==d['before_fifth']==fifth['guards'][0]['actual']
          and fifth['returned']==fifth['guards'][-1]['actual']==d['station_audit']
          and fourth['sensor']==fifth['sensor'] and fourth['render_targets']==fifth['render_targets']
          and fourth['stamp']<fifth['stamp']==park['stamp'] and fifth['work']==d['cycles']['3']['work']
          and fifth['work']['digest']==park['digest'],'different final review')
    before = dict(d,station_audit=d['before_fifth'])
    del before['fifth']
    visits.visits(before)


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
    check(i in (0,1,2,3,6,7) and key=='dual_'+hd and serial==30+i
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
    log = d.get('rim_evidence',{})
    if TAGS[0] not in d:
        check(not log,'unscheduled confirmation')
        return rows
    live.previous.confirmed(d)
    replay = read(folder.parent/'chain/predictions.json')[folder.name]['cycles']
    models = read(folder.parent/'registration.json')['binding']['dual_confirmation']['return_models']
    held = d['cycles']['3']['hold']
    latest = d['dual_evidence'][d['recovery']['observed'][-1]]['wide']
    def image(k):
        return dual.image(folder,files,k,d[k]['digest'])
    loaded = dual.image(folder,files,'arrival',axes['digest'])
    frames = {k:image(k) for k in ('second_park','split_wide_0',latest,END,*RETURNS,*('dual_'+j for j in RETURNS))}
    earlier = replay['2']['hold']
    pooled = loaded,axes,frames[END],earlier[END]
    refs = {j:(frames[j],earlier[j]) for j in RETURNS}
    checked = []
    for k in TAGS:
        if k not in d:
            continue
        fresh = replay['3']['hold'][k]
        proof = fresh.get('rim_check')
        check(fresh['ids']==held[k]['ids'] and fresh['reply']==held[k]['reply']
              and proof==held[k].get('rim_check'),'unmatched primary replay')
        if not proof:
            check(k not in log,'unexpected replacement')
            continue
        frames[k],frames['dual_'+k] = image(k),image('dual_'+k)
        shadow = dict(proof['shadow'],timing=dict(functional=False))
        rebuilt = live.local_check(pooled,refs,frames[k],shadow)
        check(rebuilt==proof and not proof['authority'] and proof['accepted']==fresh['timing']['functional']
              and (not proof['accepted'] or fresh['reply']['current']==proof['local']['current']),
              'wrong return, motion or support')
        rows[k]['rim_check'] = rebuilt
        if not d[k]['consumed']:
            check(k not in log,'continued on rejected support')
            continue
        rec = live.observe(d,frames,loaded,k,models)
        clock = log[k]['clock']
        check(base.content(rec)==base.content({a:v for a,v in log[k].items() if a!='clock'})
              and base.content(rec['pair']['view'])==base.content(rows[k]['view'])
              and clock==live.repeat.clock.assess(rec['accepted'],clock['ms'])
              and clock['ms']>=d[k]['clock']['ms'],'different wide confirmation')
        rows[k]['rim_pair'] = rec
        checked.append(k)
    check(checked==list(log),'unscheduled shutter')
    if any(not r['accepted'] for r in log.values()):
        check(not log[checked[-1]]['accepted'] and len(d['cycles']['3']['actions'])==1+TAGS.index(checked[-1])//2,
              'action after wide refusal')
    elif all(d[k]['consumed'] for k in TAGS if k in d):
        live.verify(d)
    return rows


def prefix(exp,name,d):
    result = prior.prefix(exp,name,d)
    copy = deepcopy(d)
    start = TAGS[0]
    if start in d:
        held = copy['cycles']['3']['hold']
        if 'rim_check' in held[start]:
            held[start] = held[start]['rim_check']['shadow']
    with patch.object(dual.baseline,'exp',origin):
        p = sync.PREFIX(exp,name,copy)
    files = read(origin.OUT/'lock.json')
    old = read(evidence(origin.OUT/name,files,'run.json'))
    a = read(evidence(origin.OUT/name,files,'result.json'))
    b = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'result.json'))
    n,flags = p['steps'],p['flags']
    check(n==len(a['monitor']) and n in (464,483,603),'changed parent endpoint')
    flags.update(contacts=a['monitor']==b['monitor'][:n],tracking=a['tracking']==b['tracking'][:n],
                 commands=old['recovery']['events']==d['recovery']['events'],
                 signed=old['return_checks']==d['return_checks'])
    if start in old:
        x,y = [t['cycles']['3'] for t in (old,copy)]
        check(n==603 and not old[start]['consumed'] and a['error']=='support refused at '+start and
              len(x['actions'])==1,'changed fourth approach')
        flags.update(actions=x['actions']==y['actions'][:1],shadow=live.active.core(x['hold'][start])==
                     live.active.core(y['hold'][start]),returns=all(
                     old['cycles']['2']['hold'][k]['pooled_check']==d['cycles']['2']['hold'][k]['pooled_check']
                     for k in RETURNS))
    p.update(matched=all(flags.values()),retained=n==len(b['monitor']) and a['error']==b.get('error'),
             source=origin.ID)
    result['rim'] = p
    return result


def in_band(spans):
    return list(spans)==list(material.STATIONS) and all(v['action']=='in_band' for v in spans.values())


def grade(exp,name,pred,b):
    result = prior.grade(exp,name,pred,b)
    folder,files = exp.OUT/name,read(exp.OUT/'lock.json')
    d = read(evidence(folder,files,'run.json'))
    log = result['rim'] = {}
    if TAGS[0] not in d:
        return result
    with np.load(evidence(folder,files,'support.npz'),allow_pickle=False) as f:
        nodes = f['nodes']
    for row in result['rows']:
        k = row['tag']
        if k not in TAGS or 'rim_check' not in pred[k]:
            continue
        item = pred[k]['rim_check']
        local = b['hold'][k]
        pair = pred[k].get('rim_pair')
        t = row['tick']
        check(item==d['cycles']['3']['hold'][k]['rim_check'] and item['accepted']==local['functional']
              and row['consumed']==bool(pair) and t==d[PARK]['steps']+session.bridge.chain.STEPS[TAGS.index(k)],
              'unverified fallback')
        ok = bool(pair and pair['accepted'])
        check(ok or t==len(nodes)==result['steps'] and not result['verified'],'motion after refusal')
        clock = d['rim_evidence'][k]['clock'] if pair else d[k]['clock']
        refs = {j:material.spans(nodes[d[j]['steps']-1],nodes[t-1]) for j in (END,*RETURNS)}
        check(clock['functional']==ok and (not ok or local['functional'] and row['local']=='in_band'
              and row['images']==pair['pair']['view']['images'][-2:]),'changed outcome')
        verified = bool(ok and local['verified'] and in_band(row['loaded']) and
                        all(in_band(refs[j]) for j in RETURNS) and row['relative']['full']['action']=='in_band')
        log[k] = dict(tick=t,images=row['images'],accepted=ok,paired=bool(pair),local=item['accepted'],
                      local_verified=local['verified'],references=refs,clock=clock,verified=verified,
                      normal=item['normal']['common'],surface=item['rim']['votes'],
                      rows=item['local']['rows'],spans=item['spans'],widths=item['local'].get('widths'))
    return result


def summarize(rows):
    s = prior.summarize(rows)
    old = read(origin.HOME/origin.ID/'dual/scores.json')
    matched = retained = advanced = verified = refused = steps = images = errors = 0
    times = []
    for name,r in rows.items():
        p = r['prefix']['rim']
        stop = old[name]
        flags = {'nodes','tcp','seed','pixels','movements','increments','readings','elapsed',
                 'contacts','tracking','commands','signed'}
        if p['steps']==603:
            flags.update(('actions','shadow','returns'))
        check(set(p['flags'])==flags and p['source']==origin.ID and p['matched']==all(p['flags'].values())
              and p['steps']==stop['steps'] and p['old_error']==stop['error'] and p['additional_steps']>=0
              and r['steps']==p['steps']+p['additional_steps'] and p['flags']['pixels']==(not p['mismatched'])
              and p['retained']==(not p['additional_steps'] and r['error']==stop['error']),'different control')
        matched += p['matched']
        steps += p['steps']
        images += p['images']
        retained += int(p['steps']<603 and p['retained'])
        records = {v['tag']:v for v in r['rows']}
        log = r['rim']
        check(list(log)==[k for k in TAGS if k in log] and (not log or p['steps']==603 and
              all(r['pooled'][j]['verified'] for j in RETURNS)),'unconfirmed third return')
        for k,a in log.items():
            row = records[k]
            valid = a['accepted'] and a['local_verified'] and in_band(row['loaded']) and all(
                in_band(a['references'][j]) for j in RETURNS) and row['relative']['full']['action']=='in_band'
            check(a['tick']==row['tick']==588+session.bridge.chain.STEPS[TAGS.index(k)]
                  and a['clock']['functional']==a['accepted'] and a['images']==row['images']
                  and a['verified']==valid and a['paired']==row['consumed']
                  and (a['accepted'] or r['steps']==a['tick']) and
                  (not a['accepted'] or a['paired'] and a['local'] and a['surface']['stable'] and
                   row['local']=='in_band' and len(a['normal'])>=3 and len(a['widths'])==2 and
                   all(v['accepted'] for v in a['spans'].values()) and
                   all(w['action']=='in_band' and w['rows']==a['rows'] for w in a['widths'])),
                  'inconsistent fourth evidence')
            times.append(a['clock']['ms'])
            verified += int(valid)
            refused += int(not a['accepted'])
            errors += int(a['accepted'] and not valid)
        advanced += int(p['steps']==603 and p['additional_steps']>0 and log.get(TAGS[0],{}).get('verified',False))
    return dict(s,rim_steps=steps,rim_images=images,rim_matched=matched,rim_retained=retained,
                rim_advanced=advanced,rim_verified=verified,rim_refused=refused,rim_errors=errors,
                rim_ms=times,rim_within_200_ms=sum(x<=200. for x in times),rim_progress=bool(
                    s['return_progress'] and matched==4 and advanced==retained==2 and not errors and not s['off_axis']))


def predict(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=base.schedule,observe=observe):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix),patch.object(exp.independent,'movement',previous.movement):
        dual.score(exp,pin)


def compare(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=base.schedule,shutter=shutter,grade=grade,summarize=summarize):
        dual.compare(exp,pin)
