"""Independently recover the proposed open support, matched actions and physical outcomes."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_open_sync_audit as sync
from phase4_open_sync_audit import (dual,baseline,read,sha,check,evidence,image,content,SLOTS,ROOT,HOME,
                                    TAGS,TICKS,PREFIX)
import phase4_open_registered as reader
import phase4_open_witness_screen as study
from phase4_open_registered import START,END

SCHEDULE = dual.schedule


def schedule(d):
    # Third stroke has a wide camera at opening and arrival. Fourth retains the original schedule.
    hidden = set(reader.bridge.chain.tags(3)[4:6])
    with patch.object(dual.session,'LATE',tuple(range(8))):
        return SCHEDULE({k:v for k,v in d.items() if k not in hidden})


def plan(exp,pin):
    cfg = sync.plan(exp,pin)
    for path in (Path(__file__),Path(sync.__file__),Path(reader.eye.__file__),
                 Path(reader.eye.contour.__file__),Path(study.__file__),Path(exp.replay.__file__)):
        cfg['inputs'][path.relative_to(ROOT).as_posix()] = sha(path)
    return cfg


def observe(folder,files,axes,radii):
    rows = sync.observe(folder,files,axes,radii)
    d = read(evidence(folder,files,'run.json'))
    if START not in rows:
        check('open_evidence' not in d and END not in rows,'missing opening')
        return rows
    held = read(folder.parent/'chain/predictions.json')[folder.name]['cycles']['2']['hold']
    active = d['cycles']['2']['hold']
    keys = d['recovery']['observed']
    last = keys[-1]
    def frame(k):
        return image(folder,files,k,d[k]['digest'])
    images = {k:frame(k) for k in ('second_park',dual.session.key(0),last,d['dual_evidence'][last]['wide'])}
    loaded = image(folder,files,'arrival',axes['digest'])
    results = {}
    hd = study.exp.hd
    with (patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        check(hd.hold.WORKER==study.flow.CALIBRATED,'different reference')
        for k in (START,END):
            if k not in rows:
                continue
            proof = held[k].get('open_check')
            check(proof==active[k].get('open_check') and
                  (not proof or k==END and proof['proposal']['usable']==held[k]['timing']['functional']),
                  'changed open registration')
            if proof:
                rows[k]['registration'] = proof
            if not d[k]['consumed']:
                continue
            images.update({key:frame(key) for key in (k,'dual_'+k)})
            _,direct = reader.repeat.primary.PRIMARY(ask,None,images[k])
            check(direct['ids'][0]==held[k]['ids'][1],'different direct observation')
            v = results[k] = reader.observe(d,images,loaded,k,direct['reply'],radii)
            allow = reader.permit(results,held,k)
            logged = d['open_evidence'][k]
            timing = logged['clock']
            check(content(v)==content({key:x for key,x in logged.items() if key!='clock'})
                  and content(v['report']['pairs']['park'])==content(rows[k]['view'])
                  and content(v['movement'])==content(rows[k]['sync'][0]['motion'])
                  and timing==reader.repeat.clock.assess(allow,timing['ms']) and timing['ms']>=d[k]['clock']['ms'],
                  'unreproduced primary checks')
            rows[k]['open'] = dict(v,accepted=allow)
    check(list(results)==list(d.get('open_evidence',{})),'changed primary sequence')
    return rows


def prefix(exp,name,d):
    old = exp.control
    check(read(exp.SPEC)['controls'][SLOTS.index(name)]==old.ID and
          sha(old.OUT/'lock.json')==sha(HOME/old.ID/'lock.json')==read(exp.SPEC)['physical'],'wrong parent')
    held = d['cycles'].get('2',{}).get('hold',{})
    shadow = d
    if 'open_check' in held.get(END,{}):
        raw = held[END]['open_check']['shadow']
        history = dict(held,**{END:raw})
        cycle = dict(d['cycles']['2'],hold=history)
        shadow = dict(d,cycles=dict(d['cycles'],**{'2':cycle}))
    with patch.object(baseline,'exp',old):
        result = PREFIX(exp,name,shadow)
    def get(m,key):
        return read(evidence(m.OUT/name,read(m.OUT/'lock.json'),key+'.json'))
    a,b = get(old,'result'),get(exp,'result')
    prior = get(old,'run')
    n = result['steps']
    ref = read(HOME/old.ID/'recovery/scores.json')[name]
    check(n==len(a['monitor'])==ref['support']['steps'] and n>=353,'wrong control length')
    def endorsements(x):
        return [(k,r['accepted'],content(r['view'])) for k,r in x['dual_evidence'].items()]
    def proof(x):
        return {k:content({f:y for f,y in v.items() if f!='clock'})
                for k,v in x.get('row_evidence',{}).items()}
    flags = result['flags']
    flags.update(contacts=a['monitor']==b['monitor'][:n],tracking=a['tracking']==b['tracking'][:n],
                 physics=a['physics_sha256']==b['physics_sha256']==a['controller_sha256']==b['controller_sha256'],
                 endorsements=endorsements(prior)==endorsements(d),placement=proof(prior)==proof(d))
    if END in prior:
        chain = prior['cycles']['2']
        actions = d['cycles']['2']['actions']
        flags.update(before_closure=chain['actions']==actions[:4] and len(chain['actions'])==4 and
                     d[END]['steps']==n and not prior[END]['consumed'] and a['error']=='support refused at '+END,
                     reservation=d['cycles']['2']['reserve']==chain['reserve'])
    else:
        flags.update(outcome=a['outcome']==b['outcome'] and a.get('error')==b.get('error')
                     and n==len(b['monitor']) and prior['closures']==d['closures'] and a['moves']==b['moves'])
    result.update(source=old.ID,matched=all(flags.values()),old_confirmed=ref['recovery']['confirmed'],
                  old_restart=ref['recovery']['restarted'],old_closures=ref['closures'])
    return result


def grade(exp,name,pred,b):
    result = sync.grade(exp,name,pred,b)
    files = read(exp.OUT/'lock.json')
    folder = exp.OUT/name
    d = read(evidence(folder,files,'run.json'))
    checks = result['opening'] = {}
    events = b['damage']['events']
    result['third_cut'] = events[2] if len(events)>=3 else None
    if START not in pred:
        check(not result['third_cut'] and result['closures']<=2,'closed without opening')
        return result
    with np.load(evidence(folder,files,'support.npz'),allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
    actions = d['cycles']['2']['actions']
    by_key = {v['tag']:v for v in result['rows']}
    reference = read(study.OUT/'predictions.json')[name]
    for j,k in enumerate((START,END)):
        if k not in pred:
            continue
        at = d[k]['steps']
        row = by_key[k]
        item = pred[k]
        fresh = item.get('open')
        check(row['tick']==at==TICKS[4+j] and row['consumed']==bool(fresh)
              and (fresh or len(nodes)==at and not result['verified']),'continued without geometry')
        if not fresh:
            continue
        obs = reference[k][0]
        report = {key:q for key,q in fresh.items() if key!='accepted'}
        clock = d['open_evidence'][k]['clock']
        fixed = np.array_equal(tcp[483:at],np.broadcast_to(tcp[483],tcp[483:at].shape))
        allowed = fresh['accepted']
        physical = b['hold'][k]
        check(fresh['images'][-2:]==row['images']==obs['images'] and not fresh['authority']
              and content(report)==content(obs['witness']) and allowed==clock['functional']
              and (allowed or len(nodes)==at and not result['verified']) and len(actions)>=3+j
              and (len(actions)==3+j or allowed and actions[3+j]['start']==d[k]['stamp'])
              and d[k]['decision']['encoder_mm']==obs['geometry']['mm'],'changed primary evidence')
        good = all(x['action']=='in_band' for x in row['loaded'].values())
        verified = bool(allowed and fixed and good and physical['verified'] and row['correct']
                        and row['label']=='quiet' and row['sync'][0]['bracket'])
        checks[k] = dict(tick=at,images=row['images'],accepted=allowed,clock=clock,
                         encoder_mm=d[k]['decision']['encoder_mm'],fixed=fixed,normal=good,
                         verified=verified,physical=physical['physical'])
        if k==END and 'registration' in item:
            receipt = item['registration']
            proposal = receipt['proposal']
            old = dict(receipt['shadow'],timing=dict(functional=False))
            check(proposal==obs['registration'] and reader.eye.review.original(old)==obs['original']
                  and reader.eye.fault(old) and proposal['usable'] and proposal['displaced']
                  and reader.eye.contour.verdict(proposal['registration'])==proposal['registration']['checks']
                  and proposal['registration']['checks']['registered'],'different recovered geometry')
            history = {h:d[h]['steps'] for h in TAGS[:-1]}
            grades = study.previous.original.assess(proposal['registration'],nodes,at,history)
            correct = study.previous.original.verified(grades,'registered')
            checks[k].update(verified=bool(verified and correct),displaced=proposal['displaced'],
                             measured=proposal['current']['measurement'],alarm=proposal['alarm'],
                             registered=correct,grades=grades)
    return result


def summarize(rows):
    report = sync.base.summarize(rows)
    accepted = verified = advanced = exact = pairs = 0
    timings = []
    for result in rows.values():
        prefix = result['prefix']
        group = result['opening']
        check(list(group)==[START,END][:len(group)] and
              prefix['old_closures']==2 and prefix['old_restart']==result['restarted'],'wrong comparison')
        seen = set()
        for row in result['rows']:
            if row['tag'] not in TAGS:
                continue
            seq = row['sync']
            images = [q for x in seq for q in x['images']]
            check(row['tick']==TICKS[TAGS.index(row['tag'])] and len(seq)==3
                  and seq[0]['images']==row['images'] and len(set(images))==6 and not seen.intersection(images)
                  and all(v['negatives']==4 and (not v['bracket'] or v['center']) for v in seq),
                  'changed passive exposures')
            pairs += 3
            seen.update(images)
        for i,(k,x) in enumerate(group.items()):
            check(x['tick']==TICKS[4+i] and x['accepted']==x['clock']['functional']
                  and (x['accepted'] or result['steps']==x['tick'])
                  and (not x['verified'] or x['accepted'] and x['fixed'] and x['normal']
                       and x['physical']['agrees'] and x['encoder_mm']<=.40),'wrong open checks')
            timings.append(x['clock']['ms'])
        both = len(group)==2 and all(x['accepted'] for x in group.values())
        changed = both and 'registered' in group[END]
        ok = changed and all(x['verified'] for x in group.values()) and group[END]['registered']
        matched = prefix['matched'] and prefix['old_error']=='support refused at '+END
        extra = matched and ok and prefix['additional_steps']>0 and prefix['steps']==group[END]['tick']
        cut = result['third_cut']
        check((not result['verified'] or ok) and (result['closures']<3 or both)
              and (not cut or result['closures']>=3) and (not changed or group[END]['displaced']
              and group[END]['alarm']['action']=='would_pull' and group[END]['measured']['action']=='in_band'),
              'unsupported third closure')
        accepted += int(changed)
        verified += int(ok)
        advanced += int(extra)
        exact += int(bool(extra and cut and cut['target']==7 and cut['passed'] and cut['exact'] and
                          cut['aligned'] and cut['edges']['newly_dead_edges']==14))
    return dict(report,paired_images=sum(r['prefix']['images'] for r in rows.values()),
                paired_steps=sum(r['prefix']['steps'] for r in rows.values()),synchronized=pairs,
                extra_steps=sum(r['prefix']['additional_steps'] for r in rows.values()),
                open_ms=timings,open_within_200_ms=sum(t<=200 for t in timings),
                registered=accepted,registered_verified=verified,open_advanced=advanced,
                exact_third=exact,paired_progress=report['matched_check'] and exact==advanced==verified==2)


def predict(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=schedule,observe=observe):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix):
        dual.score(exp,pin)


def compare(exp,pin):
    with patch.multiple(dual,plan=plan,schedule=schedule,grade=grade,summarize=summarize):
        dual.compare(exp,pin)
