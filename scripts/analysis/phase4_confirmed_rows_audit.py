"""Reconstruct two optical witnesses before opening the physical records of the paired runs."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_dual_confirmation_audit as dual
from phase4_dual_confirmation_audit import read,sha,check,baseline,ROOT,HOME,SLOTS,lock,evidence,image
import phase4_confirmed_rows as reader

PLAN,OBSERVE,GRADE = dual.plan,dual.observe,dual.grade
SUMMARY = dual.summarize


def plan(exp,pin):
    result = PLAN(exp,pin)
    chain = exp.OUT/'chain'
    check(sha(chain/'lock.json')==read(exp.OUT/'recovery/start.json')['chain']
          and read(chain/'lock.json')==lock(chain),'changed independent HD observations')
    result['inputs'][Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    result['chain'] = sha(chain/'lock.json')
    return result


def content(x):
    if isinstance(x,dict):
        return {k:content(v) for k,v in x.items() if k!='ms'}
    if isinstance(x,list):
        return [content(v) for v in x]
    return x


def observe(folder,files,axes,radii):
    rows = OBSERVE(folder,files,axes,radii)
    d = read(evidence(folder,files,'run.json'))
    replay = read(folder.parent/'chain/predictions.json')[folder.name].get('cycles',{})
    original = d['cycles'].get('2',{}).get('hold',{})
    fresh = replay.get('2',{}).get('hold',{})
    check(list(original)==list(fresh),'changed support order')
    log = {}
    for hd in reader.TAGS:
        if hd not in original:
            continue
        proof = fresh[hd].get('correspondence')
        check(proof==original[hd].get('correspondence'),'changed correspondence evidence')
        if not proof or not proof['selected']:
            continue
        x = d['row_evidence'][hd]
        last = d['recovery']['observed'][-1]
        keys = ('second_park',dual.session.key(0),last,d['dual_evidence'][last]['wide'],hd,'dual_'+hd)
        frames = {k:image(folder,files,k,d[k]['digest']) for k in keys}
        loaded = image(folder,files,'arrival',axes['digest'])
        check(proof['tracked']['current']==fresh[hd]['reply']['current']
              and fresh[hd]['timing']['functional'] and d[hd]['consumed']
              and all(d[tag]['consumed'] for tag in reader.optical.ANCHORS),'unconfirmed HD path')
        log[hd] = reader.evidence(d,frames,loaded,hd,radii,proof)
        accepted = reader.permit(log,hd)
        check(content(log[hd])==content({k:v for k,v in x.items() if k!='clock'})
              and content(log[hd]['report']['pairs']['park'])==content(rows[hd]['view'])
              and x['clock']==reader.repeat.clock.assess(accepted,x['clock']['ms'])
              and x['clock']['ms']>=d[hd]['clock']['ms'] and
              (hd!=reader.TAGS[1] or d[hd]['steps']==d[reader.TAGS[0]]['steps']+1 and
               all(d[hd][k]==d[reader.TAGS[0]][k] for k in ('q','jaws'))),'unreproduced optical veto')
        rows[hd]['witness'] = dict(log[hd],confirmed=accepted)
    check(list(log)==list(d.get('row_evidence',{})) and
          (not log or 'proof' not in d['cycles']['2'] or reader.permit(log,reader.TAGS[1])),
          'advanced without consecutive agreement')
    return rows


def prefix(exp,name,d):
    old = exp.control
    check(read(exp.SPEC)['controls'][SLOTS.index(name)]==old.ID and
          sha(old.OUT/'lock.json')==sha(HOME/old.ID/'lock.json')==read(exp.SPEC)['physical'],'wrong control')
    # Compare the raw rejected branch to the historical decision, not the new measurement.
    cycle = d['cycles'].get('2')
    shadow = d
    if cycle and reader.TAGS[0] in cycle['hold']:
        k = reader.TAGS[0]
        event = cycle['hold'][k]
        if 'correspondence' in event:
            before = dict(cycle['hold'],**{k:event['correspondence']['shadow']})
            shadow = dict(d,cycles=dict(d['cycles'],**{'2':dict(cycle,hold=before)}))
    with patch.object(baseline,'exp',old):
        result = baseline.prefix(exp,name,shadow)
    a,b = (read(evidence(m.OUT/name,read(m.OUT/'lock.json'),'result.json')) for m in (old,exp))
    n = result['steps']
    ref = read(HOME/old.ID/'recovery/scores.json')[name]
    x = read(evidence(old.OUT/name,read(old.OUT/'lock.json'),'run.json'))
    check(n==len(a['monitor'])==ref['support']['steps'] and n>=353,'incomplete control')
    def endorsements(run):
        return [(k,row['accepted'],content(row['view'])) for k,row in run['dual_evidence'].items()]
    flags = result['flags']
    flags.update(contacts=a['monitor']==b['monitor'][:n],tracking=a['tracking']==b['tracking'][:n],
                 physics=a['physics_sha256']==b['physics_sha256']==a['controller_sha256']==b['controller_sha256'],
                 endorsements=endorsements(x)==endorsements(d))
    result.update(source=old.ID,matched=all(flags.values()),old_confirmed=ref['recovery']['confirmed'],
                  old_restart=ref['recovery']['restarted'],old_closures=ref['closures'])
    return result


def grade(exp,name,pred,b):
    result = GRADE(exp,name,pred,b)
    d = read(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'run.json'))
    decisions = result['stationary_rows'] = {}
    for row in result['rows']:
        tag = row['tag']
        v = pred[tag].get('witness')
        if v is None:
            continue
        t = row['tick']
        physical = b['hold'][tag]
        log = d['row_evidence'][tag]
        ok = v['confirmed']
        check(physical['verified'] and row['consumed'] and
              (ok or t==result['steps'] and not result['verified']) and
              v['assessment']['images'][-2:]==row['images'] and not v['assessment']['authority']
              and log['clock']['functional']==ok,'unverified stage or motion after rejection')
        sample = v['tracked']
        with np.load(evidence(exp.OUT/name,read(exp.OUT/'lock.json'),'support.npz'),allow_pickle=False) as pack:
            nodes,tcp = pack['nodes'],pack['tcp']
            j = b['recovery']['end']-1
            fixed = np.array_equal(tcp[j:t],np.broadcast_to(tcp[j],tcp[j:t].shape))
            absolute = dual.material.spans(nodes[143],nodes[t-1])
            near,confirm = [d[k]['steps']-1 for k in reader.optical.ANCHORS]
            pairs = ((near,confirm),(near,t-1),(confirm,t-1))
            matched = [exp.independent.live.source.review.grade(m,nodes[a],nodes[z])
                       for m,(a,z) in zip(sample['relative'],pairs,strict=True)]
        check(absolute==row['loaded'] and fixed and all(q and q['agrees'] for q in matched),
              'incorrect relative measurement or moved grasper')
        decisions[tag] = dict(tick=t,confirmed=ok,rows=sample['current']['measurement']['rows'],
            relative=matched,measured_mm=sample['current']['measurement']['e_out_mm'],
            physical=physical['physical'],fixed=fixed,displaced=sample['incompatible'],clock=log['clock'])
    return result


def summarize(rows):
    result = SUMMARY(rows)
    selected = confirmed = advanced = 0
    timings = []
    for item in rows.values():
        log = item['stationary_rows']
        check(list(log)==list(reader.TAGS[:len(log)]) and all(
              x['fixed'] and x['physical']['agrees'] and x['displaced'] and len(x['rows'])>=3
              and x['confirmed']==x['clock']['functional'] and len(x['relative'])==3
              and all(p['agrees'] for p in x['relative']) for x in log.values()),'incomplete row checks')
        pair = len(log)==2 and all(x['confirmed'] for x in log.values())
        check(not log or pair or item['steps']==list(log.values())[-1]['tick'],'motion after veto')
        selected += len(log)
        confirmed += pair
        advanced += int(pair and item['steps']>log[reader.TAGS[1]]['tick'] and item['prefix']['matched'])
        timings.extend(x['clock']['ms'] for x in log.values())
    return dict(result,selected=selected,confirmed_placements=confirmed,advanced=advanced,
                combined_stage_ms=timings,stage_within_200_ms=sum(t<=200. for t in timings))


def predict(exp,pin):
    with patch.multiple(dual,plan=plan,observe=observe):
        dual.predict(exp,pin)


def score(exp,pin):
    with patch.multiple(dual,plan=plan,prefix=prefix):
        dual.score(exp,pin)


def compare(exp,pin):
    with patch.multiple(dual,plan=plan,grade=grade,summarize=summarize):
        dual.compare(exp,pin)
