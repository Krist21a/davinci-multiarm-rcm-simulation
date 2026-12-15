"""Read-only verification after publication of a projected study receipt.

Rebuild model probabilities from logged, ordered features and match the structural
and optical records. This neither runs a detector nor selects or trains a model.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_projected_batch as batch
from run_phase4_projected_batch import read,sha,check,development,qualification,pilot

MODELS = pilot.dev.models
TRAIN = development.HOME/'train-summary.json'
CALIBRATION = development.HOME/'calibration-summary.json'
PINS = ('ab99618a6114b5d1d7f1508014efe404387a314f3d25a853ee00382ff5402dc9',
        '5adb3f1abc011575aa213391f7eeeef300e98f02e29aaa2d33711f8abfe083bd',
        '2a2e756cf07046efa81419b5f8bf56b39d9864c6ca82c24c3b9baf440f59c7cb')
PARTS = ('calibration','evaluation','qualification')


def published(root,part):
    """Do not even open predictions or structural records while a gate is pending."""
    check(part in PARTS,'wrong stage')
    final = part=='qualification'
    module = qualification if final else development
    folder = root/module.ID/part
    receipt = module.HOME/('summary.json' if final else part+'-summary.json')
    events = root/batch.RUN_ID/'events.jsonl'
    gates = []
    with events.open(encoding='utf8') as stream:
        for line in stream:
            if not line.endswith('\n'):
                break
            event = json.loads(line)
            if event['part']==part and event['action']=='gate':
                gates.append(event)
    check(len(gates)==1 and 'passed' in gates[0] and receipt.is_file(),'no completed gate')
    digest = sha(receipt)
    check(digest==gates[0]['receipt']==sha(folder/'summary.json'),'receipt mismatch')
    check((sha(development.PLAN),sha(TRAIN),sha(CALIBRATION))==PINS,'changed model chain')
    s = read(receipt)
    check(s['stage']==part and not s['online'] and s['schedule']==sha(module.PLAN)
          and s['model']==sha(TRAIN if part=='calibration' else CALIBRATION)
          and batch.gate(s,part,s['schedule'])==gates[0]['passed'],'contradictory gate')
    return folder,read(module.PLAN),s,digest


def logistic(params,current,previous=None):
    """Scalar reconstruction independent of the optical worker's vector operations."""
    check(len(current)==16 and all(math.isfinite(v) for v in current),'bad feature record')
    vector = list(current)
    if previous is not None:
        check(len(previous)==16 and all(math.isfinite(v) for v in previous),'bad predecessor')
        vector.extend(previous)
        vector.extend(a-b for a,b in zip(current,previous,strict=True))
    weights = params['w']
    check(len(weights)==len(vector),'wrong coefficient count')
    z = math.fsum([params['b'],*(a*b for a,b in zip(weights,vector,strict=True))])
    check(math.isfinite(z),'nonfinite score')
    return 1./(1.+math.exp(-max(-40.,min(40.,z))))


def replay_scores(sequence,models,seen):
    check(len(sequence)==5,'incomplete review history')
    previous = prefix = None
    checked = 0
    for i,frame in enumerate(sequence):
        q = frame['optical']
        check(0.<=frame['ms'] and math.isfinite(frame['ms']) and frame['late']==(frame['ms']>200.)
              and q['initial']==(i==0) and q['digest'] not in seen,'unbound or reused review')
        seen.add(q['digest'])
        if not q['bound'] or frame['late']:
            check(all(q[k]==v for k,v in MODELS.optics.UNKNOWN.items()),'unavailable result used')
            previous = prefix = None
            continue
        check(q['previous_supported']==(previous is not None and prefix in (3,5,7)),
              'wrong previous exposure')
        now = q['features']
        check(now is not None and len(now)==16 and all(math.isfinite(x) for x in now),'missing contour')
        expected = dict(current=None,previous_current=None)
        if i:
            expected['current'] = logistic(models['current'],now)
            if previous is not None:
                expected['previous_current'] = logistic(models['previous_current'],now,previous)
        for name,p in expected.items():
            score = q['probabilities'][name]
            if p is None:
                check(score is None,'probability without input')
            else:
                check(score is not None and 0.<=score<=1. and abs(p-score)<=1.e-12,'probability mismatch')
                checked += 1
        previous = now if not i or (q['wall']=='FULL' and q['prefix'] in (3,5,7)) else None
        prefix = q['prefix']
    return checked


def physical(episode):
    damage = episode['damage']
    extents = tuple(damage[k] for k in ('prefix_rows','farthest_row_end','farthest_partial_row_end'))
    actual = {(8,8,9):'PARTIAL',(9,9,9):'FULL'}.get(extents,'OFF_TARGET')
    check(episode['actual']==actual and episode['reviews'][-1]['actual']==[actual,extents[0]],
          'terminal damage disagreement')
    support = episode['support']
    check(support['steps']==672 and not support['triggers'],'incomplete grip history')
    for arm in ('psm1','psm3'):
        check(support['retained'][arm]>=3 and support['min_deep_nodes'][arm]>=2
              and support['min_deepest_mm'][arm]>=2.5 and support['transport_mm'][arm]>=.16,
              'lost bilateral grip')
    return actual


def paired(members,record):
    first,second = members
    distance = math.dist(first['preclose_fk_m'],second['preclose_fk_m'])*1000.
    opposite = {first['actual'],second['actual']}=={'PARTIAL','FULL'}
    check(abs(distance-record['fk_mm'])<1.e-9 and record['opposite']==opposite
          and (not record['history'] or first['through_three_sha256']==second['through_three_sha256']),
          'contradictory pairing')
    ok = record['history'] and record['views'] and record['fk_mm']<=.15 and opposite
    check(ok==record['matched'],'incorrect pairing')
    return ok


def rebuild(folder,plan,s):
    part = s['stage']
    bundle = TRAIN if part=='calibration' else CALIBRATION
    args = SimpleNamespace(out=folder.parent,pin=s['schedule'])
    pin = pilot.verify(args,plan,part,bundle)
    label = folder/'audit'
    report = read(label/'audit.json')
    check(sha(label/'audit.json')==s['scoring'] and pin==s['predictions']==report['lock']
          and report['part']==part and report['schedule']==s['schedule']
          and sha(folder/'finish.json')==s['acquisition'],'mismatched archive')
    check(all(sha(ROOT/k)==h for k,h in plan['sources'].items()),'registered source drift')
    config = read(CALIBRATION)
    check(config['models']==read(TRAIN)['models'] and s.get('selection',config['selection'])==config['selection']
          and pilot.BANDS==s['guide_order'],'model or band mismatch')
    inventory = pilot.inventory(plan,part)
    check(list(inventory)==list(report['files'])==list(report['min_node_separation_mm']),'incomplete audit')
    seen,items,cases,checked = set(),[],[],0
    for name,design in inventory.items():
        raw = folder/name
        record = read(raw/'acquired.json')
        check(all(sha(raw/(k+'.zip'))==record[k] for k in ('camera','mechanical')),'changed zip')
        result = label/(name+'.json')
        check(sha(result)==report['files'][name],'altered mechanical score')
        item = read(result)
        check(item['clouds']==sha(label/(name+'.npy')) and item['prediction_lock']==pin
              and item['family']==design['family'] and item['schedule']==s['schedule']
              and item['acquired']==sha(raw/'acquired.json') and
              [e['name'] for e in item['episodes']]==list(design['jobs']),'wrong trial')
        items.append(item)
        predictions = read(folder/'pred'/(name+'.json'))
        pairs = item['pairs']
        check(len(pairs)==(4 if len(design['jobs'])==8 else 0),'wrong control count')
        for j,pair in enumerate(pairs):
            paired([e for e in item['episodes'] if e['band_m']==pilot.BANDS[j]],pair)
        for e in item['episodes']:
            job = design['jobs'][e['name']]
            seq = [predictions[e['name']][k] for k in MODELS.READS]
            check(job['band']==e['band_m'] and [r['key'] for r in e['reviews']]==MODELS.READS
                  and all(r['ms']==f['ms'] for r,f in zip(e['reviews'],seq,strict=True)),
                  'changed review recording')
            checked += replay_scores(seq,config['models'],seen)
            j = pilot.BANDS.index(e['band_m'])
            cases.append(dict(family=item['family'],key=name+'/'+e['name'],actual=physical(e),
                              band=j,pair=bool(pairs and pairs[j]['matched']),sequence=seq))
    final = part=='qualification'
    stats = (pilot.previous.scoring.mechanics if final else pilot.dev.receipt.mechanical)(items)
    counts = {k:[sum(c['band']==j and c['actual']==k for c in cases) for j in range(4)]
              for k in ('PARTIAL','FULL')}
    paired_counts = [sum(c['band']==j and c['pair'] for c in cases)//2 for j in range(4)]
    needed = 100 if final else len(inventory)
    minimum = [min(r[j] for r in report['min_node_separation_mm'].values()) for j in range(4)]
    physical_ok = (min(minimum)>=.001 and all(t['loads_ok'] for t in items)
                   and counts['PARTIAL']==[len(inventory)]*4 and counts['FULL']==paired_counts==[needed]*4)
    check(stats==s['mechanical']==report['mechanical'] and counts==s['counts']==report['counts']
          and minimum==s['minimum_mm'] and paired_counts==report['pairs']
          and physical_ok==s['physical_coverage']==report['physical_coverage'],'changed physical coverage')
    return cases,checked


def reconcile(root,part):
    folder,plan,s,digest = published(root,part)
    cases,probabilities = rebuild(folder,plan,s)
    choice = read(CALIBRATION)['selection']
    if part=='calibration':
        calculated = MODELS.validate(cases,choice,16,13)
        check(calculated==s['candidates'][choice['variant']]['summary'],'changed selected calibration')
    elif part=='qualification':
        calculated = qualification.earlier.decision(cases,choice,s['physical_coverage'])
        check(all(s[k]==v for k,v in calculated.items()),'changed qualification outcome')
    elif s['physical_coverage']:
        calculated = MODELS.validate(cases,choice,32,26,replay=True)
        check(all(s[k]==v for k,v in calculated.items()),'changed evaluation outcome')
    else:
        check(s['status']=='INCONCLUSIVE' and not s['passed'],'unverified development result')
        calculated = dict(bands=[],cases=[])
    check(len(cases)==dict(calibration=128,evaluation=256,qualification=1600)[part]
          and sha(folder/'summary.json')==digest,'incomplete or changed result')
    bands = []
    for group in calculated['bands']:
        j = group['band']
        stats = group['all']
        half,full = (stats['confusion'][k] for k in ('PARTIAL','FULL'))
        bands.append(dict(index=j,guide_m=pilot.BANDS[j],partial=half['n'],partial_correct=half['head']['partial'],
                          partial_unknown=half['head']['unknown'],false_clean=half['head']['clean'],
                          false_candidates=half['target'],full=full['n'],clean=full['head']['clean'],
                          candidates=full['target'],worst_ms=stats['worst_ms'],passed=group['passed']))
    return dict(part=part,receipt=digest,status=s['status'],bound_probabilities=probabilities,
                reviews=len(cases)*5,episodes=len(cases),bands=bands,online=False,
                closure_authority=False,archive_sha256_checked=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--part',choices=PARTS,required=True)
    args = parser.parse_args()
    print(json.dumps(reconcile(args.root,args.part),allow_nan=False,indent=2))
