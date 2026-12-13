"""Independent physical audit and fixed qualification decision after prediction locking."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_shear_check as measured
from phase4_shear_check import dev,live,check,read,sha,put

models = dev.models


def band_result(cases,j):
    rows = [r for r in cases if r['band']==j]
    overall = models.totals(rows)
    matched = models.totals([r for r in rows if r['matched']])
    half,full = [overall['confusion'][k] for k in ('PARTIAL','FULL')]
    counts = {label:len({r['family'] for r in rows if r['actual']==label}) for label in ('PARTIAL','FULL')}
    paired = all(matched['confusion'][k]['n']==100 for k in counts)
    available = (len(rows)==400 and counts['PARTIAL']==half['n']==300 and counts['FULL']==full['n']==100
                 and len({r['key'] for r in rows})==400 and paired and matched['calls']==1000)
    misses = half['n']-half['head']['partial']
    upper = 1-.05**(1/half['n']) if available and misses==0 else None
    ok = (available and upper is not None and upper<=.01 and half['target']==0
          and full['head']['clean']>=80 and full['target']>=80 and not overall['unavailable_history']
          and overall['calls']==2000 and overall['worst_ms']<=200)
    return dict(band=j,all=overall,matched=matched,distinct_families=counts,complete=available,
                misses=misses,conditional_upper_95=upper,passed=ok)


def mechanics(items):
    episodes = [r for item in items for r in item['episodes']]
    check(len(items)==300 and len(episodes)==1600,'missing families')
    calls = [q for e in episodes for q in e['reviews']]
    supports = [r['support'] for r in episodes]
    limits = dict(retained=3,min_deep_nodes=2,min_deepest_mm=2.5,transport_mm=.16)
    minima = {k:{arm:min(s[k][arm] for s in supports) for arm in live.ARMS} for k in limits}
    check(len(calls)==8000 and all(t['steps']==672 and not t['triggers'] for t in supports)
          and all(min(minima[k].values())>=limit for k,limit in limits.items()),'support loss')
    peak = {k:max(e['opening'][k] for e in episodes) for k in episodes[0]['opening']}
    check(peak['step_mm']<=2+1e-9 and peak['adjust_um']<=12.5+1e-6 and
          max(peak[k] for k in ('residual_um','measured_tip_um','pre_um'))<50,'expired third stroke')
    return dict(families=len(items),episodes=len(episodes),support_steps=sum(s['steps'] for s in supports),
                minima=minima,peak=peak,loads_ok=all(r['loads_ok'] for r in episodes),
                pairs=sum(p['matched'] for item in items for p in item['pairs']),
                wall_calls=len(calls),wall_correct=sum(q['correct'] for q in calls),
                worst_review_ms=max(q['ms'] for q in calls))


def predictions(i,n,rows,pairs,pred,bands,selection):
    result = []
    for row in rows:
        j = bands.index(row['band_m'])
        obs = pred[row['name']]
        trial = dict(key=n+'/'+row['name'],band=j,actual=row['actual'],
                     sequence=[obs[k] for k in models.READS],pair=bool(pairs and pairs[j]['matched']))
        check([v['key'] for v in row['reviews']]==models.READS and
              all(x['late']==(x['ms']>200.) and x['ms']>=0 and x['ms']==v['ms']
                  for x,v in zip(trial['sequence'],row['reviews'],strict=True)),'timing mismatch')
        case = models.classify(trial,selection,replay=True)
        case.update(family=i)
        result.append(case)
    return result


def audit(a,reg,files,out,seal,family_plan):
    check(sha(out/'lock.json')==seal,'lock mismatch')
    locked = read(out/'lock.json')['files']
    history = measured.prior_clouds(a.training,a.evaluation)
    labels = out.parent/'audit'
    labels.mkdir(exist_ok=False)
    previous = a.pin
    fk = dev.audit.score.reference_model()
    selection = read(dev.MODEL)['selection']
    bands = reg['guide_order']
    distances,records,items,cases = {},{},[],[]
    for i,(name,h) in enumerate(files.items()):
        batch = family_plan(a.build,a.height,reg,i)
        d = a.out/batch['split']/name
        path = out/(name+'.json')
        check(sha(path)==locked[name] and sha(d/'acquired.json')==h,'family drift')
        pred = read(path)
        rows,pairs,points = measured.inspect(d,batch,pred,fk)
        check(len(rows)==len(batch['cases']) and len(pairs)==(4 if len(rows)==8 else 0),'size drift')
        cases.extend(predictions(i,name,rows,pairs,pred,bands,selection))
        distances[name] = [dev.audit.separation(x,[v[j] for v in history]) for j,x in enumerate(points)]
        history.append(points)
        item = dict(family=i,acquired=h,prediction_lock=seal,schedule=a.pin,episodes=rows,pairs=pairs)
        with patch.object(dev.receipt.blind,'NAMES',list(batch['cases'])):
            previous = dev.receipt.verify_family(a.out,batch['split'],name,item,previous,batch)
        dev.audit.save(labels,name,item,points)
        records[name] = sha(labels/(name+'.json'))
        items.append(item)
        print('audited',i,flush=True)
    check(sha(out/'lock.json')==seal and read(a.out/'finish.json')['chain']==previous,'changed endpoint')
    mechanical = mechanics(items)
    results = [band_result(cases,j) for j in range(4)]
    separation = np.min(list(distances.values()),axis=0).tolist()
    physical = (mechanical['loads_ok'] and mechanical['pairs']==400 and min(separation)>=.001
                and all(r['complete'] for r in results))
    if not physical:
        for band in results:
            band.update(passed=False,conditional_upper_95=None)
    evidence = dict(schedule=a.pin,files=records,predictions=seal,min_node_separation_mm=distances,
                    physical_coverage=physical,mechanical=mechanical,source=sha(Path(__file__)))
    put(labels/'audit.json',evidence)
    ok = physical and all(r['passed'] for r in results)
    summary = dict(qualification=ok,online=False,status=('PASS' if ok else 'FAIL' if physical else 'INCONCLUSIVE'),
                   schedule=a.pin,model=sha(dev.MODEL),predictions=seal,scoring=sha(labels/'audit.json'),
                   source=sha(Path(__file__)),mechanical=mechanical,minimum_mm=separation,guide_order=bands,
                   physical_coverage=physical,bands=results,cases=cases)
    put(out.parent/'summary.json',summary)
    print('qualification',summary['status'],sha(out.parent/'summary.json'))
