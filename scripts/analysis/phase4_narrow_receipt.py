"""Compact a fully sealed v2 split. No new camera calls, fitting or model choice."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import phase4_narrow_v2 as live
from phase4_narrow_v2 import sha,read,put,check,blind,models

ARMS = ('psm1','psm3')


def mechanical(items):
    episodes = [r for d in items for r in d['episodes']]
    calls = [q for r in episodes for q in r['reviews']]
    support = [r['support'] for r in episodes]
    check(len(episodes)==8*len(items)>0 and len(calls)==5*len(episodes)
          and all(t['steps']==672 and not t['triggers'] for t in support),'incomplete support')
    limits = dict(retained=3,min_deep_nodes=2,min_deepest_mm=2.5,transport_mm=.16)
    minima = {k:{a:min(t[k][a] for t in support) for a in ARMS} for k in limits}
    check(all(min(minima[k].values())>=limit for k,limit in limits.items()),'support drift')
    peak = {k:max(t['opening'][k] for t in episodes) for k in
            ('original_drift_um','adjust_um','step_mm','residual_um','measured_tip_um','pre_um')}
    check(peak['step_mm']<=2.+1e-9 and peak['adjust_um']<=12.5+1e-6 and
          max(peak[k] for k in ('residual_um','measured_tip_um','pre_um'))<50.,'stroke drift')
    return dict(families=len(items),episodes=len(episodes),support_steps=sum(t['steps'] for t in support),
                minima=minima,peak=peak,loads_ok=all(t['loads_ok'] for t in items),
                pairs=sum(p['matched'] for t in items for p in t['pairs']),
                wall_calls=len(calls),wall_correct=sum(q['correct'] for q in calls),
                worst_review_ms=max(q['ms'] for q in calls))


def verify_family(root,split,name,item,previous,expected):
    d = root/split/name
    file = d/'acquired.json'
    r = read(file)
    check(sha(file)==item['acquired'] and r['previous']==previous and r['complete']
          and r['split']==split and r['schedule']==item['schedule'] and r['family']==item['family']
          and name==f"family_{r['family']:03d}" and read(d/'registration.json')==expected,
          'changed family binding')
    names = {'outcomes.json','registration.json'} | {
        case+'/'+key for case in blind.NAMES for key in ('run.json','protocol.json','result.json')}
    check(set(r['files'])==names and all(sha(d/k)==h for k,h in r['files'].items()),'raw index drift')
    check(read(d/'outcomes.json')==dict.fromkeys(blind.NAMES,'completed'),'incomplete acquisition')
    for case,ep in zip(blind.NAMES,item['episodes'],strict=True):
        check(case==ep['name'] and r['files'][case+'/result.json']==ep['result_sha256']
              and r['files'][case+'/run.json']==ep['run_sha256'],'scoring origin drift')
    return item['acquired']


def report(root,split,pin,build,height):
    reg = live.checked(build,height)
    files = root/'analysis'
    index = models.GROUP.index(split)
    pred,labels = files/(split+'-pred'),files/(split+'-audit')
    path = files/(split+'.json')
    check(path.is_file(),'missing sealed result')
    digest = sha(path)
    model = read(path)
    prior = [files/(s+'-audit') for s in models.GROUP[:index]]
    parent = files/(models.GROUP[index-1]+'.json') if index else None
    if index:
        live.cohort.verify(split,parent,prior)
        live.release.bind(root,split,parent)
    rows,receipt = models.load_data(pred,labels,split,parent)
    check(model['schedule']==pin and model['stage']==('fit','selected','development')[index]
          and model['parent']==(sha(parent) if parent else None)
          and model['predictions']==receipt['lock'] and model['sources']==models.sources()
          and receipt['prior']==(read(parent)['audits'] if parent else {})
          and model['audits']=={**receipt['prior'],split:sha(labels/'audit.json')}
          and model['physical']==receipt['counts'] and not model['online'] and not model['qualification'],
          'unbound result')
    previous,items = pin,[]
    for name,h in receipt['files'].items():
        doc = labels/(name+'.json')
        check(sha(doc)==h,'changed score')
        item = read(doc)
        expected = live.family_plan(build,height,reg,item['family'])
        previous = verify_family(root,split,name,item,previous,expected)
        items.append(item)
    check(len(items)==reg['families'][split]>0,'missing cohort')
    bands = [x['band_m'] for x in items[0]['episodes'][::2]]
    check(len(set(bands))==4 and all([r['band_m'] for r in item['episodes']]==
          [b for b in bands for _ in range(2)] for item in items),'changed band order')
    dist = list(receipt['min_node_separation_mm'].values())
    closest = [min(v[j] for v in dist if v[j] is not None) for j in range(4)]
    summary = dict(split=split,schedule=pin,fit_spec=sha(live.FIT),source=sha(Path(__file__)),
                   result=digest,stage=model['stage'],ready=model['ready'],parent=model['parent'],
                   acquisitions=previous,audits=model['audits'],predictions=model['predictions'],
                   physical=receipt['counts'],physical_coverage=receipt['physical_coverage'],
                   bands_m=bands,min_node_separation_mm=closest,mechanical=mechanical(items),
                   qualification=False,online=False)
    if not receipt['physical_coverage']:
        check(not model['ready'],'missing physical denominator')
        summary['reason'] = model['reason']
    elif index==0:
        check(model['ready'] and min(model['eligible_pairs'])>=40,'incomplete fit')
        summary.update(eligible_pairs=model['eligible_pairs'],line=model['line'],
                       chord_observations=model['chord_observations'])
    elif index==1:
        check(bool(model['selection'])==model['ready'],'invalid calibration')
        summary.update(selection=model['selection'],alternatives={})
        for key,c in model['candidates'].items():
            replay = models.validate(rows,c['selection'],16,13)
            check(replay==c['summary'],'calibration summary disagrees')
            summary['alternatives'][key] = dict(settings=c['selection'],margin=c['margin'],bands=replay['bands'])
    else:
        choice = read(parent)['selection']
        replay = models.validate(rows,choice,32,26,replay=True)
        check(model['selection']==choice and replay['passed']==model['ready']
              and all(model[k]==v for k,v in replay.items()),'changed development outcome')
        summary.update(selection=choice,**replay)
    check(sha(path)==digest,'result changed during export')
    return summary


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=models.GROUP)
    for name in ('root','build','height','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--pin',required=True)
    a = p.parse_args()
    with live.revision(a.pin):
        doc = report(a.root,a.split,a.pin,a.build,a.height)
        put(a.out,doc)
        print(a.split,doc['ready'],sha(a.out))
