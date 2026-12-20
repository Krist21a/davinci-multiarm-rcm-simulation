"""Stress the common-surface reader away from the two open target shots. No control authority."""
from functools import partial
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_outer_normal_screen as study
import phase4_closed_surface_witness as closed
from phase4_closed_surface_witness import (challenge,vision,dual,material,sha,read,emit,check,lock,
    DATA,HOME,ROOT,NEAR,exp,flow,run)
from phase4_outer_normal_screen import optics,reader,MODES

ID = 'phase4_normal_challenge_v1'
OUT = DATA/ID
PINS = ('ccaa5560c18b60e14be648e11f1778761344db41928470c3cfc7caa42d614610',
        'b98aed95fbc75dcedfebbc70dd78669edf34360badbbe889851c6fad63e93fa9',
        'c833391f441c2321abfebcd6680d5ca69d75b37937afd49cffca983e874e1876')


def plan():
    for module,pin in zip((study,closed,challenge),PINS,strict=True):
        p = module.OUT
        s = read(p/'summary.json')
        check(pin==sha(p/'summary.json')==sha(HOME/module.ID/'summary.json') and
              s['scores']==sha(p/'scores.json') and s['lock']==sha(p/'lock.json') and
              read(p/'lock.json')==lock(p) and read(p/'start.json')==module.plan(),'different historical analysis')
    check(all(q['screen'] for q in read(study.OUT/'summary.json')['groups'].values()),'incomplete targets')
    files = [Path(__file__),*(Path(m.__file__) for m in (closed,challenge,study,optics,reader,vision,exp,material))]
    return dict(id=ID,parents=list(PINS),slots=list(challenge.SLOTS),modes=list(MODES),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},authority=False,qualification=False,
        independent_trials=0,design='52 historical closed-stage views plus 60 motion views from five prior '
        'studies. Same two accepted optical references in each history. Check both normal models on every '
        'available four-path comparison, irrespective of the live missing-only trigger. Count missing '
        'native observations, spread, local in-band, agreement and original wide veto separately. No '
        'five-view history required for these component negatives. Score motion against width limits, '
        'closed stage against movement or width limits. Require both models for subsequent assessment, '
        'at least four excursions with all four native paths across two origins, no incorrect joint '
        'endorsement on either group, and no estimate on any erased target surface. Report loss of '
        'normal cases. Tests do not authorize motion or imply performance under new open disturbances.')


def measure(now,anchors,initial,obs,near,axis,mode):
    paths,rows = near['paths'],near['rows']
    info = dict(tested=False,complete=False,consistent=False,local=False)
    if len(paths)!=4 or len(rows)<3:
        return info
    with patch.object(reader,'transfer',partial(optics.transfer,mode=mode,axis=axis)):
        x = reader.estimate(now,anchors,obs,paths,rows)
    good = x['usable']
    choices = reader.assemble(now,initial,obs,paths,x) if good else []
    local = bool(near['usable'] and len(choices)==5 and
                 all(reader.compatible(y['measurement'],rows) for y in choices))
    return dict(tested=True,complete=all(all(v['tests']) for v in x['stations']),consistent=good,local=local,
                detail=x,widths=[v['measurement'] for v in choices])


def observe(p,n,old,ask,cache):
    root,field = DATA/p,p in challenge.BATCHES
    folder,files = root/n,read(root/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    entry = d['observations']['arrival']
    axis = entry['call']['result']['u']
    initial = d['hold']['arrival']['reply']
    def frame(k):
        return dual.image(folder,files,k,(entry if k=='arrival' else d[k])['digest'])
    base = frame('arrival')
    if field:
        keys = ('second_park','recovery_0')
        a,b = d['hold']['second_park'],d['recovery_0']['event']
    else:
        keys = NEAR
        a,b = [d['cycles']['2']['hold'][k] for k in keys]
    anchors = [(frame(k),h['reply']['current']) for k,h in zip(keys,(a,b),strict=True)]
    results = []
    for prev in old:
        tag = prev['tag']
        image = d[tag]['digest']
        code = (entry['digest'],*(d[k]['digest'] for k in keys),image)
        if code not in cache:
            now = frame(tag)
            near = prev['view'] if field else vision.compare((base,initial),anchors,now,axis)
            check(near['images']==list(code) and not near['authority'],'different optical references')
            _,single = exp.adjacent.PRIMARY(ask,None,now)
            rates = {m:measure(now,anchors,initial,single['reply'],near,axis,m) for m in MODES}
            cache[code] = (near,rates)
        near,rates = cache[code]
        if field:
            wide = prev['motion']['bracket']
            check(near==prev['view'] and prev['motion']['missing']==4,'changed motion control')
        else:
            wide = prev['wide']['consistent']
            check(near['reason']==prev['surface'] and image==prev['images'][0],'changed stage observation')
        results.append(dict(tag=tag,images=list(code),wide=wide,baseline=near['usable'],
                            tests=rates,tick=d[tag]['steps'],authority=False))
    print(p,n,len(results),len(cache),flush=True)
    return results


def erase(ask):
    group = study.candidate
    source = read(study.clock.prior.OUT/'predictions.json')[group.ID]
    negative = []
    for n,seq in source.items():
        folder,files = group.OUT/n,read(group.OUT/'lock.json')
        d = read(dual.evidence(folder,files,'run.json'))
        axis = d['observations']['arrival']['call']['result']['u']
        h = d['cycles']['2']['hold']
        def frame(k):
            return dual.image(folder,files,k,d[k]['digest'])
        anchors = [(frame(k),h[k]['reply']['current']) for k in NEAR]
        for x in seq:
            now = frame(x['tag'])
            _,direct = exp.adjacent.PRIMARY(ask,None,now)
            near = x['surface']['approach']
            # Keep even the previously measured rays as priors. Require a new on-surface fit.
            for r in near['rows']:
                z = now[1].copy()
                y = np.array([reader.project(np.array(p['xyz'])[r-4,0]) for p in near['paths']]).mean(0)
                a,b = np.rint(y).astype(int)
                z[b-12:b+13,a-12:a+13] = 0.
                masked = now[0],z,z>0.
                for m in MODES:
                    item = measure(masked,anchors,d['hold']['arrival']['reply'],direct['reply'],near,axis,m)
                    negative.append(dict(image=x['images'][0],row=r,mode=m,measured=item['consistent'],
                                         accepted=item['local']))
    return negative


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    context = read(closed.OUT/'predictions.json')
    fields = read(challenge.OUT/'predictions.json')
    cache = {}
    hd = exp.hd
    with (run.optics(),run.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        check(hd.hold.WORKER==flow.CALIBRATED,'different reader')
        groups = {**context,**{p:fields[p] for p in challenge.BATCHES}}
        rows = {p:{n:observe(p,n,seq,ask,cache) for n,seq in g.items()} for p,g in groups.items()}
        tests = erase(ask)
    check(cfg==plan(),'changed sources')
    emit(OUT/'predictions.json',dict(rows=rows,erased=tests))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(p,n,seq):
    root = DATA/p
    with np.load(dual.evidence(root/n,read(root/'lock.json'),'support.npz'),allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
    field = p in challenge.BATCHES
    previous = read((challenge.OUT if field else closed.OUT)/'scores.json')[p][n]
    results = []
    origin = 352 if field else 483
    for x,old in zip(seq,previous,strict=True):
        t = x['tick']-1
        spans = material.spans(nodes[143],nodes[t])
        key = sha256(np.ascontiguousarray(nodes[[143,origin,t]]).tobytes()).hexdigest()
        check(old['geometry']==key and old['tag']==x['tag'] and old['actual']==spans and t+1==old['tick'],
              'changed independent physics')
        drift = float(1000.*np.linalg.norm(tcp[origin:t+1,:,:,3]-tcp[origin,:,:,3],axis=2).max())
        tests = {m:{k:y[k] for k in ('tested','complete','consistent','local')} for m,y in x['tests'].items()}
        results.append(dict(x,tests=tests,geometry=key,drift=drift,actual=spans,
                            origin=sha256(nodes[[143,origin]].tobytes()).hexdigest()))
    return results


def summarize(rows,tests):
    sched = closed.schedule()
    check(list(rows)==[*sched,*challenge.BATCHES] and len(tests)==36 and
          len({(v['image'],v['mode'],v['row']) for v in tests})==36,'different challenge set')
    erased = sum(v['measured'] or v['accepted'] for v in tests)
    result = {}
    for field in (False,True):
        images = []
        for p,g in rows.items():
            if (p in challenge.BATCHES)!=field:
                continue
            check(list(g)==list(challenge.SLOTS if field else closed.SLOTS),'missing history')
            for n,seq in g.items():
                schedule = [('recovery_'+str(i),t) for i,t in enumerate((366,374,382),1)] if field else sched[p][n]
                check([(x['tag'],x['tick']) for x in seq]==schedule,'different observation schedule')
                images.extend(seq)
        for x in images:
            check(list(x['tests'])==list(MODES) and not x['authority'] and all(
                  v['tested']>=v['complete']>=v['consistent']>=v['local'] and (not v['local'] or x['baseline'])
                  for v in x['tests'].values()),'inconsistent component verdict')
        def abnormal(x):
            return any(v['action']!='in_band' for v in x['actual'].values())
        def agreed(x):
            return all(v['local'] for v in x['tests'].values())
        bad = [x for x in images if abnormal(x) or not field and x['drift']>.01]
        observed = [x for x in bad if abnormal(x) and all(v['tested'] for v in x['tests'].values())]
        key = 'motion' if field else 'closed'
        result[key] = dict(n=len(images),unique=len({tuple(x['images']) for x in images}),
            geometries=len({x['geometry'] for x in images}),adverse=len(bad),abnormal=sum(map(abnormal,images)),
            with_paths=len(observed),origins=len({x['origin'] for x in observed}),
            complete=sum(all(v['complete'] for v in x['tests'].values()) for x in bad),
            correct=sum(agreed(x) and x['wide'] and x not in bad for x in images),
            baseline_false=sum(x['baseline'] for x in bad),
            local_false={m:sum(x['tests'][m]['local'] for x in bad) for m in MODES},
            both_false=sum(agreed(x) for x in bad),joint_false=sum(agreed(x) and x['wide'] for x in bad))
    check(result['closed']['n']==52 and result['motion']['n']==60,'missing examples')
    passed = (not erased and not any(v['joint_false'] for v in result.values())
              and result['motion']['with_paths']>=4 and result['motion']['origins']>=2)
    return dict(**result,erased=len(tests),erased_accepted=erased,screen=passed,authority=False,
                qualification=False,independent_trials=0)


def score(pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan()
          and not (OUT/'scores.json').exists(),'changed prediction or previous score')
    v = read(OUT/'predictions.json')
    rows = {p:{n:grade(p,n,seq) for n,seq in g.items()} for p,g in v['rows'].items()}
    report = summarize(rows,v['erased'])
    check(plan()==read(OUT/'start.json') and read(OUT/'lock.json')==lock(OUT),'changed after score')
    emit(OUT/'scores.json',dict(rows=rows,erased=v['erased']))
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(sys.argv[1:2]==['--score'] and len(sys.argv)==3,'expected --score and sealed prediction')
        score(sys.argv[2])
