"""Reconstruct paired missing measurements using a second image-plane registration."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_arrival_visibility_v2 as clock
from phase4_arrival_visibility import (candidate,dual,exp,vision,eye,run,screen,SLOTS,TAGS,END,
    ROOT,DATA,HOME,check,sha,read,emit,lock,flow,validate)

import phase4_arrival_ray_audit as audit
import phase4_outer_consensus as reader
import phase4_exchange_error as attribution

ID = 'phase4_outer_consensus_v1'
OUT = DATA/ID
PIN = '68a8d71bf6cdd177f455a3004ce4b989feecff2c84ad2fe251df2b2a00b9c0ca'
BASE = candidate.OUT
optical = eye.contour
assessment = screen.previous.original


def plan():
    p = audit.OUT
    s = read(p/'summary.json')
    check(PIN==sha(p/'summary.json')==sha(HOME/audit.ID/'summary.json') and
          s['start']==sha(p/'start.json') and s['scores']==sha(p/'scores.json') and
          read(p/'start.json')==audit.plan(),'different ray attribution')
    files = [Path(__file__),*(Path(m.__file__) for m in (audit,reader,vision,reader.eye,reader.local,
             reader.tracking,optical,assessment,attribution,exp,flow,dual))]
    return dict(id=ID,previous=PIN,source=candidate.ID,slots=list(SLOTS),authority=False,
        independent_trials=0,qualification=False,inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        design='Both target primaries and both passive repeats per primary. Original isolated missing '
        'support only. At each outer row require the initial four contour rays and two independent '
        'stationary images with front and wall gradients in both directions at both scales. Require '
        'a full one-pixel agreement diameter including all direct samples. Retain the direct inner '
        'column and half the optical weight of each visible outer point. For missing rows retain all '
        'four earlier paths and evaluate their centre as well. Fit every final depth from this exposure. '
        'Require all five references, scales, raw widths, placement, motion and physical checks on every '
        'image before a separate negative challenge. Independently attribute current, opening and shift '
        'errors on the visible station and report the centre error. No motion, thresholds or deployment.')


def observe(n,ask,seq):
    files = read(BASE/'lock.json')
    folder = BASE/n
    d = read(dual.evidence(folder,files,'run.json'))
    entry = d['observations']['arrival']
    def frame(k):
        return dual.image(folder,files,k,(entry if k=='arrival' else d[k])['digest'])
    loaded = frame('arrival')
    _,initial = exp.adjacent.PRIMARY(ask,None,loaded)
    held = read(BASE/'chain/predictions.json')[n]['cycles']['2']['hold']
    check(held==d['cycles']['2']['hold'] or all(held[k]['reply']==d['cycles']['2']['hold'][k]['reply']
          for k in TAGS),'different prior tracking')
    refs = {k:(frame(k),held[k]['reply']['current']) for k in TAGS[:-1]}
    check(initial['reply']==d['hold']['arrival']['reply'] and all(held[k]['timing']['functional']
          for k in refs) and not d[END]['consumed'],'unverified references')
    out = []
    for j,x in enumerate(seq):
        k,w = (END,'dual_'+END) if j==0 else validate(d,END,j-1)
        now = frame(k)
        _,single = exp.adjacent.PRIMARY(ask,None,now)
        obs = single['reply']
        a = x['surface']['approach']
        check(x['tag']==k and x['images']==[d[k]['digest'],d[w]['digest']] and
              x['readings'][TAGS[-2]]['cause']=='missing_only' and obs['facts']['by_column']==x['columns']
              and a['images']==[entry['digest'],*(d[t]['digest'] for t in TAGS[:2]),d[k]['digest']]
              and (j or obs==held[END]['supplement']['direct']),'unbound direct exposure')
        test = reader.examine((loaded,initial['reply']),refs,now,obs,entry['call']['result']['u'],a)
        out.append(dict(images=x['images'],primary=j==0,wide=x['wide']['consistent'],test=test,
                        direct=optical.values(obs)[:,0].tolist(),authority=False))
        print(n,k,test['estimate']['reason'],len(test['registration']),test['usable'],flush=True)
    return out


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    old = read(clock.prior.OUT/'predictions.json')[candidate.ID]
    hd = exp.hd
    with (run.optics(),run.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        check(hd.hold.WORKER==flow.CALIBRATED,'changed detector')
        rows = {n:observe(n,ask,old[n]) for n in SLOTS}
    check(plan()==cfg,'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def split(before,now,truth,shift,axis):
    p,q = (optical.ray(x) for x in (before,now))
    a,b = (optical.ray(x) for x in truth)
    delta = optical.ray(before+.001*shift*axis)-p
    terms = dict(current=q-b,reference=a-p,transport=b-a-delta)
    residual = q-p-delta
    check(np.linalg.norm(sum(terms.values())-residual)<1.e-8,'incomplete error decomposition')
    return dict(**{k:float(np.linalg.norm(x)) for k,x in terms.items()},total=float(np.linalg.norm(residual)),
                vectors={k:x.tolist() for k,x in terms.items()})


def grade(n,seq):
    files = read(BASE/'lock.json')
    folder = BASE/n
    d = read(dual.evidence(folder,files,'run.json'))
    with np.load(dual.evidence(folder,files,'support.npz'),allow_pickle=False) as f:
        nodes = f['nodes']
    check(len(nodes)==534 and d[END]['steps']==534 and d['closures']==2,'different endpoint')
    ticks = {k:d[k]['steps'] for k in TAGS[:-1]}
    prior = read(clock.OUT/'scores.json')[candidate.ID][n]
    old = read(audit.prior.OUT/'predictions.json')[n]
    rotation,centre = attribution.depth.prior.previous.work.sensor.validate_camera(read(BASE/'registration.json')['station'])
    ref = TAGS[-2]
    axis = np.array(d['observations']['arrival']['call']['result']['u'])
    before = optical.values(d['cycles']['2']['hold'][ref]['reply']['current'])
    truth = (nodes[[ticks[ref]-1,533],4:8,1]-centre)@rotation
    geometry = sha256(nodes.tobytes()).hexdigest()
    results = []
    for item,previous,original in zip(seq,prior,old,strict=True):
        x = item['test']
        check(item['images']==previous['images']==original['images'] and item['wide']==previous['wide']['consistent']
              and not x['authority'] and x['images']==[d['observations']['arrival']['digest'],
              *(d[k]['digest'] for k in TAGS[:-1]),item['images'][0]],'changed paired observation')
        matches = original['paths'][0]['registration']['comparisons'][ref]['matches'][0]
        parts = []
        for j,point in enumerate(np.asarray(item['direct'])):
            if point[2]<=0.:
                continue
            factors = [split(before[j,0],point,truth[:,j],m['mm'],axis) for m in matches]
            error = None
            if x['observations']:
                location = optical.values(x['observations'][-1])[j,0]
                if location[2]>0.:
                    error = float(np.linalg.norm(optical.ray(location)-optical.ray(truth[1,j])))
            parts.append(dict(row=j+4,terms=factors,error=error))
        tests = []
        for reg in x['registration']:
            check(reg['checks']==optical.verdict(reg),'different registration')
            tests.append(dict(accepted=reg['checks']['registered'],raw=reg['raw'],verified=assessment.verified(
                assessment.assess(reg,nodes,534,ticks),'registered')))
        check(x['usable']==(len(tests)==5 and all(z['accepted'] for z in tests)),'unverified optical proposal')
        results.append(dict(images=item['images'],primary=item['primary'],authority=False,tests=tests,parts=parts,
            estimate=x['estimate'],usable=x['usable'],geometry=geometry,wide=item['wide'],
            blade=previous['blade']['good'],fixed=previous['fixed'],
            normal=all(v['action']=='in_band' for v in previous['spans'].values())))
    return results


def summarize(rows):
    check(list(rows)==list(SLOTS) and all(len(seq)==3 for seq in rows.values()),'missing slots')
    images = [x for seq in rows.values() for x in seq]
    check(len({i for x in images for i in x['images']})==12 and
          all(not x['authority'] and not x['estimate']['authority'] and x['primary']==(j%3==0)
              and len(x['tests']) in (0,5) and x['usable']==(len(x['tests'])==5 and
              all(t['accepted'] for t in x['tests'])) for j,x in enumerate(images)),'different shutters or decisions')
    for x in images:
        if x['usable']:
            check(x['estimate']['usable'] and all(s['spread_px']<=1. and len(s['tests'])==4
                  and all(m['cycle_px']<=1. for m in s['tests']) for s in x['estimate']['stations'])
                  and all(t['raw']['action']=='in_band' for t in x['tests']),'unconfirmed observation')
    def valid(x):
        return x['fixed'] and x['blade'] and x['wide'] and x['normal'] and x['usable'] and all(
                   t['verified'] for t in x['tests'])
    parts = [p for x in images for p in x['parts']]
    terms = [p['terms'][0] for p in parts]
    return dict(images=len(images),histories=len({x['geometry'] for x in images}),
        available=sum(x['estimate']['usable'] for x in images),usable=sum(x['usable'] for x in images),
        primary=sum(x['primary'] and valid(x) for x in images),joint=sum(map(valid,images)),
        exposures_with_direct=len(parts),median_px={k:float(np.median([p[k] for p in terms]))
        for k in ('current','reference','transport','total')},
        fused_px=[p['error'] for p in parts],screen=all(map(valid,images)),
        authority=False,qualification=False,independent_trials=0)


def score(pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan()
          and not (OUT/'scores.json').exists(),'different experiment or existing grade')
    rows = {n:grade(n,seq) for n,seq in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan(),'changed predictions')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(sys.argv[1:2]==['--score'] and len(sys.argv)==3,'expected --score and locked predictions')
        score(sys.argv[2])
