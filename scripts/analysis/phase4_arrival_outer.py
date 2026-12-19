"""Can four native contour paths supply only absent outer points on a current HD shot?"""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_arrival_visibility_v2 as clock
from phase4_arrival_visibility import (candidate,dual,exp,vision,eye,run,screen,SLOTS,TAGS,END,
    ROOT,DATA,HOME,check,sha,read,emit,lock,flow,validate)

ID = 'phase4_arrival_outer_v1'
OUT = DATA/ID
PIN = '4049ba3f8d017467287809e9925bc9e7271620686fb7eed6a97f02decc40340e'
BASE = candidate.OUT
optical = eye.contour
assessment = screen.previous.original


def plan():
    p = clock.OUT
    s = read(p/'summary.json')
    check(PIN==sha(p/'summary.json')==sha(HOME/clock.ID/'summary.json') and
          s['scores']==sha(p/'scores.json') and s['start']==sha(p/'start.json')
          and read(p/'start.json')==clock.plan() and s['lock']==clock.PREDICTION,'different paired data')
    files = [Path(__file__),*(Path(m.__file__) for m in (clock,vision,optical,optical.prior,
             vision.tracking,vision.tracking.local,assessment,exp,flow,dual))]
    return dict(id=ID,previous=PIN,source=candidate.ID,slots=list(SLOTS),authority=False,
        independent_trials=0,qualification=False,inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        design='Six asymmetric HD arrivals at 534, both primaries and all passive repeats, only the missing '
        'branch. Keep every directly observed outer ray and every inner point. At missing outer rows on '
        'the common approach support only, require fresh native depth separately for each of four paths '
        'from the two accepted approach images. Check direct rays against all proposals, keep initial '
        'and five reference tests, both radii, one pixel identity and original loading and motion limits. '
        'Tabulate one factor at a time including disagreement, missing depth and physical comparison. '
        'Require all paths and all six exposures before any negative test. No approval for motion.')


def combine(now,observed,path,rows):
    """No changes to observed rays, no borrowed depth or measurement outside the common rows."""
    x = optical.values(observed)
    y = np.asarray(path['xyz'],float)
    check(y.shape==(4,2,3) and np.isfinite(y).all() and len(rows)>=3 and
          rows==sorted(set(rows)) and set(rows)<=set(range(4,8)),'invalid path')
    missing = []
    for r in rows:
        i = r-4
        if x[i,0,2]>0.:
            continue
        missing.append(r)
        if y[i,0,2]<=0.:
            continue
        point = optical.local.lift(now[:2],optical.project(y[i,0]),optical.K)
        if point is not None:
            x[i,0] = point
    return dict(facts=dict(xyz=x.tolist())),missing


def compare(base,refs,now,observed,surface,axis):
    rows = surface['rows']
    check(surface['usable'] and len(surface['paths'])==4 and not surface['authority']
          and all(q['measurement']['rows']==rows for _,q in refs.values()),'different or missing anchors')
    cases = []
    for path in surface['paths']:
        view,gaps = combine(now,observed,path,rows)
        coords = vision.points(view)
        m = view['measurement'] = eye.span(base[1],view)
        full = m['rows']==rows
        match = full and all(vision.agreed(coords,np.array(p['xyz']),rows) for p in surface['paths'])
        result = optical.compare(base,refs,(now,view),axis) if full else None
        cases.append(dict(gaps=gaps,complete=full,identity=match,measurement=m,registration=result))
    return cases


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
        paths = compare((loaded,initial['reply']),refs,now,obs,a,entry['call']['result']['u'])
        out.append(dict(images=x['images'],primary=j==0,paths=paths,wide=x['wide']['consistent'],authority=False))
    print('checked',n,len(out),flush=True)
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


def grade(n,seq):
    files = read(BASE/'lock.json')
    folder = BASE/n
    d = read(dual.evidence(folder,files,'run.json'))
    with np.load(dual.evidence(folder,files,'support.npz'),allow_pickle=False) as f:
        nodes = f['nodes']
    check(len(nodes)==534 and d[END]['steps']==534 and d['closures']==2,'different endpoint')
    ticks = {k:d[k]['steps'] for k in TAGS[:-1]}
    prior = read(clock.OUT/'scores.json')[candidate.ID][n]
    results = []
    for item,previous in zip(seq,prior,strict=True):
        check(item['images']==previous['images'] and item['wide']==previous['wide']['consistent'],
              'changed paired exposure')
        cases = []
        for trial in item['paths']:
            reg = trial['registration']
            check(trial['complete']==bool(reg) and (not reg or optical.verdict(reg)==reg['checks']
                  and reg['raw']==trial['measurement']),'changed registration')
            ok = bool(reg and reg['checks']['registered'])
            verified = bool(ok and assessment.verified(assessment.assess(reg,nodes,534,ticks),'registered'))
            cases.append(dict({k:v for k,v in trial.items() if k!='registration'},registered=ok,verified=verified,
                              checks=reg and reg['checks'],outer=reg and reg['outer']))
        actual = all(v['action']=='in_band' for v in previous['spans'].values())
        results.append(dict(item,paths=cases,normal=actual,fixed=previous['fixed'],blade=previous['blade']['good']))
    return results


def summarize(rows):
    check(list(rows)==list(SLOTS) and all(len(seq)==3 for seq in rows.values()),'incomplete views')
    images = [x for seq in rows.values() for x in seq]
    check(len({i for x in images for i in x['images']})==12 and
          all(len(x['paths'])==4 and not x['authority'] and x['primary']==(j%3==0)
          for j,x in enumerate(images)),'wrong shutter or path count')
    cases = [p for x in images for p in x['paths']]
    for p in cases:
        check(p['registered']==bool(p['checks'] and p['checks']['registered']) and
              (not p['verified'] or p['registered']) and (not p['identity'] or p['complete']),
              'inconsistent path')
    def valid(x):
        return bool(x['fixed'] and x['blade'] and x['normal'] and x['wide'] and all(
                    p['verified'] and p['identity'] and p['measurement']['action']=='in_band' for p in x['paths']))
    return dict(images=len(images),paths=len(cases),raw=sum(p['measurement']['action']=='in_band' for p in cases),
                counts={k:sum(p[k] for p in cases) for k in ('complete','identity','registered','verified')},
                primary=sum(x['primary'] and valid(x) for x in images),joint=sum(map(valid,images)),
                screen=all(map(valid,images)),authority=False,independent_trials=0,qualification=False)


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
