"""Locate the first failed optical operation on every sealed outer-point comparison."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_arrival_outer as prior
from phase4_arrival_outer import (candidate,dual,exp,eye,run,SLOTS,TAGS,END,BASE,clock,optical,
    ROOT,DATA,HOME,check,sha,read,emit,lock,flow)

ID = 'phase4_arrival_ray_audit_v1'
OUT = DATA/ID
PIN = '3bb0989663619ad89378fbb6ddcebd683dea0d5335f2c9811bede6e5993238f4'


def plan():
    p = prior.OUT
    s = read(p/'summary.json')
    check(PIN==sha(p/'summary.json')==sha(HOME/prior.ID/'summary.json') and s['scores']==sha(p/'scores.json')
          and s['lock']==sha(p/'lock.json') and read(p/'lock.json')==lock(p)
          and read(p/'start.json')==prior.plan(),'changed original predictions')
    paths = [Path(__file__),*(Path(m.__file__) for m in (prior,optical,optical.local,optical.prior,exp,flow))]
    return dict(id=ID,parent=PIN,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                authority=False,qualification=False,independent_trials=0,
                design='Reconstruct all five reference tests, both radii, all four paths and six images. '
                'Account for every rejection by its first failed optical check. Keep all old verdicts '
                'and passive images. No geometry, thresholds, source selection or motion changes.')


def trace(source,now,x,y,rows,delta,axis):
    for col,mm in zip((0,2),delta,strict=True):
        used = [set(),set()]
        for r in rows:
            a,b = x[r-4,col],y[r-4,col]
            uv = optical.align(a,b,mm,axis)
            distance = float(np.linalg.norm(optical.ray(a+.001*mm*axis)-optical.ray(b)))
            if uv is None:
                return dict(cause='identity',row=r,col=col,residual=distance)
            for name,f,p,seen in zip(('reference','arrival'),(source,now),uv,used,strict=True):
                cell = tuple(np.rint(p))
                if optical.local.lift(f[:2],p,optical.K) is None:
                    return dict(cause='depth',row=r,col=col,view=name,pixel=p.tolist())
                if cell in seen:
                    return dict(cause='duplicate',row=r,col=col,view=name,pixel=p.tolist())
                seen.add(cell)
    return dict(cause='complete')


def inspect(n,ask,old,views):
    folder,files = BASE/n,read(BASE/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    axis = np.array(d['observations']['arrival']['call']['result']['u'])
    def frame(k):
        return dual.image(folder,files,k,d[k]['digest'])
    held = read(BASE/'chain/predictions.json')[n]['cycles']['2']['hold']
    sources = {k:(frame(k),optical.values(held[k]['reply']['current'])) for k in TAGS[:-1]}
    results = []
    for item,v in zip(old,views,strict=True):
        now = frame(v['tag'])
        _,direct = exp.adjacent.PRIMARY(ask,None,now)
        surface = v['surface']['approach']
        check(item['images']==v['images'] and v['images'][0]==d[v['tag']]['digest'],'different arrival')
        cases = []
        for path,q in zip(surface['paths'],item['paths'],strict=True):
            view,gaps = prior.combine(now,direct['reply'],path,surface['rows'])
            reg = q['registration']
            rows = reg['rows']
            y = optical.values(view)
            check(rows==surface['rows'] and gaps==q['gaps'] and reg['checks']==optical.verdict(reg)
                  and eye.span(held[END]['initial_reply'],view)==q['measurement']==reg['raw'],
                  'different outer point or width')
            for k,(source,x) in sources.items():
                ref = reg['comparisons'][k]
                check(all(optical.supports(m) for m in ref['matches']),'missing forward or reverse match')
                for i,radius in enumerate(optical.SCALES):
                    offsets = [m[i]['mm'] for m in ref['matches']]
                    args = source,now,x,y,rows,offsets,axis
                    event = trace(*args)
                    pair = optical.projected(*args)
                    check((pair is None)==(event['cause']!='complete') and
                          ref['tests'][radius]['relative']==(optical.fixed(*pair,rows) if pair else None)
                          and (pair is not None or ref['tests'][radius]['loaded'] is None),'unexplained rejection')
                    cases.append(dict(event,reference=k,radius=radius))
        results.append(dict(images=item['images'],primary=item['primary'],cases=cases))
    return results


def summarize(rows):
    check(list(rows)==list(SLOTS) and all(len(s)==3 for s in rows.values()),'missing group')
    views = [x for seq in rows.values() for x in seq]
    schedule = [(k,r) for k in TAGS[:-1] for r in optical.SCALES]*4
    check(len({i for x in views for i in x['images']})==12 and all(x['primary']==(i%3==0) and
          [(v['reference'],v['radius']) for v in x['cases']]==schedule for i,x in enumerate(views)),
          'incomplete comparison')
    events = [v for x in views for v in x['cases']]
    counts = Counter(x['cause'] for x in events)
    failures = [x for x in events if x['cause']!='complete']
    check(all(x['cause'] in ('duplicate','identity','depth') and x['col'] in (0,2)
              and 4<=x['row']<=7 and (x['cause']!='identity' or x['residual']>1.) for x in failures),
          'unexplained comparison')
    return dict(images=len(views),tests=len(events),causes=dict(counts),
        failed_by_test=dict(Counter(x['reference']+'/'+x['radius'] for x in failures)),
        failed_by_point=dict(Counter(str(x['col'])+'/'+str(x['row']) for x in failures)),
        authority=False,qualification=False,independent_trials=0)


def main():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    predictions = read(prior.OUT/'predictions.json')
    views = read(clock.prior.OUT/'predictions.json')[candidate.ID]
    hd = exp.hd
    with (run.optics(),run.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        check(hd.hold.WORKER==flow.CALIBRATED,'different optical reader')
        rows = {n:inspect(n,ask,predictions[n],views[n]) for n in SLOTS}
    report = summarize(rows)
    check(plan()==cfg,'changed sources')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    main()
