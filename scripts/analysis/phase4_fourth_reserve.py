"""Compare optical reserve across all fractions at the two known restage failures."""
from contextlib import chdir
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_fourth_staged as previous
from phase4_fourth_staged import (HOME,DATA,ROOT,read,sha,emit,check,lock,old,a,first)

ID = 'phase4_fourth_reserve_v1'
OUT = DATA/ID
CASES = {'phase4_visual_resume_v7/probe_0_0':'40b6e39404213ccec3f6b1b954a9bf6c60aebcb988006355eb7e55e96b61943e',
         'phase4_visual_resume_v15/probe_3_0':'defb0dcc8206d101f199c763ee20921c820102600a72990aa01b5333e3dc2c4e'}
MODES = ('furthest','middle','minimax','product')
allocation = old.allocation


def plan():
    files = [Path(__file__),Path(previous.__file__),Path(old.__file__),Path(allocation.__file__),
             Path(allocation.budget.__file__),Path(a.__file__),Path(a.adjustment.__file__),
             old.native.initial.TISSUE,HOME/previous.ID/'summary.json',HOME/previous.ID/'scores.json',
             HOME/old.ID/'summary.json',HOME/old.ID/'scores.json']
    for key,pin in CASES.items():
        name,slot = key.split('/')
        p = HOME/name
        s = read(p/'resume/summary.json')
        check(sha(p/'resume/summary.json')==pin and sha(p/'lock.json')==s['physical']
              and s['scores']==sha(p/'resume/scores.json') and slot in s['stops'],'changed failure')
        files.extend((p/'lock.json',p/'resume/summary.json',p/'resume/scores.json'))
    check(sha(HOME/previous.ID/'summary.json')=='efdc3a1fb2f34d4cc88808e8a6ad621124b36f4efc9abb3b8ba6b91e09df22b8'
          and read(HOME/previous.ID/'summary.json')['scores']==sha(HOME/previous.ID/'scores.json')
          and read(HOME/old.ID/'summary.json')['scores']==sha(HOME/old.ID/'scores.json'),'unbound references')
    return dict(id=ID,cases=CASES,modes=list(MODES),offsets=list(map(list,old.SHIFTS)),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Exploratory follow-up on two known common-origin refusals. Earlier native grades '
               'for the most advanced and median feasible fractions have been seen. Reconstruct '
               'the original grid of 32 options using only the earlier two near frames and intact '
               'optical reference, recheck all constraints, and rank before native scoring. Compare '
               'furthest and lower middle to maximizing the smaller of the two remaining position '
               'margins or maximizing their product. Each margin subtracts the worst observed error '
               'from the existing 0.40 mm requirement. Break ties toward a longer reach. Keep all '
               'refusals. Require lower worst optical origin error in both cases and no loss of '
               'nominal or shifted exact cuts or clearance on either. Only the original confirmation '
               'state may be replayed. No counterfactual post-move observation or new qualification.')


def choose(rows):
    good = [i for i,r in enumerate(rows) if 'error' not in r]
    check(len(rows)==32 and good,'no valid fraction grid')
    def score(i,product):
        r = rows[i]
        x,y = .40-r['start_mm'],.40-r['end_mm']
        check(x>=0. and y>=0.,'out of bounds')
        return (x*y if product else min(x,y)),i
    return dict(furthest=good[-1],middle=good[(len(good)-1)//2],
                minimax=max(good,key=lambda i:score(i,False)),product=max(good,key=lambda i:score(i,True)))


def predict_one(key,params):
    name,slot = key.split('/')
    folder,_,d,station = old.load_slot(name,slot)
    model = params[0]
    cycle = d['cycles']['3']
    keys = a.tags(3)[:2]
    early = dict(cycles={'3':dict(images={k:cycle['images'][k] for k in keys},approach=cycle['approach'])},
                 observations=dict(settled=d['observations']['settled']),fourth=d['fourth'],**{k:d[k] for k in keys})
    args = early,3,station,*params,read(folder.parent/'registration.json')['binding']['settings']
    records = []
    baseline = allocation.baseline.near

    def trace(*args):
        try:
            p = baseline(*args)
        except ValueError as exc:
            records.append(dict(error=str(exc)))
            raise
        records.append(dict(plan=p))
        return p

    with patch.object(allocation.baseline,'near',trace):
        reference = allocation.inspect(args)
    check(len(records)==33 and records.pop(0)==reference['baseline']==dict(error='no common closed pose'),
          'different allocation branch')
    views = a.path.pair([cycle['images'][k] for k in keys],[d[k] for k in keys],station,model,'near')
    ref = a.adjustment.reference.reference(early['observations']['settled'],station)
    frames = [ref['axes'],*([v['u'],v['v']] for v in views)]
    metrics = []
    for i,r in enumerate(records):
        if 'error' in r:
            metrics.append(r)
            continue
        p = r['plan']
        c = p['candidates'][-1]
        start,end = [model.pose(np.array(c[k])) for k in ('start_q','hypothetical_q')]
        checks = [a.adjustment.orientation(dict(axes=axes),v['front'],model,start,end)
                  for axes in frames for v in views]
        check(len(checks)==6 and all(t['ok'] for t in checks) and p['budget']['mode']=='restage'
              and c['travel_mm']<=p['budget']['limit_mm'] and c['clearance_mm']>=.40,
              'unsupported grid point')
        metrics.append(dict(start_mm=max(t['start']['error_mm'] for t in checks),
                            end_mm=max(a.distance(end[:,3],v['target']) for v in views)))
    picks = choose(metrics)
    proposals = {m:dict(records[i],fraction=i/32.,original='restage') for m,i in picks.items()}
    check(all(proposals[m]==reference[m] for m in ('furthest','middle')),'changed previous choice')
    return dict(metrics=metrics,picks=picks,proposals=proposals)


def predict():
    info = plan()
    params = first.reach.constants()
    data = {k:predict_one(k,params) for k in CASES}
    check(plan()==info,'changed sources')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    emit(OUT/'predictions.json',data)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def assess(k,r,model,runtime):
    # Duplicate choices have exactly the same pose. Run each unique proposal once.
    distinct = {str(i):r['proposals'][m] for m,i in r['picks'].items()}
    tests = {}
    for i,v in distinct.items():
        tests[i] = old.grade(k,dict(baseline=v),model,runtime)['baseline']
    return dict(metrics=r['metrics'],picks=r['picks'],tests=tests)


def summarize(rows):
    check(list(rows)==list(CASES),'incomplete comparison')
    stats = {}
    for j,(key,row) in enumerate(rows.items()):
        check(row['picks']==choose(row['metrics']) and set(row['tests'])==set(map(str,row['picks'].values())),
              'different choices')
        prior = read(HOME/(old.ID if j==0 else previous.ID)/'scores.json')[key]
        if j:
            prior = prior['pre']
        stats[key] = {}
        for m,i in row['picks'].items():
            item = row['tests'][str(i)]
            if m in ('furthest','middle'):
                check(item==prior[m],'different historical grade')
            tests = item['tests']
            check([t['offset'] for t in tests]==list(map(list,old.SHIFTS)) and item['fraction']==i/32.
                  and all(t['exact']==(t['lost']==18 and not t['off_centre'] and
                       t['prefix']==t['partial']==t['farthest']==9) for t in tests)
                  and item['passed']==bool(item['intact'] and item['aligned'] and item['geometry']['ok']
                       and tests[0]['exact'] and tests[0]['room_mm']>0.),'invalid replay')
            stats[key][m] = dict(row['metrics'][i],fraction=i/32.,passed=item['passed'],
                robust=sum(t['exact'] and t['room_mm']>0. for t in tests[1:]))
    choices = [m for m in MODES[1:] if all(s[m]['passed'] and s[m]['robust']>=s['furthest']['robust']
               and s[m]['start_mm']<s['furthest']['start_mm'] for s in stats.values())]
    return dict(stats=stats,eligible=choices,authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and read(OUT/'start.json')==plan(),'unsealed positions')
    model,runtime = first.reach.constants()[0],old.old.stage.native.LuaRuntime()
    with chdir(OUT):
        rows = {k:assess(k,r,model,runtime) for k,r in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
