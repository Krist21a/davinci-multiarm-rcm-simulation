"""Measure discrete transverse tolerance in native frozen cuts. Never issue a motion."""
from collections import Counter
from contextlib import chdir
from hashlib import sha256
from pathlib import Path
import statistics
import sys

import numpy as np

import phase4_third_joint as joint
from phase4_third_joint import (ROOT,HOME,DATA,SLOTS,TRIALS,read,sha,check,emit,lock,first,prior,
                                load_slot,KEYS)

ID = 'phase4_third_corridor_v1'
OUT = DATA/ID
SOURCE = HOME/joint.ID
PIN = '3579cc4873831bf05083035324a545bbcd8c7d3bc4d6bfa41d11fcfd9066cc9f'
MODES = ('registered','direction')
GRID = range(-12,13)
HALF = 5
native = prior.native
EXPECTED = {(11+24*j,11+24*j+d) for j in (5,6) for d in (1,25)}


def plan():
    s = read(SOURCE/'summary.json')
    check(sha(SOURCE/'summary.json')==PIN and s['lock']==sha(SOURCE/'lock.json')
          and s['scores']==sha(SOURCE/'scores.json') and s['selected']==MODES[1]
          and s['available']==43 and read(SOURCE/'start.json')==joint.plan(),'changed joint study')
    files = [Path(__file__),Path(joint.__file__),Path(native.__file__),Path(native.initial.__file__),
             native.initial.TISSUE,ROOT/'scripts/tests/test_lua_safety.py',
             *(SOURCE/(n+'.json') for n in ('start','summary','lock','scores'))]
    return dict(id=ID,parent=PIN,slots=SLOTS,trials=TRIALS,methods=list(MODES),
        offsets_mm=[i/100 for i in GRID],half_width_mm=HALF/100,
        sources={**joint.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        design='Post hoc analysis after negative lateral failures in the narrow guide. Freeze the two '
               'unchanged endpoint proposals from the locked joint comparison. No new estimates. '
               'At step 375 replay the original native sweeps over a signed grid along material u, '
               'using identical five-row topology. Check all three archived anchors per case. '
               'Record newly lost edges, first departures from the exact seven-row target on each '
               'side, contiguous sampled reach from zero and intersection of centres tolerating '
               'all samples within 0.05 mm. Reuse only identical input bytes. Grid ends are censored. '
               'This is a discrete static sensitivity study, not a continuous guarantee or a control '
               'correction. No input from the ongoing trial.')


def predict():
    info = plan()
    check(sha(joint.OUT/'lock.json')==sha(SOURCE/'lock.json')
          and read(SOURCE/'lock.json')==lock(joint.OUT),'changed optical predictions')
    data = read(joint.OUT/'predictions.json')
    check(list(data)==[n+'/'+s for n in TRIALS for s in SLOTS],'missing historical slot')
    rows = {}
    for k,r in data.items():
        if 'methods' in r:
            rows[k] = dict(sources=r['sources'],ends={
                m:r['methods'][m]['candidate']['hypothetical_q'] for m in MODES})
        else:
            rows[k] = r
    check(sum('ends' in r for r in rows.values())==43 and lock(joint.OUT)==read(SOURCE/'lock.json'),
          'changed parent coverage')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def signature(*arrays):
    h = sha256()
    for x in arrays:
        h.update(str((x.dtype.str,x.shape)).encode('ascii'))
        h.update(x.tobytes())
    return h.hexdigest()


def sweep_grid(model,runtime,pose,xyz,u,edges,baseline):
    rows,anchors = [],[]
    old = np.asarray(edges).reshape(-1,3)
    for i in GRID:
        q = pose.copy()
        q[:,3] += .001*(i/100)*u
        cut = native.sweep(runtime,model,q,xyz,edges)
        new = cut.reshape(-1,3)
        check(np.array_equal(new[:,:2],old[:,:2]) and (new[:,2]<=old[:,2]).all(),'changed topology')
        hits = sorted(sorted([int(a),int(b)]) for a,b,_ in new[new[:,2]!=old[:,2]])
        check(bool(native.exact(cut,7))==(set(map(tuple,hits))==EXPECTED),'different material target')
        rows.append(hits)
        if i/100 in joint.OFFSETS:
            anchors.append(dict(native.describe(cut,baseline),exact=bool(native.exact(cut,7)),offset_mm=i/100))
    return rows,sorted(anchors,key=lambda v:joint.OFFSETS.index(v['offset_mm']))


def assess(key,item,model,runtime,cache,previous):
    if 'ends' not in item:
        check(previous==item,'different missing slot')
        return item
    name,slot = key.split('/')
    folder,files,d,_ = load_slot(name,slot)
    check(all(sha(folder/k)==files[slot+'/'+k] for k in ('result.json','support.npz','uncut.json','final.json'))
          and previous['sources']==item['sources'] and item['sources'][1:]==[d[k]['digest'] for k in KEYS]
          and d['third_confirm']['steps']==375 and d['third_confirm']['consumed'],'changed checkpoint')
    baseline,edges = prior.network(folder,read(folder/'result.json'),d)
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        xyz,u = z['nodes'][374],z['u']
    check(abs(np.linalg.norm(u)-1.)<1.e-7,'invalid material axis')
    result = {}
    for m in MODES:
        pose = model.pose(np.asarray(item['ends'][m]))
        sig = signature(pose,xyz,u,edges)
        if sig not in cache:
            cache[sig] = sweep_grid(model,runtime,pose,xyz,u,edges,baseline)
        hits,anchors = cache[sig]
        check(anchors==previous['methods'][m]['tests'],'different native anchor')
        result[m] = dict(signature=sig,hits=hits)
    return dict(methods=result)


def location(pair):
    row = min(pair)//24
    return 'entrance' if row==0 else 'tip' if row>=6 else 'interior'


def window(hits):
    check(len(hits)==len(GRID),'missing offset')
    records = {}
    for i,edges in zip(GRID,hits,strict=True):
        check(all(0<=a<b<336 for a,b in edges) and edges==sorted(edges)
              and len(set(map(tuple,edges)))==len(edges),'malformed edge list')
        records[i] = set(map(tuple,edges))
    valid = {i for i,e in records.items() if e==EXPECTED}
    check(0 in valid,'changed nominal cut')
    sides = []
    for sign in (-1,1):
        extent = 0
        while sign*(extent+1) in valid:
            extent += 1
        k = sign*(extent+1)
        if k not in records:
            reason = 'censored'
        else:
            hit = records[k]
            reason = '+'.join(sorted({'extra_'+location(p) for p in hit-EXPECTED} |
                                     {'miss_'+location(p) for p in EXPECTED-hit}))
        sides.append((extent/100,reason))
    centres = {i for i in GRID if set(range(i-HALF,i+HALF+1))<=valid}
    return sides,centres


def group(rows):
    pairs = [window(r['hits']) for r in rows]
    sides = []
    for i in (0,1):
        distances,reasons = zip(*(s[i] for s,_ in pairs))
        sides.append(dict(min_mm=min(distances),median_mm=statistics.median(distances),
                          max_mm=max(distances),first=dict(Counter(reasons))))
    return dict(n=len(rows),distinct=len({r['signature'] for r in rows}),
                negative=sides[0],positive=sides[1],nominal_band=sum(0 in c for _,c in pairs),
                any_band=sum(bool(c) for _,c in pairs),
                common_mm=[i/100 for i in sorted(set.intersection(*(c for _,c in pairs)))])


def summarize(rows):
    reference = read(SOURCE/'scores.json')
    check(list(rows)==list(reference) and sha(SOURCE/'scores.json')==read(SOURCE/'summary.json')['scores'],
          'missing slot')
    usable = {}
    seen = {}
    for k,r in rows.items():
        if 'methods' not in reference[k]:
            check(r==reference[k],'wrong missing case')
            continue
        check(list(r['methods'])==list(MODES),'missing endpoint')
        usable[k] = r['methods']
        for mode,row in r['methods'].items():
            check(len(row['signature'])==64 and seen.setdefault(row['signature'],row['hits'])==row['hits'],
                  'inconsistent repeated state')
            for t in reference[k]['methods'][mode]['tests']:
                hits = set(map(tuple,row['hits'][GRID.index(round(100*t['offset_mm']))]))
                check((hits==EXPECTED)==t['exact'] and len(hits)+10==t['lost'] and
                      hits-EXPECTED=={tuple(sorted(p)) for p in t['off_centre']},'anchor damage mismatch')
    stats = {m:dict(overall=group([v[m] for v in usable.values()]),
                    mounts=[group([v[m] for k,v in usable.items() if k.endswith('/'+s)]) for s in SLOTS])
             for m in MODES}
    return dict(slots=len(rows),available=len(usable),distinct=len(seen),anchors=len(usable)*len(MODES)*3,
                comparisons=len(usable)*len(MODES)*len(GRID),stats=stats,authority=False,
                qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and read(OUT/'start.json')==plan(),'unsealed inputs')
    model,runtime = first.reach.constants()[0],prior.old.stage.native.LuaRuntime()
    reference = read(SOURCE/'scores.json')
    cache,rows = {},{}
    with chdir(OUT):
        for key,item in read(OUT/'predictions.json').items():
            rows[key] = assess(key,item,model,runtime,cache,reference[key])
            if len(rows)%4==0:
                print(len(rows),len(cache),flush=True)
    report = summarize(rows)
    check(plan()==read(OUT/'start.json') and lock(OUT)==read(OUT/'lock.json') and
          sha(OUT/'lock.json')==pin,'changed sources during scoring')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['comparisons'],report['distinct'],sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
