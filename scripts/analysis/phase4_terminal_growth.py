"""Cross-version comparison of aperture growth, visible extension and stationary pairs."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_terminal_aperture as prior
from phase4_terminal_aperture import (ROOT,DATA,HOME,read,sha,emit,check,dual,POST,PARK,FINAL,lock,eye,validate)

ID = 'phase4_terminal_growth_v1'
OUT = DATA/ID
PIN = '56a8a4d3a04650dd39d2a59b17a7962eae246d4673f68b885f7091c1ab78e7f6'
PINS = {
    'phase4_visual_resume_v2':'df5df799dc5e3e5e0ea4a1e0c586ac844531c45aaf2ee43232abe0df52a257bb',
    'phase4_visual_resume_v3':'b4b3b19b1d7ccad5d00f1eff61f6df58b4727a2f791cd251a3314db1975b263b',
    'phase4_visual_resume_v4':'3247893cfa81a5305928b91e2387da205aa3e54cbe89ff8adff454b0b1782c57',
    'phase4_visual_resume_v5':'90934119b5a093660df3db25870673dc2d2a92abb65503024e3d5842bd83b22e',
    'phase4_visual_resume_v6':'b475b758515ce45376f1d3273ff8466355a3c54bceaf91aa8bdd940382d73afc',
    'phase4_visual_resume_v7':'40b6e39404213ccec3f6b1b954a9bf6c60aebcb988006355eb7e55e96b61943e',
    'phase4_visual_resume_v8':'432c9cbcbda934f9968cc9483663a77a30f5a1e53ce2278051f39b7691dc145d',
    'phase4_visual_resume_v9':'099f4c4d83de26f9faba978d0725c269a8ab9d8444336a5d2d72dac746faea99',
    'phase4_visual_resume_v10':'12cb0577635198a69fa45f11b0dd577bc23efdaea3e678cb7216630342234996',
    'phase4_visual_resume_v11':'4a5688f62889c7b7cf249837637a91cc471c5c04ba9ec5a1a18a2b17525ac520',
    'phase4_visual_resume_v12':'5de1feab17c9c79fafa1c8e2af187bc8f420d85e8d5de9f7614ebcaf3dd7dae7',
    'phase4_visual_resume_v13':'ad26a32e47e850425f9772177962c5d92f31da793df6a01d13de47e16e733e1d',
    'phase4_visual_resume_v14':'a9a09d0f25a7e2c52f54b3ec6f4d6db7814b503d9d9057f1dbd49c7ecc17666b',
    'phase4_visual_resume_v15':'defb0dcc8206d101f199c763ee20921c820102600a72990aa01b5333e3dc2c4e',}
METHODS = ('single','difference','robust','agreement')
TIMES = {POST:462,PARK:463,FINAL[0]:566,FINAL[1]:567}


def schedule():
    slots = {}
    for g,pin in PINS.items():
        p = HOME/g
        check(sha(p/'resume/summary.json')==pin and read(p/'resume/summary.json')['physical']==sha(p/'lock.json'),
              'unbound cohort')
        files = read(p/'lock.json')
        group = slots[g] = {}
        for name in files:
            if not name.endswith('/run.json'):
                continue
            n = name.split('/')[0]
            tags = {k:t for k,t in TIMES.items() if n+'/'+k+'.npz' in files}
            if tags:
                check(list(tags)==list(TIMES)[:len(tags)] and POST in tags,'unexpected recording order')
                group[n] = tags
    return slots


def plan():
    p = prior.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/prior.ID/'summary.json')
          and read(p/'summary.json')['lock']==sha(p/'lock.json') and lock(p)==read(p/'lock.json')
          and read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(HOME/prior.ID/'scores.json')
          and prior.plan()==read(p/'start.json'),'changed development measurements')
    for g,pin in PINS.items():
        p = DATA/g
        q = read(p/'resume/summary.json')
        check(sha(p/'resume/summary.json')==pin and q['physical']==sha(p/'lock.json')
              and q['scores']==sha(p/'resume/scores.json')==sha(HOME/g/'resume/scores.json'),
              'different archive')
    paths = [Path(__file__),*(Path(m.__file__) for m in (prior,dual,eye,eye.aperture,eye.aperture.direct))]
    return dict(id=ID,parent=PIN,sources=PINS,slots=schedule(),methods=list(METHODS),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        authority=False,qualification=False,independent_trials=0,
        design='Retrospective cross-version transfer from original development and support perturbations '
        'to all available third and fourth return images of V2 through V15. No fitting. Report the '
        'frozen single-frame rule, middle-band growth above the existing 0.12 mm reference scale, '
        'and matched-section median growth minus MAD above that same scale. Require four unique '
        'levels on both images, preserve the 0.15 mm dispersion cap. Report intersection separately. '
        'Retain all missing pairs. Grade edge identities, original task completion, repeated pixels, '
        'repeated material states and overlap with development separately. No new permission.')


def growth(a,b):
    old,now = [validate(item) for item in (a,b)]
    result = dict(single=b['extension'],difference=False,robust=False,agreement=False,common=[],
                  delta=None,median=None,mad=None,authority=False)
    if not all(s['middle']['visible'] for s in (old,now)):
        return result
    delta = now['middle']['width']-old['middle']['width']
    result.update(delta=delta,difference=delta>.12)
    rows = [r['bands']['middle']['rows'] for r in (a,b)]
    common = [i for i,(x,y) in enumerate(zip(*rows,strict=True)) if x and y]
    result['common'] = common
    if len(common)<4:
        return result
    change = np.array([rows[1][i]['width']-rows[0][i]['width'] for i in common])
    median = float(np.median(change))
    mad = float(np.median(abs(change-median)))
    robust = mad<=.15 and median-mad>.12
    result.update(median=median,mad=mad,robust=robust,agreement=robust and result['single'])
    return result


def pairs(h):
    start = next(iter(h))
    rows = {}
    for k,q in list(h.items())[1:]:
        a = h[start]
        check(a['images'][0]==q['images'][0] and a['images'][1]!=q['images'][1]
              and a['tick']<q['tick'],'non-fresh images')
        original = growth(a['reading'],q['reading'])
        empty = growth(a['blank'],q['blank'])
        check(not any(empty[m] for m in METHODS) and empty['delta'] is None,'depth-free evidence')
        rows[k] = dict(ids=a['images']+[q['images'][1]],ticks=[a['tick'],q['tick']],start=start,
                       result=original,deleted=empty)
    return rows


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    archives = {}
    for g,group in cfg['slots'].items():
        archives[g] = {n:prior.observe(g,n,tags) for n,tags in group.items()}
        print(g,len(group),flush=True)
    raw = read(prior.OUT/'predictions.json')
    check(not set(archives)&set(raw),'overlap')
    data = {g:{n:pairs(h) for n,h in group.items()} for g,group in {**raw,**archives}.items()}
    check(plan()==cfg,'changed study')
    emit(OUT/'observations.json',archives)
    emit(OUT/'predictions.json',data)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,h,raw):
    p = DATA/g
    f = read(p/'lock.json')
    d,r = [read(dual.evidence(p/n,f,k+'.json')) for k in ('run','result')]
    check(pairs(raw)==h,'changed optical records')
    with np.load(dual.evidence(p/n,f,'support.npz'),allow_pickle=False) as z:
        nodes = z['nodes']
    score = read(p/'resume/scores.json')[n] if g in PINS else None
    count = len(score['damage']['events']) if score else None
    if score:
        check(count in (3,4) and score['damage']['events'][2]['exact'],'wrong initial topology')
    for k,x in h.items():
        a,b = x['ticks']
        labels = [r['monitor'][t-1]['closures'] for t in (a,b)]
        check(labels==[3,4 if k in FINAL else 3] and d[k]['digest']==x['ids'][-1]
              and d[x['start']]['digest']==x['ids'][1] and d[k]['steps']==b
              and d[x['start']]['steps']==a,'wrong exposure')
        if score:
            event = score['damage']['events'][labels[1]-1]
            check(event['exact'] and event['edges']['newly_dead_edges']==(18 if k in FINAL else 14),
                  'inexact observed return')
        x['terminal'] = labels[1]==4
        x['state'] = sha256(nodes[[a-1,b-1]].tobytes()).hexdigest()
    return dict(pairs=h,attempts=count,verified=score['verified'] if score else None,
                exact=score['damage']['events'][-1]['exact'] if score else None)


def summarize(rows):
    slots = {**prior.schedule(),**schedule()}
    check(list(slots)==list(rows),'different cohorts')
    dev,test,missing = [],[],[]
    for g,group in rows.items():
        check(list(group)==list(slots[g]),'lost recording')
        for n,q in group.items():
            tags = slots[g][n]
            items = q['pairs']
            check(list(items)==list(tags)[1:],'missing captures')
            if g in PINS and q['attempts']==4 and not any(k in FINAL for k in items):
                missing.append(dict(group=g,slot=n,exact=q['exact'],verified=q['verified']))
            for k,x in items.items():
                z = x['result']
                m,a = z['median'],z['mad']
                check(x['ticks']==[next(iter(tags.values())),tags[k]] and len(set(x['ids']))==3
                      and x['terminal']==(k in FINAL) and not z['authority']
                      and not any(x['deleted'][v] for v in METHODS)
                      and z['common']==sorted(set(z['common'])) and set(z['common'])<=set(range(7))
                      and (m is not None)==(a is not None)==(len(z['common'])>=4)
                      and z['difference']==(z['delta'] is not None and z['delta']>.12)
                      and z['robust']==(m is not None and 0.<=a<=.15 and m-a>.12)
                      and z['agreement']==(z['robust'] and z['single']),'changed pair')
                (test if g in PINS else dev).append((g,n,q['verified'],x))
    seen = {x['state'] for _,_,_,x in dev}
    images = {tuple(x['ids']) for _,_,_,x in dev}
    def stats(batch):
        return dict(n=len(batch),recordings=len({(g,n) for g,n,_,_ in batch}),
            unique=len({tuple(x['ids']) for _,_,_,x in batch}),states=len({x['state'] for _,_,_,x in batch}),
            missing=sum(x['result']['median'] is None for _,_,_,x in batch),
            positive={v:sum(x['result'][v] for _,_,_,x in batch) for v in METHODS})
    groups = {}
    for name,group in (('development',dev),('historical',test),
                       ('different_images',[v for v in test if tuple(v[3]['ids']) not in images]),
                       ('different_states',[v for v in test if v[3]['state'] not in seen]),
                       ('incomplete',[v for v in test if not v[2]])):
        groups[name] = {k:stats([v for v in group if v[3]['terminal']==flag])
                        for k,flag in (('third',False),('fourth',True))}
    return dict(groups=groups,no_fourth_view=missing,unpaired=sum(not q['pairs'] for g in PINS
                for q in rows[g].values()),authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unverified comparisons')
    raw = {**read(prior.OUT/'predictions.json'),**read(OUT/'observations.json')}
    rows = {g:{n:grade(g,n,h,raw[g][n]) for n,h in group.items()}
            for g,group in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(plan()==cfg and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
