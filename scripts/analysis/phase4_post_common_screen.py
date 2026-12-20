"""Cross-history transfer of the common-ray depth check. Optical screening only."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_post_common_ray as vision
import phase4_post_banks as previous
from phase4_post_visibility import (ROOT,HOME,DATA,study,run,dual,sha,read,emit,lock,check,
                                    material,POST,END,CONTROL,SLOTS,eye)
from phase4_post_support import exp,flow

ID = 'phase4_post_common_ray_v1'
OUT = DATA/ID
PIN = '486c89a21422cde4015fc000c7479a89292135828e55c0930b969a8814663dd3'
PARK = 'second_park'
ANCHORS = ('arrival',PARK,END)
FIXTURE = ('third_park','third_fixture_middle','third_fixture')
PROBES = {
    'phase4_third_fixture_v3':'5c563f1d3a185e76bb6d6f1402455792c1f48e839f8936c98f845ce51abdeb7f',
    'phase4_third_crossover_v1':'0d43596af1c4249abc36f5171eaf872d2a88577f51448d103e0909d993e486c9',
    'phase4_return_feedback_v1':'a4c1f2ddbf3bdfee0c352ee6fd742cb23e97c508f6419facf9bbc3b221ab04cc',
    'phase4_return_feedback_v2':'faad783850ca4f43e83aba1dd966a894753182aac14c3d8f88439b70a2da7456'}
KEYS = (CONTROL,run.ID,study.ID,*PROBES)
ALL = tuple(run.SLOTS)
CHECKS = ('raw','paired','robust')


def schedule():
    return {g:{n:({POST:462 if g==CONTROL else 587} if g not in PROBES else
                   {k:t for k,t in zip(FIXTURE,(463,469,475),strict=True) if t!=469 or 'feedback' in g})
               for n in (SLOTS if g in (run.ID,study.ID) else ALL)} for g in KEYS}


def plan():
    p = previous.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/previous.ID/'summary.json')
          and read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(HOME/previous.ID/'scores.json')
          and read(p/'summary.json')['lock']==sha(p/'lock.json') and lock(p)==read(p/'lock.json')
          and read(p/'start.json')==previous.plan(),'unverified post-closure study')
    for g,pin in PROBES.items():
        p = DATA/g
        q = p/'fixture'
        s = read(q/'summary.json')
        check(pin==sha(q/'summary.json')==sha(HOME/g/'fixture/summary.json')
              and s['physical']==sha(p/'lock.json')==sha(HOME/g/'lock.json')
              and s['scores']==sha(q/'scores.json')==sha(HOME/g/'fixture/scores.json')
              and read(q/'lock.json')==lock(q) and sha(q/'lock.json')==s['lock'],
              'unverified post-closure fixture')
    paths = [Path(__file__),*(Path(m.__file__) for m in (vision,vision.rim,vision.rim.baseline,
             vision.rim.aperture,vision.rim.aperture.direct,vision.local,vision.tracking,eye.contour,
             previous,dual,exp,flow,material))]
    return dict(id=ID,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},parent=PIN,
        fixtures=PROBES,slots=schedule(),modes=list(vision.MODES),authority=False,qualification=False,
        independent_trials=0,design='Use both optical references on the same native front pixel for every '
        'previously supported arrival row. First test zero displacement, then bidirectional two-scale '
        'contour motion, then their intersection. Refit depths and retain the current independent inner '
        'samples. Select a centre only by minimax ray distance. Bound widths over all common matches. '
        'Report original thresholds and existing 4/7-section aperture vetoes. All 48 returns across seven '
        'archives, including repeated shots, refusals and shifted sides. Count unique optical inputs and '
        'physical histories separately. Require both reserved targets, all four ordinary controls, all '
        'actual bilateral and full widths normal at loading and no false normal on perturbations for '
        'consideration. Report the same-row left gauge separately. No command or qualification.')


def observe(g,n,tags,ask,cache):
    p = DATA/g
    files = read(p/'lock.json')
    d = read(dual.evidence(p/n,files,'run.json'))
    first = d['observations']['arrival']
    axes = first['call']['result']
    check(axes['observed'] and axes['bound'] and axes['digest']==first['digest'] and first['steps']==144
          and d[PARK]['steps']==353 and d[END]['consumed'] and
          d[END]['steps']==(534 if g in (run.ID,study.ID) else 409),'wrong optical anchors')
    def frame(k):
        return dual.image(p/n,files,k,(first if k=='arrival' else d[k])['digest'])
    loaded,park,arrival = [frame(k) for k in ANCHORS]
    a = d['hold']['arrival']['reply']
    b = d['cycles']['2']['hold'][END]['reply']['current']
    flags = str((a['facts'],b['facts'],a['measurement'],b['measurement'],axes)).encode()
    anchor = sha256(flags).hexdigest()
    out = {}
    for k,t in tags.items():
        now = frame(k)
        ids = [first['digest'],d[PARK]['digest'],d[END]['digest'],d[k]['digest']]
        check(d[k]['steps']==t and len(set(ids))==4,'changed optical order')
        key = (anchor,*ids)
        if key not in cache:
            _,single = exp.adjacent.PRIMARY(ask,None,now)
            test = vision.evaluate((loaded,a),(arrival,b),now,single['reply'],axes['u'])
            aperture = vision.aperture(axes,a,park,now)
            check(test['images']==[ids[0],*ids[2:]],'different work camera')
            cache[key] = dict(images=ids,reference=anchor,fit=test,aperture=aperture)
        out[k] = cache[key]
    return out


def predict(cfg):
    hd = exp.hd
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows,cache = {},{}
    with (run.optics(),run.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        check(hd.hold.WORKER==flow.CALIBRATED,'changed primary reader')
        for g,names in cfg['slots'].items():
            rows[g] = {n:observe(g,n,tags,ask,cache) for n,tags in names.items()}
            print('read',g,len(cache),flush=True)
    check(plan()==cfg,'changed sources')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,seq):
    p = DATA/g
    files = read(p/'lock.json')
    d = read(dual.evidence(p/n,files,'run.json'))
    with np.load(dual.evidence(p/n,files,'support.npz'),allow_pickle=False) as src:
        nodes = src['nodes']
    rows = {}
    for k,x in seq.items():
        t = d[k]['steps']
        at = d[END]['steps']
        a,b,c = nodes[[143,at-1,t-1]]
        actual = material.spans(a,c)
        relative = material.spans(b,c)
        fit = x['fit']
        registered = {}
        for name,method in fit['methods'].items():
            y = method['summary']
            check(vision.aggregate(fit['rows'],method['tests'])==y,'changed common rays')
            registered[name] = y
        idx = np.array(fit['rows'])
        fixed = vision.tracking.measure(a[idx][:,[1,14]],c[idx][:,[1,14]])
        fixed['rows'] = [fit['rows'][i-4] for i in fixed['rows']]
        check(t==schedule()[g][n][k] and k in d and d[k]['digest']==x['images'][-1] and
              not fit['authority'] and fit['images']==[x['images'][0],*x['images'][2:]],
              'unpaired post-closure image')
        rows[k] = dict(images=x['images'],geometry=sha256(nodes[[143,352,at-1,t-1]].tobytes()).hexdigest(),
                       tick=t,actual=actual,relative=relative,matched_left=fixed,rows=fit['rows'],
                       motion=fit['motion'],inner=fit['inner'],aperture=x['aperture'],methods=registered)
    return rows


def summarize(data):
    plan = schedule()
    check(list(data)==list(plan),'missing cohort')
    seq = []
    for g,group in data.items():
        check(list(group)==list(plan[g]),'missing comparison')
        for n,r in group.items():
            check(list(r)==list(plan[g][n]),'changed return schedule')
            for k,x in r.items():
                a = x['aperture']
                check(x['tick']==plan[g][n][k] and len(x['images'])==len(set(x['images']))==4
                      and list(x['methods'])==list(vision.MODES) and not a['authority'] and
                      a['quiet']==all(a[key]['quiet'] for key in ('original','dense'))
                      and list(x['actual'])==list(material.STATIONS),'changed fresh evidence')
                for method,m in x['methods'].items():
                    check(m['rows']==x['rows'] and not m['authority'] and
                          m['complete']==all(m['counts']) and
                          (not m['complete'] or method=='fixed' or x['motion']) and
                          (not m['robust'] or m['raw'] and m['paired'] and m['distinct'] and
                           all(v['inside'] for v in m['bounds'])),'different fit')
                good = all(v['action']=='in_band' for v in x['actual'].values())
                seq.append((g,x,good))
    report = {}
    for mode in vision.MODES:
        group = report[mode] = {}
        for label in ('complete',*CHECKS):
            ok = [(g,x,y) for g,x,y in seq if x['methods'][mode][label]]
            admitted = [(g,x,y) for g,x,y in ok if x['aperture']['quiet']]
            group[label] = dict(n=len(ok),false=sum(not y for _,_,y in ok),
                matched_errors=sum(x['matched_left']['action']!='in_band' for _,x,_ in ok),
                reserved=sum(g==study.ID for g,_,_ in ok),baseline=sum(g==run.ID for g,_,_ in ok),
                with_aperture=len(admitted),false_joint=sum(not y for _,_,y in admitted),
                ordinary_joint=sum(g==CONTROL and y for g,_,y in admitted),
                reserved_joint=sum(g==study.ID and y for g,_,y in admitted))
    final = report['intersection']['robust']
    return dict(images=len(seq),unique=len({tuple(x['images']) for _,x,_ in seq}),
        histories=len({x['geometry'] for _,x,_ in seq}),adverse=sum(not y for _,_,y in seq),
        motion=sum(x['motion'] for _,x,_ in seq),aperture=sum(x['aperture']['quiet'] for _,x,_ in seq),
        false_aperture=sum(x['aperture']['quiet'] and not y for _,x,y in seq),methods=report,
        screen=final['reserved_joint']==2 and final['ordinary_joint']==4 and not final['false_joint'],
        authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==cfg and not (OUT/'scores.json').exists(),'unverified optical seal')
    rows = {g:{n:grade(g,n,v) for n,v in seq.items()} for g,seq in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(plan()==cfg and read(OUT/'lock.json')==lock(OUT),'changed inputs')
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
