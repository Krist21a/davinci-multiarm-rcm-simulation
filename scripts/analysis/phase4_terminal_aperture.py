"""Sealed optical slit evidence versus paired native span changes, including shifted-grip controls."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_terminal_aperture_optics as eye
import phase4_post_partition as split
import phase4_fourth_crossed as parent
from phase4_fourth_crossed import ROOT,DATA,HOME,read,sha,emit,check,dual,POST,lock,material

ID = 'phase4_terminal_aperture_v1'
OUT = DATA/ID
PIN = '6ce647522cbb99dc17c1de83529cf3aba6f8b874433ce9db0b9502478266132f'
PARK = 'third_park'
FINAL = ('fourth_post','fourth_park')


def schedule():
    result = parent.parent.schedule()
    for donor in read(HOME/parent.ID/'start.json')['donors']:
        g,n = donor.split('/')
        tags = result[g][n]
        for k,t in zip(FINAL,parent.AFTER,strict=True):
            tags[k] = tags[POST]+t
    return result


def plan():
    p = parent.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/parent.ID/'summary.json')
          and read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(HOME/parent.ID/'scores.json')
          and read(p/'summary.json')['lock']==sha(p/'lock.json') and read(p/'lock.json')==lock(p)
          and read(p/'start.json')==parent.plan(),'changed comparison')
    paths = [Path(__file__),*(Path(m.__file__) for m in (parent,split,eye,eye.aperture,eye.aperture.direct,
             parent.parent,dual,material))]
    return dict(id=ID,parent=PIN,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        slots=schedule(),authority=False,qualification=False,independent_trials=0,
        design='All 52 third-cut records and both real fourth returns from each of five original controls. '
        'Single-exposure natural opening using the existing two-bank depth test. Seven sections per band, '
        'majority support and unique boundary pixels. Use measured initial length divided by 13 for spacing. '
        'Require near, middle and terminal evidence with no majority in the beyond band. Repeat without '
        'any depth. Seal optical evidence first. Grade independently by original cut history and decompose '
        'the two chords from the prior return into intact banks and the central gap. Report traction at '
        'unchanged topology separately. A visible recess cannot certify missing links or authorize release.')


def observe(g,n,tags):
    p = DATA/g
    f = read(p/'lock.json')
    d = read(dual.evidence(p/n,f,'run.json'))
    first = d['observations']['arrival']
    axes = first['call']['result']
    check(axes['observed'] and axes['bound'] and first['digest']==axes['digest'] and first['steps']==144,
          'unbound optical axes')
    basis = [np.asarray(axes[k],float) for k in ('front_m','u','v')]
    args = (*basis,axes['half_mm'],axes['length_mm'])
    result = {}
    for k,t in tags.items():
        row = d[k]
        check(t==row['steps'] and row['digest']!=first['digest'],'different exposure')
        image = dual.image(p/n,f,k,row['digest'])
        q = eye.observe(image,*args)
        blank = eye.observe((image[0],np.zeros_like(image[1]),np.zeros_like(image[2])),*args)
        result[k] = dict(reading=q,blank=blank,images=[first['digest'],row['digest']],tick=t)
    return result


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    groups = {}
    for g,group in cfg['slots'].items():
        groups[g] = {n:observe(g,n,tags) for n,tags in group.items()}
        print('optical',g,flush=True)
    check(plan()==cfg,'changed inputs')
    emit(OUT/'predictions.json',groups)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def validate(x):
    check(not x['authority'] and list(x['bands'])==list(eye.BANDS) and .70<x['pitch']<1.10,
          'unexpected reading')
    q = {}
    for k,group in x['bands'].items():
        q[k] = eye.support(group['rows'])
        check(q[k]==group['summary'],'different transects')
    hit = all(q[k]['visible'] for k in eye.BANDS[:3]) and not q['beyond']['visible']
    check(hit==x['extension'],'different visual decision')
    return q


def grade(g,n,seq):
    p = DATA/g
    f = read(p/'lock.json')
    d,r = (read(dual.evidence(p/n,f,k+'.json')) for k in ('run','result'))
    with np.load(dual.evidence(p/n,f,'support.npz'),allow_pickle=False) as z:
        nodes,tcp = z['nodes'],z['tcp']
    records = {}
    for k,v in seq.items():
        i = v['tick']-1
        closure = r['monitor'][i]['closures']
        check(closure==(4 if k in FINAL else 3) and v['tick']==d[k]['steps']
              and v['images']==[d['observations']['arrival']['digest'],d[k]['digest']],'wrong return')
        bands,blank = (validate(v[name]) for name in ('reading','blank'))
        deleted = sum(q['n'] for q in blank.values())
        current = dict(images=v['images'],tick=i+1,closures=closure,bands=bands,blank=deleted,
                       extension=v['reading']['extension'],authority=False,
                       state=sha256(nodes[i].tobytes()).hexdigest(),change=None)
        records[k] = current
        if k in (POST,PARK):
            continue
        start = POST if k in FINAL else PARK
        j = seq[start]['tick']-1
        check(j<i and r['monitor'][j]['closures']==3,'invalid contrast')
        prev = records[start]['bands']
        delta = {m:(None if None in (prev[m]['width'],bands[m]['width']) else
                    prev[m]['width']-bands[m]['width']) for m in eye.BANDS}
        move = 1000.*np.linalg.norm(tcp[j:i+1,:,:,3]-tcp[j,:,:,3],axis=2).max()
        if k in FINAL:
            check(np.all(tcp[j:i+1]==tcp[j]) and r['tissue']['cut_events'][3]['constraints']==4,
                  'different fourth grip or cut')
        current['change'] = dict(source=start,mm=delta,jaw_max_mm=float(move),
            physical=split.compare(nodes[j],nodes[i]),
            pair=sha256(nodes[[j,i]].tobytes()).hexdigest())
    return records


def summarize(rows):
    slots = schedule()
    check(list(rows)==list(slots),'missing group')
    samples = []
    for g,group in rows.items():
        check(list(group)==list(slots[g]),'missing recording')
        for n,h in group.items():
            check(list(h)==list(slots[g][n]),'missing exposure')
            for k,x in h.items():
                check(x['closures']==(4 if k in FINAL else 3) and x['tick']==slots[g][n][k]
                      and len(set(x['images']))==2 and not x['authority'] and x['blank']==0
                      and list(x['bands'])==list(eye.BANDS),'wrong evidence')
                seen = []
                for q in x['bands'].values():
                    check(0<=q['n']<=7 and q['visible']==(q['distinct'] and q['n']>=4)
                          and q['visible']==(q['width'] is not None),'unsupported width')
                    seen.append(q['visible'])
                check(x['extension']==(all(seen[:3]) and not seen[3]),'different majority')
                c = x['change']
                check((c is None)==(k in (POST,PARK)),'lost pair')
                if c:
                    check(c['source']==(POST if k in FINAL else PARK) and list(c['physical'])==list(material.STATIONS)
                          and (k not in FINAL or c['jaw_max_mm']==0.),'wrong origin')
                    for mm in c['physical'].values():
                        check(list(mm['terms_mm'])==list(split.PARTS)
                              and abs(sum(mm['terms_mm'].values())-mm['total_mm'])<1.e-8,'different sum')
                samples.append((k,x))
    result = {}
    for name,items in (('third',[x for k,x in samples if x['closures']==3]),
                       ('fourth',[x for k,x in samples if x['closures']==4]),
                       ('fixed_topology',[x for k,x in samples if k not in (*FINAL,POST,PARK)])):
        result[name] = dict(n=len(items),unique=len({tuple(x['images']) for x in items}),
            states=len({x['state'] for x in items}),positive=sum(x['extension'] for x in items),
            available={m:sum(x['bands'][m]['visible'] for x in items) for m in eye.BANDS})
    return dict(groups=result,images=len(samples),dropout=sum(x['blank'] for k,x in samples),
                authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unverified observations')
    rows = {g:{n:grade(g,n,v) for n,v in group.items()}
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
