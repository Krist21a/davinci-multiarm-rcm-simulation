"""Block depth-noise draws across fixed intact pictures. Synthetic repeats never count as trials."""
from pathlib import Path
import sys

import numpy as np
import phase4_preload_reference as base
import phase4_preload_window as window
from phase4_preload_reference import ROOT,HOME,DATA,SLOTS,KEYS,read,sha,check,emit,lock,sensor,WINDOW

ID = 'phase4_preload_noise_v1'
OUT = DATA/ID
PIN = 'e9d7122e7d3c9bde6beeba404a5b65d466ecfcba7b1eef77be684522064b810c'
SOURCE = HOME/base.ID
OLD,NEW = base.GROUPS
REPEATS = 16
BLOCK = 612041
SHAPE = (512,512)


def plan():
    root = HOME/window.ID
    s = read(root/'summary.json')
    check(sha(root/'summary.json')==PIN and read(root/'start.json')==window.plan()
          and s==dict(window.summarize(read(root/'scores.json')),scores=sha(root/'scores.json'),
                      lock=sha(root/'lock.json')),'unsealed window study')
    sources = dict(base.plan()['sources'])
    files = [Path(__file__),base.WORKER,Path(base.__file__),Path(window.__file__),
             ROOT/'scripts/task/phase4_role_capture.py',ROOT/'scripts/analysis/phase4_resident_reference.py']
    files.extend(root/(name+'.json') for name in ('start','lock','scores','summary'))
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,parent=PIN,keys=KEYS,noise_block=BLOCK,repeats=REPEATS,sources=sources,
        design='Offline sensitivity on the same eight initial wide frames. Keep camera, tool, RGB and '
               'observed validity support fixed. Subtract each recorded float32 depth draw only on '
               'retained pixels. Require exact original-depth round trip and original decisions. '
               'Reapply both historical seeds of each band and 16 common fresh 0.5 mm fields per '
               'pair. Recheck range without trying to reconstruct missing background rays. Compare '
               'intact certificate, paired first three stations, visibility and cycle checks before '
               'plane fitting. Report paired changes on fresh draws separately. Residual rounding '
               'and original missingness remain. Only depth noise is controlled. The input frames '
               'may differ in tool pose, grasp and shading. No action or qualification.')


def seed(slot,index):
    i = list(SLOTS).index(slot)
    check(type(index) is int and 0<=index<2+REPEATS,'invalid draw')
    return [4241188+i,4241192+i][index] if index<2 else BLOCK+REPEATS*i+index-2


def noise(value):
    seq = np.random.SeedSequence([value,1],spawn_key=(1,0))
    return np.random.default_rng(seq).standard_normal(SHAPE,dtype=np.float32)*np.float32(.0005)


def render(z,original,target):
    check(z.shape==SHAPE and z.dtype==np.float32 and np.isfinite(z).all() and z.min()>=0.
          and z.max()<.30,'bad retained input')
    keep = z>0.
    raw = z-noise(original)
    check(np.all((raw[keep]>0.)&(raw[keep]<.30)),'invalid retained range')
    out = raw+noise(target)
    out[~keep|(out<=0.)|(out>=.30)] = 0.
    if original==target:
        check(z.tobytes()==out.tobytes(),'failed original round trip')
    return out


def frame(key):
    folder,files,d = base.history(key)
    name,slot = key.split('/')
    index = (OLD,NEW).index(name)
    check(d['seed']==seed(slot,index) and d['pair']['frames']['wide']['noise']==[1,0]
          and d['observations']['arrival']['steps']==144,'different source draw')
    image,digest = base.optical.image(folder,files,d,'pair')
    return image,digest,d['seed']


def predict():
    p = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',p)
    rows = {k:[] for k in KEYS}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,base.WORKER) as ask:
        for slot in SLOTS:
            pair = [n+'/'+slot for n in (OLD,NEW)]
            frames = [frame(k) for k in pair]
            for j in range(2+REPEATS):
                target = seed(slot,j)
                images = [(rgb,render(z,orig,target)) for (rgb,z),_,orig in frames]
                for k,image,record in zip(pair,images,ask(WINDOW.FOCAL,images),strict=True):
                    rows[k].append(dict(record,seed=target,digest=sensor.optics.fingerprint(image)))
    check(p==plan(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,values,baseline):
    name,slot = key.split('/')
    (rgb,z),digest,original = frame(key)
    previous = baseline[key]
    check(len(values)==2+REPEATS and previous['digest']==digest,'wrong picture')
    out = []
    for i,v in enumerate(values):
        target = seed(slot,i)
        check(v['seed']==target and v['digest']==sensor.optics.fingerprint((rgb,render(z,original,target))),
              'wrong depth draw')
        if original==target:
            check(all(previous[x]==v[x] for x in ('stations','origin','digest','uncut','reason')),
                  'different native reference')
        missing = base.explain(v['stations'])
        failures = set(tag for j,lst in missing.items() if int(j)<3 for tag in lst)
        out.append(dict(seed=target,digest=v['digest'],origin=v['origin'],uncut=v['uncut'],
                        first_three=not failures,loss=sorted(failures)))
    return out


def summarize(rows):
    check(list(rows)==KEYS,'missing group')
    matched = {}
    for slot in SLOTS:
        a,b = [rows[n+'/'+slot] for n in (OLD,NEW)]
        for side in (a,b):
            check([v['seed'] for v in side]==[seed(slot,j) for j in range(2+REPEATS)]
                  and len({v['digest'] for v in side})==2+REPEATS and
                  all(type(v['uncut']) is bool and v['first_three']==(not v['loss'])
                      and (not v['uncut'] or v['first_three']) for v in side),'changed paired draws')
        def describe(values):
            return dict(historical=[v['uncut'] for v in values[:2]],
                        intact=sum(v['uncut'] for v in values[2:]),
                        first_three=sum(v['first_three'] for v in values[2:]),
                        visibility=sum('visibility' in v['loss'] for v in values[2:]),
                        cycle=sum('cycle' in v['loss'] for v in values[2:]))
        paired = [(x['uncut'],y['uncut']) for x,y in zip(a[2:],b[2:],strict=True)]
        matched[slot] = dict(original=describe(a),candidate=describe(b),
            old_only=paired.count((True,False)),new_only=paired.count((False,True)),
            both=paired.count((True,True)),neither=paired.count((False,False)))
    result = {k:sum(v[k] for v in matched.values()) for k in ('old_only','new_only','both','neither')}
    return dict(images=len(rows),fresh_pairs=4*REPEATS,draws_per_image=2+REPEATS,by_band=matched,
                paired=result,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed paired runs')
    prior = read(SOURCE/'scores.json')
    rows = {k:grade(k,r,prior) for k,r in read(OUT/'predictions.json').items()}
    summary = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print(summary['paired'],'seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected seal')
        score(sys.argv[2])
