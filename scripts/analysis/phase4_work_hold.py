"""Can the simultaneous WORK frame support the frozen bilateral width monitor?"""
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_post_hold as review
from phase4_post_hold import HOME,ROOT,DATA,read,sha,emit,check,sensor,live,GROUPS,SLOTS,NAMES,MISSING
import phase4_work_window as work

ID = 'phase4_work_hold_v1'
OUT = DATA/ID
BASE = HOME/review.ID
PIN = '132bf6cf4b5418220dbfd8ee3ec60a8c73bf3eac43270cc0dad52a368f4761e9'
SIZE = 512
SIDE = min(work.SHAPE)
SCALE = SIDE/SIZE
FOCUS = work.FOCAL/SCALE


def registration():
    plan = review.registration()
    proof = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==plan
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),
                                             predictions=sha(review.OUT/'predictions.json'))
          and proof==dict(review.summarize(read(BASE/'scores.json')),lock=sha(BASE/'lock.json'),
                          scores=sha(BASE/'scores.json')) and proof['calls']==72
          and proof['reference']['actions']=={'missing':16} and proof['post']['actions']=={'missing':12}
          and SIDE==1088 and work.SHAPE==(1088,1152) and work.FULL==(1440,1920),'different control')
    files = [Path(__file__),Path(work.__file__),Path(review.__file__)]
    for key in ('start','lock','summary','scores'):
        path = BASE/(key+'.json')
        check(sha(path)==sha(review.OUT/path.name),'different review evidence')
        files.append(path)
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(plan,id=ID,review=PIN,focal=FOCUS,scale=SCALE,
        design='After the REVIEW failures, test one fixed, centred, largest square inside every WORK '
               'frame. Use the nearest measured pixel to each ray at fixed pitch. No synthetic color, '
               'depth, mask, filling or label-based aim. Include sampling, hashing and inference. '
               'Require the same gates as the earlier study. Compare the synchronized REVIEW and WORK '
               'measurements against the four material columns only after locking the predictions. '
               'For each site report measured depth minus projected centre depth, count rays at least '
               '3 mm nearer as foreground diagnostics, retain invalid depths separately. Do not use '
               'projection or depth comparisons to select optical inputs. The views and some failures '
               'were previously inspected. No online timing, actuation, qualification or new family.')


def axis(n):
    check(n in work.SHAPE,'wrong sensor extent')
    p = (n-1)*.5+(np.arange(SIZE)-(SIZE-1)*.5)*SCALE
    i = np.rint(p).astype(int)
    check(i[0]>=0 and i[-1]<n and (np.diff(i)>0).all() and (i+i[::-1]==n-1).all()
          and np.max(np.abs(p-i))<=.5,'unsupported pixel')
    return i


def sample(pair):
    rgb,z = pair
    check(rgb.shape==(*work.SHAPE,3) and z.shape==work.SHAPE and rgb.dtype==np.uint8
          and z.dtype==np.float32 and np.isfinite(z).all() and z.min()>=0. and z.max()<.30,'invalid frame')
    index = np.ix_(*(axis(n) for n in work.SHAPE))
    return rgb[index],z[index]


def frame(m,name,post):
    path = m.OUT/name
    lock = read(m.OUT/'lock.json')
    file = 'park.npz' if post else 'arrival.npz'
    check(sha(path/file)==lock[name+'/'+file] and sha(path/'run.json')==lock[name+'/run.json'],
          'unsealed exposure')
    log = read(path/'run.json')
    meta = log['park'] if post else log['observations']['arrival']
    pair = log['second' if post else 'pair']
    check(log['slot']==name and log['registration_sha256']==lock['registration.json']
          and meta['stamp']==pair['stamp']==meta['shutter']['stamp'] and meta['steps']==(249 if post else 144)
          and meta['shutter']['sensor']==pair['sensor'] and meta['consumed'] is True,'unsynchronized WORK')
    with np.load(path/file,allow_pickle=False) as f:
        check(f.files==['rgb','depth','valid'],'unexpected inputs')
        rgb,z,valid = arrays = tuple(f[k] for k in f.files)
    check(np.array_equal(z>0.,valid) and valid.any() and sensor.optics.fingerprint(arrays)==meta['digest'],
          'changed WORK sample')
    pose = sensor.validate_camera(read(HOME/m.ID/'registration.json')['station'])
    return (rgb,z),pose,meta['stamp']


def images(i,j):
    with patch.object(review,'frame',frame):
        return review.images(i,j)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    predictions = {}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,sensor.WORKER) as ask:
        for n,name in enumerate(NAMES):
            record = predictions[name] = {}
            for key,raw in images(*divmod(n,4)).items():
                t0 = perf_counter_ns()
                pair = tuple(map(sample,raw))
                ids = [sensor.optics.fingerprint(p) for p in pair]
                result = ask(FOCUS,pair)
                record[key] = dict(ids=ids,reply=result,ms=(perf_counter_ns()-t0)*1.e-6)
    check(plan==registration(),'changed sources')
    emit(OUT/'predictions.json',predictions)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def projection(nodes,pose,z,focal):
    rotation,centre = pose
    points = (nodes[4:8,[1,9,14,22]]-centre)@rotation
    check(points.shape==(4,4,3) and np.isfinite(points).all() and (points[:,:,2]>0.).all(),'bad points')
    uv = (np.array(z.shape[::-1])-1)*.5-focal*points[:,:,:2]/points[:,:,2,None]
    index = np.rint(uv).astype(int)
    check((index>=0).all() and (index<np.array(z.shape[::-1])).all(),'outside measured image')
    depth = z[index[:,:,1],index[:,:,0]]
    return [[float((d-p[2])*1000.) if d>0. else None for d,p in zip(line,xyz,strict=True)]
            for line,xyz in zip(depth,points,strict=True)]


def one(i,j,records):
    raw = images(i,j)
    sampled = {k:tuple(map(sample,p)) for k,p in raw.items()}
    with patch.object(review,'images',return_value=sampled):
        result = review.one(i,j,records)
    evidence = {}
    for key,post in [('reference',False),('post',True)]:
        if key not in records:
            continue
        nodes = review.support(i,j,post)
        evidence[key] = {}
        for label,fn,focal in [('review',review.frame,review.window.FOCAL),('work',frame,work.FOCAL)]:
            (_,z),pose,stamp = fn(GROUPS[i],SLOTS[j],post)
            if label=='review':
                first = stamp
            check(stamp==first,'noncontemporaneous views')
            evidence[key][label] = projection(nodes,pose,z,focal)
    return dict(optical=result,depth_mm=evidence)


def summarize(rows):
    report = review.summarize({name:r['optical'] for name,r in rows.items()})
    views = {}
    for label in ('review','work'):
        evidence = []
        for item in rows.values():
            keys = [k for k in ('reference','post') if k in item['optical']]
            check(list(item['depth_mm'])==keys,'missing station projection')
            for key in keys:
                values = item['depth_mm'][key][label]
                check(np.shape(values)==(4,4) and all(v is None or np.isfinite(v) for r in values for v in r),
                      'invalid depths')
                evidence.extend(values)
        check(len(evidence)==112,'wrong depth count')
        views[label] = {}
        for index,name in enumerate(('1','9','14','22')):
            values = [row[index] for row in evidence if row[index] is not None]
            views[label][name] = dict(valid=len(values),near=sum(d<=-3. for d in values),
                                      median_mm=float(np.median(values)) if values else None)
    return dict(report,projected=views)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed predictions')
    predictions = read(OUT/'predictions.json')
    check(list(predictions)==NAMES,'incomplete history')
    rows = {name:one(*divmod(n,4),predictions[name]) for n,name in enumerate(NAMES)}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        plan = registration()
        for n in range(len(NAMES)):
            for pair in images(*divmod(n,4)).values():
                list(map(sample,pair))
        print('verified',plan['id'],len(plan['sources']),flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --check, --predict or --score PIN')
        score(sys.argv[2])
