"""Signed lateral image deformation at fixed depths. A stress test, never a physical outcome."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_hold_self_flow as prior
from phase4_hold_self_flow import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,lock,base,source,
                                   io,CHOICE,SHAPE,WORKER,METHODS,span,physical)
import phase4_hold_alignment_worker as field

ID = 'phase4_hold_scale_challenge_v1'
OUT = DATA/ID
PIN = '17c2a13111ed53da0b271459fc071ece5b1469391f12d87a2fb18a11da8456eb'
KEYS = [name+'/'+slot for name in (prior.V16,'phase4_relax_probe_v6') for slot in SLOTS]
SCALES = (-15,-10,-5,-2,2,5,10,15)


def plan():
    p = HOME/prior.ID
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN and s['lock']==sha(p/'lock.json') and s['scores']==sha(p/'scores.json')
          and read(p/'start.json')==prior.plan() and read(p/'lock.json')['start']==sha(p/'start.json')
          and s['paired']['lost']==0,'different baseline')
    return dict(id=ID,parent=PIN,source=sha(Path(__file__)),geometry=sha(Path(field.__file__)),
        keys=KEYS,percent=list(SCALES),design='Synthetic lateral scaling of both RGB and depth about the '
        'calibrated principal point, keeping axial depths. Interpolate colour linearly, depth by nearest '
        'ray, no extrapolation. All four original arrivals of both setups. Derive expected width from '
        'the scaled anchor rays independently of the output. Separate abstention, correct direction, '
        'false normal and wrong direction. No simulated physics, motor command, release or qualification.')


def stretch(image,percent):
    rgb,z = image
    check(percent in SCALES and rgb.shape==(*SHAPE,3) and z.shape==SHAPE,'unexpected transform')
    cx = field.intrinsics(CHOICE)[2]
    x = cx+(np.arange(SHAPE[1])-cx)/(1.+percent/100.)
    inside = (x>=0.)&(x<=SHAPE[1]-1)
    lo = np.floor(x[inside]).astype(int)
    hi = np.minimum(lo+1,SHAPE[1]-1)
    a = (x[inside]-lo)[None,:,None]
    out,depth = np.zeros_like(rgb),np.zeros_like(z)
    out[:,inside] = np.rint((1-a)*rgb[:,lo]+a*rgb[:,hi]).astype(np.uint8)
    depth[:,inside] = z[:,np.rint(x[inside]).astype(int)]
    return out,depth


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    raw = {}
    with patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=source.transmit),io.channel(
            source.sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for key in KEYS:
            p,files,d = base.history(key)
            event,f,_ = prior.events(d)['arrival']
            ref = prior.frame(p,files,'arrival',f)
            check(source.sensor.optics.fingerprint(ref)==event['ids'][0],'wrong reference')
            row = raw[key] = {}
            for pct in SCALES:
                image = stretch(ref,pct)
                result = prior.compare(ask,(ref,image))
                check(result['native']['facts']==event['reply']['facts'],'different anchor')
                row[str(pct)] = dict(result,digest=source.sensor.optics.fingerprint(image))
    check(spec==plan(),'changed inputs')
    emit(OUT/'predictions.json',raw)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def expected(anchor,pct):
    xyz = np.asarray(anchor['facts']['xyz'],float)
    check(xyz.shape==(4,4,3) and np.isfinite(xyz).all() and pct in SCALES,'invalid anchor')
    good = (xyz[:,0,2]>0.)&(xyz[:,2,2]>0.)
    delta = xyz[good,0]-xyz[good,2]
    check(len(delta)>=3,'unsupported source')
    err = 1000.*(np.linalg.norm(delta,axis=1)-np.linalg.norm(delta*[1.+pct/100.,1.,1.],axis=1))
    value = float(np.median(err))
    label = physical.action(value,float(np.median(abs(err-value))))
    check(label==('would_pull' if pct<0 else 'overstretch_veto'),'not an out-of-band control')
    return value,label


def grade(raw):
    check(list(raw)==KEYS,'missing panel')
    rows = {}
    for key,group in raw.items():
        check(list(group)==list(map(str,SCALES)) and len({v['digest'] for v in group.values()})==len(SCALES),
              'omitted or repeated sample')
        row = rows[key] = {}
        for tag,r in group.items():
            prior.verify(r)
            value,label = expected(r['native'],int(tag))
            scores = row[tag] = dict(expected=label,mm=value)
            for method in METHODS:
                observed = r[method]['current']
                m = observed['measurement']
                check(m==span(r[method],observed),'unreproduced width')
                action = m['action']
                outcome = ('abstain' if action in ('missing','dispersion') else 'correct' if action==label
                           else 'false_normal' if action=='in_band' else 'wrong_direction')
                scores[method] = dict(label=action,mm=m['e_out_mm'],outcome=outcome)
    return rows


def summarize(rows):
    check(list(rows)==KEYS and all(list(group)==list(map(str,SCALES)) for group in rows.values()),
          'changed sample')
    def count(items):
        return {k:dict(Counter(r[k]['outcome'] for r in items)) for k in METHODS}
    total = count([v for row in rows.values() for v in row.values()])
    return dict(total=total,by_percent={str(t):count([row[str(t)] for row in rows.values()]) for t in SCALES},
                n=len(KEYS)*len(SCALES),physical=False,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed comparison')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['total'],'seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
