"""Attribute bias of actual fifth wide certificates. Structural evidence only after the optical seal."""
from pathlib import Path
import sys

import numpy as np

import phase4_terminal_fields as fields
from phase4_terminal_fields import (ROOT,HOME,DATA,SLOTS,TRIALS,read,sha,check,emit,lock,load_slot)

ID = 'phase4_terminal_projection_error_v1'
OUT = DATA/ID
SOURCE = HOME/fields.ID
PIN = '0751e3d27dbe2a9feb3f235c0f69436ce0e5b5988a74d2424acd51fd564ea850'
MODES = ('local','span','normal')
PARTS = ('front','shape','stations','perspective','total')


def plan():
    info = read(SOURCE/'summary.json')
    check(sha(SOURCE/'summary.json')==PIN and info['scores']==sha(SOURCE/'scores.json')
          and info['lock']==sha(SOURCE/'lock.json') and read(SOURCE/'start.json')==fields.plan()
          and not info['eligible'],'different optical comparison')
    paths = [Path(__file__),Path(fields.__file__),ROOT/'scripts/analysis/phase4_wide_bias.py',
             ROOT/'scripts/learn/s2u3b1_slit_reader_v5_1.py',ROOT/'scripts/vision/phase4_bank_frontier.py',
             *(SOURCE/(n+'.json') for n in ('summary','start','scores','lock'))]
    for name in TRIALS:
        p = HOME/name
        r = read(p/'resume/summary.json')
        check(sha(p/'lock.json')==r['physical'] and sha(p/'resume/scores.json')==r['scores'],
              'unbound trajectory')
        paths.extend([p/'lock.json',p/'resume/summary.json',p/'resume/scores.json'])
    return dict(id=ID,parent=PIN,trials=TRIALS,slots=SLOTS,modes=list(MODES),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Post hoc attribution, following recurrent disagreement in the narrow guide. Use all '
               'actual V2-V13 fifth wide certificates in the locked field comparison. No V14/V15 '
               'estimation, tuning, new captures or replacement decisions. Freeze original local '
               '8/10 station coordinates, frontier, all-supported fitted axis and independent fixed '
               'edge normal. Use the same two measured stations and compare signed planar projections. '
               'After sealing, reproject row 9 lip and flanking stations at the exact shutter time. '
               'Decompose wide error into observed front vs projected lip, physical departure of lip '
               'from station midpoint, station error and residual of original perspective correction. '
               'Use the original local station axis for all additive terms. Compare planar axes only '
               'within the measured bracket, stratified by mount. No intervals transferred to new '
               'estimates. Only exact terminal images, no inference on partial-cut detection.')


def axes(points,angle):
    xy = np.array([[np.nan,np.nan] if p is None else p for p in points],dtype=float)
    check(xy.shape==(6,2) and np.isfinite(angle),'invalid station inputs')
    keep = np.isfinite(xy).all(axis=1)
    check(keep[0] and keep[-2:].all() and keep.sum()>=3,'missing station')
    times = np.flatnonzero(keep)
    span = (times-times.mean())@xy[keep]
    d = xy[-1]-xy[-2]
    normal = np.array([-np.sin(angle),np.cos(angle)])
    check(d@d>.25 and span@d>0. and normal@d>0.,'inverted projection')
    return xy[-2:].mean(axis=0),{k:2.*v/(v@d) for k,v in zip(MODES,(d,span,normal),strict=True)}


def planar(item):
    mid,bases = axes(item['stations'],item['angle'])
    ray = np.asarray(item['front'])
    return {k:float(9.+(ray-mid)@v) for k,v in bases.items()}


def predict():
    info = plan()
    check(lock(fields.OUT)==read(SOURCE/'lock.json'),'missing prior optical seal')
    optical = read(fields.OUT/'predictions.json')
    rows = {}
    for name in TRIALS:
        for slot in SLOTS:
            key = name+'/'+slot
            if key not in optical:
                rows[key] = {}
                continue
            rec = optical[key]
            raw = rec['raw']['after'][fields.REFERENCE]
            front = raw['front']
            check(raw['event']['setting']==[.85,.2] and raw['results']['fixed_face']['status']=='TARGET_CERT',
                  'changed reference')
            item = dict(front=front['rays']['fixed_face'],angle=front['angle'],stations=raw['stations'],
                        digest=rec['digest'][1],mm=raw['results']['fixed_face']['mm'])
            rows[key] = dict(item,planar=planar(item))
    check(lock(fields.OUT)==read(SOURCE/'lock.json') and sum(map(bool,rows.values()))==22,'changed population')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def split(item,lip,stations):
    mid,bases = axes(item['stations'],item['angle'])
    v = bases['local']
    known = np.asarray(stations)
    actual = known.mean(axis=0)
    measured = np.array(item['stations'][-2:])
    front = np.asarray(item['front'])
    a,b = (known-measured)@v
    parts = dict(front=float((front-lip)@v),shape=float((lip-actual)@v),
                 stations=float((actual-mid)@v),perspective=item['mm']-item['planar']['local'],
                 total=item['mm']-9.)
    check(abs(sum(parts[k] for k in PARTS[:-1])-parts['total'])<1.e-9 and
          abs((a+b)/2.-parts['stations'])<1.e-9,'nonadditive projection')
    return dict(parts,near=float(a),far=float(b))


def assess(key,item):
    name,slot = key.split('/')
    result = read(HOME/name/'resume/scores.json')[slot]
    check(bool(item)==('fifth' in result['visits']),'unreported terminal visit')
    if not item:
        return {}
    folder,files,d,_ = load_slot(name,slot)
    review = d['fifth']
    w = review['wide']
    check(all(sha(folder/k)==files[slot+'/'+k] for k in ('support.npz','result.json'))
          and item['digest']==review['wide_hash'] and item['mm']==w['s_hat_mm']
          and item['front']==w['distal']['front']['rays']['fixed_face']
          and w['R']==review['cam_R'] and w['t']==review['cam_t']
          and result['damage']['lost']==18 and not result['damage']['off_centre']
          and result['damage']['events'][-1]['exact'],'misbound optical evidence')
    samples = read(folder/'result.json')['monitor']
    matches = [i for i,x in enumerate(samples) if abs(x['time_s']-review['stamp'])<1.e-7]
    check(len(matches)==1 and samples[matches[0]]['closures']==4,'missing shutter instant')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        nodes = z['nodes']
    check(len(nodes)==len(samples),'changed history')
    xyz = (nodes[matches[0]]-np.asarray(w['t']))@np.asarray(w['R'])
    check((xyz[:,:,2]>0.).all() and abs(w['focal']-640./np.tan(np.deg2rad(35.)))<1.e-7,
          'wrong projection')
    uv = 255.5-w['focal']*xyz[:,:,:2]/xyz[:,:,2,None]
    lip = uv[9,11:13].mean(axis=0)
    stations = uv[[8,10]][:,[9,14]].mean(axis=1)
    return dict(item,step=matches[0]+1,lip=lip.tolist(),centres=stations.tolist(),parts=split(item,lip,stations))


def group(data):
    report = {}
    for k in (*PARTS,'near','far'):
        v = np.asarray([row['parts'][k] for row in data])
        report[k] = dict(mean_mm=float(v.mean()),mae_mm=float(np.abs(v).mean()))
    modes = {}
    for k in MODES:
        values = [r['planar'][k] for r in data if 8.<=r['planar'][k]<=10.]
        modes[k] = dict(bracketed=len(values),mae_mm=float(np.mean(np.abs(np.array(values)-9.)))
                        if values else None)
    return dict(n=len(data),parts=report,planar=modes)


def summarize(rows):
    check(list(rows)==[n+'/'+s for n in TRIALS for s in SLOTS],'missing historical slot')
    old = {k:v for k,v in read(SOURCE/'scores.json').items() if not v['archive']}
    active = {k:r for k,r in rows.items() if r}
    check(list(active)==list(old),'different visit set')
    for k,r in active.items():
        check(r['digest']==old[k]['digest'][1] and r['mm']==old[k]['fields'][fields.REFERENCE][0]
              and r['planar']==planar(r) and r['parts']==split(r,np.asarray(r['lip']),r['centres']),
              'changed decomposition')
    return dict(slots=len(rows),visits=len(active),overall=group(list(active.values())),
                mounts=[group([r for k,r in active.items() if k.endswith('/'+slot)]) for slot in SLOTS],
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and read(OUT/'start.json')==plan(),'unsealed optical positions')
    rows = {k:assess(k,v) for k,v in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['visits'],sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected position seal')
        score(sys.argv[2])
