"""Read the existing direction support as a metric wall plane, retaining every normal veto."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_third_face as face
from phase4_third_face import (ROOT,HOME,DATA,SHIFTS,KEYS,first,previous,check,read,emit,sha,lock,
                               cue,chain,STUDIES,SLOTS)
from phase4_third_metal import sensor

ID = 'phase4_third_wall_v1'
OUT = DATA/ID
PIN = '531b7f46800b9a47af0af9eb53fbbb4da1703d36d2a1c7d85e821aebff7e49de'
MODES = ('plane','spread')


def plan():
    root = HOME/face.ID
    check(sha(root/'summary.json')==PIN and read(root/'start.json')==face.plan()
          and read(root/'summary.json')['scores']==sha(root/'scores.json'),'wrong surface comparison')
    files = [Path(__file__),root/'summary.json',root/'scores.json',Path(sensor.__file__)]
    return dict(id=ID,trials=STUDIES,slots=SLOTS,parent=PIN,shifts=list(SHIFTS),modes=list(MODES),
        sources={**face.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        design='Replace the failed auxiliary face extrapolation in the retrospective third '
               'comparison with the actually measured wall projection already used to establish '
               'direction. Use no fitted point correction for this new axial plane. Preserve '
               'calibrated distal metal, original raw clearance, existing wall estimate as a veto, '
               'both shots, travel and orientation. Auxiliary test at the mean and additionally at '
               'both ends of one within-frame standard error of the mean projected depth. Pixel '
               'correlations and model bias may invalidate its statistical interpretation. '
               'No selection or averaging between exposures. Require lower pooled absolute gap '
               'error, full support, no lost raw passes, an exact gain and zero accepted invalid '
               'starts in the same paired set. No control authority, movement or qualification.')


def spread(observed,axis):
    check(observed.ndim==2 and observed.shape[1]==3 and len(observed)>=24 and
          np.isfinite(observed).all() and axis.shape==(3,) and abs(np.linalg.norm(axis)-1.)<1.e-6,
          'bad wall samples')
    projections = 1000.*(observed@axis)
    scatter = float(np.std(projections,ddof=1))
    check(0.<scatter<1.2,'missing depth variation')
    return dict(samples=len(projections),scatter_mm=scatter,sigma_mm=scatter/np.sqrt(float(len(observed))))


def planes(name,slot,model,constants):
    project,measure = sensor.project,sensor.measure
    readings = []
    def observed(packet,calibration):
        record = {}
        readings.append(record)
        def trace(ray,axis,xyz):
            point = project(ray,axis,xyz)
            check(not record,'multiple planes')
            record.update(spread(xyz,axis),point=point,axis=axis)
            return point
        with patch.object(sensor,'project',trace):
            result = measure(packet,calibration)
        check(result['rays']==record['samples'],'different support')
        record['verified'] = True
        return result
    with patch.object(sensor,'measure',observed):
        entry = previous.inputs(name,slot,model,constants)
    if not entry:
        return None
    d,station,shots = entry
    check(len(readings)==4,'changed sequence')
    out = {}
    for k,r in zip(KEYS[2:],readings[2:],strict=True):
        shot = shots[k]
        if not r.get('verified'):
            out[shot['digest']] = dict(error='unreadable plane')
            continue
        chart = d['cycles']['2']['images'][k]['result']['chart']
        v = r['axis']
        raw = np.add(chart['front_m'],chart['correction_m'])
        tip = np.array(chart['tip_m'])
        check(np.allclose(v,chart['v'],rtol=0.,atol=1.e-8) and
              np.allclose(tip,shot['evidence']['tip'],rtol=0.,atol=1.e-10),'different tool')
        # The shift of half the sheet thickness along u cross v has zero projection on v.
        delta = float(1000.*((r['point']-raw)@v))
        if abs(delta)>.4:
            out[shot['digest']] = dict(error='inconsistent wall')
            continue
        out[shot['digest']] = dict(delta_mm=delta,sigma_mm=float(r['sigma_mm']),samples=r['samples'],
                                   raw_mm=float(1000.*((raw-tip)@v)))
    return d,station,shots,out


def predict_one(key,history,model,limits,constants):
    entry = planes(*key.split('/'),model,constants)
    check(bool(entry)==bool(history),'missing position')
    if not entry:
        return {}
    d,station,shots,wall = entry
    check(history['shots']==shots,'changed optical cues')
    index = {v['digest']:v for v in shots.values()}
    base = chain.path.pair
    def test(t,sign):
        def pair(*args):
            views = base(*args)
            for o in views:
                if o['digest'] not in wall:
                    continue
                item = wall[o['digest']]
                check('delta_mm' in item,'missing wall')
                delta = item['delta_mm']+sign*item['sigma_mm']
                check(abs(delta)<=.4,'unsupported wall')
                o['front'] = o['front']+.001*delta*o['v']
            return views
        with patch.object(chain.path,'pair',pair):
            result = previous.attempt(d,station,index,model,limits,'distal',t['shift'])
        check(not result['ok'] or result['end']==t['decisions']['distal']['end'],'changed end')
        return result['ok']
    verdicts = []
    for t in history['tests']:
        centre = t['decisions']['distal']['ok'] and test(t,0)
        wider = centre and test(t,-1) and test(t,1)
        verdicts.append(dict(shift=t['shift'],plane=centre,spread=wider))
    return dict(wall=wall,tests=verdicts)


def predict():
    info = plan()
    check(read(previous.OUT/'lock.json')==lock(previous.OUT)
          and sha(previous.OUT/'lock.json')==read(face.SOURCE/'summary.json')['lock'],'different optical lock')
    data = read(previous.OUT/'predictions.json')
    model,limits,_ = first.reach.constants()
    constants = first.archive.constants()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    rows = {k:predict_one(k,v,model,limits,constants) for k,v in data.items()}
    check(plan()==info,'changed setup')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    history = read(face.SOURCE/'scores.json')
    check(list(rows)==list(history),'missing trajectory')
    stats = {m:dict(accepted=0,gained=0,lost=0,wrong_gains=0,false_accepts=0) for m in MODES}
    groups = {s:[] for s in SLOTS}
    invalid = views = 0
    for key,r in rows.items():
        prior = history[key]
        check(bool(r)==bool(prior),'different coverage')
        if not r:
            continue
        check(list(r['wall'])==[v['digest'] for v in prior['shots'].values()],'different shutter')
        complete = True
        for shot in prior['shots'].values():
            views += 1
            m = r['wall'][shot['digest']]
            if 'error' in m:
                complete = False
                continue
            check(abs(m['raw_mm']-shot['raw_gap_mm'])<1.e-6 and abs(m['delta_mm'])<=.4
                  and m['samples']>=24 and m['sigma_mm']>0.,'invalid observation')
            raw = m['raw_mm']-shot['actual_gap_mm']
            wall = raw+cue.METAL_MM
            groups[key.split('/')[1]].append([raw,wall,wall+m['delta_mm'],m['sigma_mm']])
        for x,t,p in zip(SHIFTS,r['tests'],prior['tests'],strict=True):
            check(t['shift']==p['shift']==x and (not t['spread'] or t['plane']) and
                  (not t['plane'] or (complete and p['decisions']['distal']['ok'])),'lost veto')
            invalid += int(not p['valid'])
            for name,s in stats.items():
                ok,raw = t[name],p['decisions']['raw']['ok']
                s['false_accepts'] += int(ok and not p['valid'])
                if not x:
                    s['accepted'] += int(ok)
                    s['gained'] += int(ok and not raw)
                    s['lost'] += int(raw and not ok)
                    s['wrong_gains'] += int(ok and not raw and not prior['preview']['ok'])
    def metrics(rows):
        if not rows:
            return dict(n=0)
        a = np.asarray(rows)
        return dict(n=len(rows),mae_mm=np.abs(a[:,:3]).mean(axis=0).tolist(),
                    sigma_mm=float(a[:,3].mean()),inside=int((abs(a[:,2])<=a[:,3]).sum()))
    all_views = metrics([v for group in groups.values() for v in group])
    for s in stats.values():
        s['eligible'] = bool(invalid and all_views['n']==views and all_views['mae_mm'][2]<all_views['mae_mm'][0]
                             and s['gained'] and not (s['wrong_gains'] or s['false_accepts'] or s['lost']))
    return dict(slots=len(rows),views=views,invalid=invalid,methods=stats,all_views=all_views,
                labels=['raw','calibrated','plane'],by_mount={s:metrics(g) for s,g in groups.items()},
                new_cuts=0,qualification=False,authority=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed predictions')
    rows = read(OUT/'predictions.json')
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
