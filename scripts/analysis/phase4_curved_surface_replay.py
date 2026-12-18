"""Fit one optical bias on V6 only, then rerun all predeclared geometrical counterexamples."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_current_surface_replay as previous
import phase4_curved_surface as local
from phase4_current_surface_replay import (ROOT,HOME,DATA,SLOTS,first,read,sha,emit,check,replay,
        STUDIES,KEYS,load_slot,predict_one,grade,summarize)

ID = 'phase4_current_surface_v2'
OUT = DATA/ID
TRAINING = 'phase4_visual_chain_v6'
TRAIN_PIN = 'eaf880703ac1b99ac7f2beff725b3fca03c22c8c5d5894c97a655fad1eae801a'
CONTROL = HOME/previous.ID
PIN = 'f3d485e2a932215a2a3e8123dd6faf922bb3733853460cb43f1bbc17bd9f0b1a'


def registration():
    old = read(CONTROL/'summary.json')
    plan = previous.registration()
    check(sha(HOME/TRAINING/'lock.json')==TRAIN_PIN and TRAINING not in STUDIES
          and sha(CONTROL/'summary.json')==PIN and not old['passed']
          and old['scores']==sha(CONTROL/'scores.json') and old['lock']==sha(CONTROL/'lock.json')
          and read(CONTROL/'start.json')==plan,'different baseline')
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in
          (Path(__file__),Path(local.__file__),CONTROL/'summary.json')})
    return dict(plan,id=ID,training=TRAINING,training_lock=TRAIN_PIN,control=PIN,
        design=plan['design']+' Replace the plane by longitudinal quadratic inverse depth including '
               'the full visible back span. Fix one global signed axial offset, mean over both '
               'fourth approach frames on every V6 slot. No per-mount fit, no adaptation to the '
               'evaluation data. Preserve the original silhouette, calibration, uncertainty '
               'propagation and every negative example. All data are retired development samples.')


def training():
    values = {}
    constants = first.archive.constants()
    for slot in SLOTS:
        folder,files,d,station = load_slot(TRAINING,slot)
        R,t = np.array(station['cam_R']),np.array(station['cam_t'])
        check(d['fourth']['accepted'] and d['fourth']['verdict']['closures']==3
              and sha(folder/'support.npz')==files[slot+'/support.npz'],'unknown calibration state')
        shots = []
        for key in KEYS[:2]:
            with patch.dict(replay.old.host.packet.VIEWS,work=local.window.VIEW):
                arrays = replay.old.frame(folder,key,files[slot+'/'+key+'.npz'])
            for arr in arrays:
                arr.flags.writeable = False
            digest = replay.old.optics.fingerprint(arrays)
            check(d[key]['consumed'] and digest==d[key]['digest'],'unbound calibration')
            measured = local.observe(arrays,constants,0.)
            shots.append((key,digest,R@measured['front_m']+t))
        with np.load(folder/'support.npz',allow_pickle=False) as z:
            xyz,v = z['nodes'],z['v']
        for key,digest,point in shots:
            mid = xyz[d[key]['steps']-1,7,11:13].mean(0)
            values[slot+'/'+key] = dict(digest=digest,error_mm=float(1000*((point-mid)@v)))
    check(len(set(x['digest'] for x in values.values()))==8,'incomplete calibration set')
    bias = float(np.mean([x['error_mm'] for x in values.values()]))
    check(abs(bias)<=.15,'not a small optical offset')
    return dict(bias_mm=bias,examples=values)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    fit = training()
    emit(OUT/'fit.json',fit)
    model,constants = first.reach.constants()[0],first.archive.constants()
    with patch.object(previous.optical,'observe',partial(local.observe,bias=fit['bias_mm'])):
        cases = {s+'/'+k:predict_one(s,k,model,constants) for s in STUDIES for k in SLOTS}
    check(plan==registration(),'changed comparison')
    emit(OUT/'predictions.json',dict(fit=sha(OUT/'fit.json'),cases=cases))
    emit(OUT/'lock.json',replay.lock(OUT))
    print('fit',fit['bias_mm'],'seal',sha(OUT/'lock.json'),flush=True)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==replay.lock(OUT)
          and read(OUT/'start.json')==registration(),'changed predictions')
    item = read(OUT/'predictions.json')
    fit = read(OUT/'fit.json')
    check(item['fit']==sha(OUT/'fit.json') and training()==fit,'different calibration')
    used = {x['digest'] for x in fit['examples'].values()}
    check(not used.intersection(x['digest'] for case in item['cases'].values()
          for x in case.get('shots',[])),'repeated calibration input')
    path = DATA/'phase4_diagnostic_isolated_v1/transfer.json'
    check(sha(path)==registration()['comparison'],'changed comparison')
    control = read(path)['cases']
    model = first.reach.constants()[0]
    rows = {key:grade(*key.split('/'),v,model,control[key]) for key,v in item['cases'].items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
