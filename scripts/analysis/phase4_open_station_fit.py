"""Fit a second orientation profile on a single known preparation. No transfer shots in fitting."""
from pathlib import Path
import sys

import numpy as np

import phase4_open_rotation_replay as previous
from phase4_open_rotation_replay import ROOT,HOME,DATA,check,read,emit,sha,window,eye

ID = 'phase4_open_station_v1'
OUT = DATA/ID/'calibration'
PRIOR = HOME/previous.ID
TRAIN = 'held_probe_1_0'
LEVELS = np.linspace(-4.3,.1,23)
PIN = '94183e2b9868a45676926ecc613639fff5a3649f2144a560a76218a6e354ac75'


def plan():
    source = previous.plan()
    report = read(PRIOR/'summary.json')
    check(sha(PRIOR/'summary.json')==PIN and report['within']==0 and report['unchanged']==32
          and not report['passed'] and report['lock']==sha(PRIOR/'lock.json')
          and report['scores']==sha(PRIOR/'scores.json') and read(PRIOR/'start.json')==source
          and read(PRIOR/'lock.json')['start']==sha(PRIOR/'start.json')
          and read(PRIOR/'lock.json')['predictions']==sha(previous.OUT/'predictions.json'),
          'wrong orientation transfer evidence')
    files = [PRIOR/(n+'.json') for n in ('summary','lock','start','scores')]
    check(all(sha(f)==sha(previous.OUT/f.name) for f in files),'changed evidence')
    sources = source['sources']
    files.append(Path(__file__))
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    return dict(id=ID,slot=TRAIN,sources=sources,levels_mm=LEVELS.tolist(),
                protocol='Single-frame instrument calibration on the known 0.1 mm fixture only. '
                'Of the four observed stationary images its placement differs most from the other three. '
                'All were previously inspected. Fit relative optical contours in camera mm using that '
                'one training TCP sidecar, all 119 native rows, 23 levels at 0.2 mm pitch within '
                'the measured span. Iterate the same perspective adjustment three times, fixed '
                'in advance. Do not retain pose, pixels or target in the profile. Require finite, '
                'ordered curves and full rank. No evaluation or change to previous models.')


def fit(rows,point):
    left,right,y,z,_ = rows.T
    slope = (719.5-y)/eye.blade.FOCAL
    x = (959.5-np.array([left,right]))*z/eye.blade.FOCAL-point[0]
    data = np.column_stack([slope*z-point[1],x.T,z-point[2]])
    height = data[:,0]
    check(rows.shape==(119,5) and np.isfinite(rows).all() and height.min()<=LEVELS[0]
          and height.max()>=LEVELS[-1],'uncovered heights')
    for _ in range(3):
        basis = np.maximum(1.-np.abs(height[:,None]-LEVELS)/.2,0.)
        check(np.all(basis.sum(axis=1)>0),'height outside calibration')
        basis /= basis.sum(axis=1,keepdims=True)
        model,_,rank,_ = np.linalg.lstsq(basis,data[:,1:],rcond=None)
        check(rank==len(LEVELS) and np.isfinite(model).all(),'missing profile support')
        height = data[:,0]+((basis@model)[:,2]-data[:,3])*slope
    check(np.max(abs(model))<12. and np.all(model[:,0]>model[:,1]),'invalid instrument profile')
    return np.column_stack([LEVELS,model]).tolist()


def calibrate():
    protocol = plan()
    OUT.mkdir(exist_ok=False,parents=True)
    emit(OUT/'start.json',protocol)
    arrays,pin = previous.load(TRAIN,'open')
    for a in arrays:
        a.flags.writeable = False
    jaw,tcp = previous.truth(TRAIN,'open',pin)
    check(jaw=='open','closed calibration')
    views = tuple(window.Window(a) for a in arrays)
    rows = eye.blade.sections(*views,eye.blade.datum(*views,36))
    profile = fit(rows,1000.*tcp)
    check(plan()==protocol,'changed calibration inputs')
    emit(OUT/'profile.json',profile)
    emit(OUT/'summary.json',dict(training=TRAIN,stamp_sha256=pin,rows=len(rows),levels=len(profile),
                                  start=sha(OUT/'start.json'),profile=sha(OUT/'profile.json'),
                                  qualification=False,authority=False))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    calibrate()
