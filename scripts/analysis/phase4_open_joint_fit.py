"""Fit one shared curve on pooled optical sections with complete joint height coverage."""
from pathlib import Path

import numpy as np

import phase4_open_pool_fit as source
from phase4_open_pool_fit import HOME,DATA,ROOT,sha,read,emit,check,TRAIN,TEST,prior,eye,window,reference,image

ID = 'phase4_open_joint_v1'
OUT = DATA/ID/'calibration'
FIRST = '8c69ada9d23adb3254ccd33f2d9f46ef8bf27f37f1eb5c04443d1c2e662d6788'
LEVELS = prior.LEVELS


def inventory():
    plan = source.inventory()
    path = source.OUT/'start.json'
    check(sha(path)==FIRST and read(path)==plan and not (source.OUT/'profile.json').exists(),
          'missing interrupted calibration')
    plan['sources'][Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    return dict(plan,id=ID,interrupted=FIRST,
        design='The first training shutter alone did not reach -4.3 mm. Keep all twelve. '
               'Use one least-squares system on all 1428 native sections in camera-relative mm. '
               'Retain the 23 heights, original three perspective iterations, finite positive '
               'support on every row, full rank and ordered edges. Require observed coverage '
               'of the full range in the pooled data and direct support by at least eleven '
               'distinct images at every height. Reproduce the original single calibration '
               'before fitting. No test images, pose or absolute marker in the output. '
               'Same split. No motion, new families or qualification.')


def joint(rows,points):
    check(rows.shape==(12,119,5) and points.shape==(12,3) and np.isfinite(rows).all()
          and np.isfinite(points).all() and (rows[:,:,4]>0).all(),'missing section')
    left,right,y,z,_ = rows.reshape(-1,5).T
    tip = np.repeat(points,119,axis=0)
    slope = (719.5-y)/eye.blade.FOCAL
    x = (959.5-np.array([left,right]))*z/eye.blade.FOCAL-tip[:,0]
    data = np.column_stack([slope*z-tip[:,1],x.T,z-tip[:,2]])
    height = data[:,0]
    span = height.reshape(12,119)
    covered = ((span.min(axis=1)[:,None]<=LEVELS) & (span.max(axis=1)[:,None]>=LEVELS)).sum(axis=0)
    check(covered.min()>=11,'joint height coverage')
    for _ in range(3):
        basis = np.maximum(1.-np.abs(height[:,None]-LEVELS)/.2,0.)
        check(np.all(basis.sum(axis=1)>0),'outside observed support')
        basis /= basis.sum(axis=1,keepdims=True)
        model,_,rank,_ = np.linalg.lstsq(basis,data[:,1:],rcond=None)
        check(rank==len(LEVELS) and np.isfinite(model).all(),'incomplete fit')
        height = data[:,0]+((basis@model)[:,2]-data[:,3])*slope
    check(np.max(abs(model))<12. and np.all(model[:,0]>model[:,1]),'invalid instrument profile')
    return np.column_stack([LEVELS,model]).tolist(),covered.tolist(),span.min(axis=1).tolist()


def calibrate():
    plan = inventory()
    OUT.mkdir(parents=True,exist_ok=False)
    emit(OUT/'start.json',plan)
    sections,points = [],[]
    for key,pin in plan['frames'].items():
        if key.split('/')[0] not in TRAIN:
            continue
        views = tuple(window.Window(a) for a in image(key,pin))
        rows = eye.blade.sections(*views,eye.blade.datum(*views,36))
        point = reference(key,pin)
        if key=='phase4_first_open_v1/probe_1_0/open':
            file = HOME/prior.ID/'calibration/profile.json'
            check(np.allclose(prior.fit(rows,point),read(file),rtol=0.,atol=1.e-9),'original calibration')
        sections.append(rows)
        points.append(point)
    pooled,counts,lower = joint(np.asarray(sections),np.asarray(points))
    check(inventory()==plan,'changed calibration')
    emit(OUT/'profile.json',pooled)
    emit(OUT/'summary.json',dict(start=sha(OUT/'start.json'),profile=sha(OUT/'profile.json'),n=len(points),
        levels=23,rows=119*len(points),coverage=counts,lower_mm=lower,authority=False,qualification=False))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    calibrate()
