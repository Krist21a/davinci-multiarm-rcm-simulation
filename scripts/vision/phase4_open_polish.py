"""Bounded continuation of a single optical blade fit on the original measured rays."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase4_open_pool_worker as base
from phase4_open_pool_worker import station,work,window,check

FIT = station.fit


def eligible(item):
    reports = item.get('profiles',{})
    r = reports.get('station',{})
    rms = r.get('rms',[])
    return bool(item.get('jaw')=='open' and not item.get('observed') and item.get('failed_at')=='blade'
        and set(reports)=={'original','station'} and not any(v['valid'] for v in reports.values())
        and len(r.get('updates_mm',[]))==6 and len(rms)==3 and np.isfinite(rms).all()
        and max(rms[:2])<.60 and rms[2]<.22)


def refine(profile,sections,rough,report,project,previous):
    """Duplicate six failed iterations exactly. Continue only on strict convergence evidence."""
    tip = np.asarray(rough,dtype=float)*1000.
    check(tip.shape==(3,) and np.isfinite(tip).all() and sections.shape==(station.blade.ROWS,5))
    origin = tip.copy()
    rows = sections[station.blade.FIT]
    check(np.isfinite(rows).all() and (rows[:,4]>0).all())
    ys,obs = rows[:,2],rows[:,[0,1,3]]
    weights = np.column_stack([np.ones((len(rows),2))/.32,np.sqrt(rows[:,4])/.55])
    small = 0
    for i in range(12):
        residual = project(profile,tip,ys)-obs
        jac = np.stack([(project(profile,tip+e,ys)-project(profile,tip-e,ys))/.0002
                        for e in np.eye(3)*.0001],axis=-1)
        step,_,rank,_ = np.linalg.lstsq((jac*weights[...,None]).reshape(-1,3),
                                       -(residual*weights).ravel(),rcond=None)
        tip += step
        delta = float(np.linalg.norm(tip-origin))
        check(rank==3 and delta<=.25)
        report['updates_mm'].append(delta)
        norm = float(np.linalg.norm(step))
        if i<6:
            check(delta==previous['updates_mm'][i] and norm>=1.e-6)
            if i==5:
                err = project(profile,tip,ys)-obs
                check(norm>=.001 and np.sqrt(np.mean(err**2,axis=0)).tolist()==previous['rms'])
            continue
        err = project(profile,tip,ys)-obs
        check(np.sum((err*weights)**2)<=np.sum((residual*weights)**2)+1.e-9)
        rms = np.sqrt(np.mean(err**2,axis=0))
        check(max(rms[:2])<.60 and rms[2]<.22)
        small = small+1 if norm<1.e-6 else 0
        if small==2:
            report.update(rms=rms.tolist(),continued=True,last_step_mm=norm)
            return (tip*.001).tolist(),report['rms']
    raise ValueError('unconfirmed blade fit')


def measure(inputs,constants,geometry,calibrated,pooled):
    old = base.measure(inputs,constants,geometry,calibrated,pooled)
    if not eligible(old):
        return old
    def fit(model,rows,rough,report,project):
        if model is calibrated:
            return refine(model,rows,rough,report,project,old['profiles']['station'])
        return FIT(model,rows,rough,report,project)
    with patch.object(station,'fit',fit):
        candidate = base.measure(inputs,constants,geometry,calibrated,pooled)
    if (candidate.get('arrival') is not True or not candidate.get('entrance')
            or candidate.get('failed_at') is not None or not candidate.get('observed')
            or not candidate['profiles']['station'].get('continued')):
        return old
    check(candidate['profiles']['original']==old['profiles']['original']
          and all(candidate[k]==old[k] for k in ('jaw','width','samples','rough_m')))
    return candidate


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as reader:
        yield reader


if __name__=='__main__':
    fixed = station.base.model.calibration()
    original,pooled = station.calibration(),base.calibration()
    with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda images,c:measure(images,c,fixed,original,pooled)):
        work.worker()
