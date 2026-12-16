"""Compare two rigid blade poses using optical axes and a single fixed metric profile."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_open_window as base
from phase4_open_window import work,window,wall,check

blade = wall.blade
HALF = 0.07421743693861409


def rotate(profile,axes):
    model = np.asarray(profile,dtype=float)
    u,v = np.asarray(axes,dtype=float)
    check(model.shape==(25,4) and np.isfinite(model).all() and np.max(abs(model))<12.
          and np.array_equal(model[:,0],blade.LEVELS) and (model[:,1]>model[:,2]).all())
    normal = np.cross(u,v)
    basis = np.stack([u,v,normal])
    check(basis.shape==(3,3) and np.allclose(basis@basis.T,np.eye(3),rtol=0.,atol=1.e-6))
    x,y,z = normal
    skew = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    matrix = np.eye(3)-np.sin(HALF)*skew+(1.-np.cos(HALF))*(skew@skew)
    h,left,right,depth = model.T
    # Depth is the fitted row mean. Rotate each side separately before projecting its own rays.
    return np.asarray([np.column_stack([s,h,depth])@matrix.T for s in (left,right,(left+right)/2)])


def project(curves,tip,ys):
    xyz = curves+tip
    x,y,z = xyz.transpose(2,0,1)
    check(np.all((100.<z) & (z<160.)))
    rows = 719.5-blade.FOCAL*y/z
    check(np.all(np.diff(rows,axis=1)<0.) and np.max(rows[:,-1])<=ys.min() and ys.max()<=np.min(rows[:,0]))
    columns = 959.5-blade.FOCAL*x/z
    values = [columns[0],columns[1],z[2]]
    return np.column_stack([np.interp(ys,r[::-1],a[::-1]) for r,a in zip(rows,values,strict=True)])


def fit(model,sections,rough,report,projection):
    tip = np.asarray(rough,dtype=float)*1000.
    check(tip.shape==(3,) and np.isfinite(tip).all() and sections.shape==(blade.ROWS,5))
    rows = sections[blade.FIT]
    check(np.isfinite(rows).all() and (rows[:,4]>0).all())
    ys,obs = rows[:,2],rows[:,[0,1,3]]
    weights = np.column_stack([np.ones((len(rows),2))/.32,np.sqrt(rows[:,4])/.55])
    origin = tip.copy()
    for _ in range(6):
        residual = projection(model,tip,ys)-obs
        jac = np.stack([(projection(model,tip+e,ys)-projection(model,tip-e,ys))/.0002
                        for e in np.eye(3)*.0001],axis=-1)
        step,_,rank,_ = np.linalg.lstsq((jac*weights[...,None]).reshape(-1,3),
                                       -(residual*weights).ravel(),rcond=None)
        tip += step
        delta = float(np.linalg.norm(tip-origin))
        report['updates_mm'].append(delta)
        check(rank==3 and delta<=.25)
        if np.linalg.norm(step)<1.e-6:
            break
    rms = np.sqrt(np.mean((projection(model,tip,ys)-obs)**2,axis=0))
    report['rms'] = rms.tolist()
    check(np.linalg.norm(step)<.001 and max(rms[:2])<.60 and rms[2]<.22)
    return (tip*.001).tolist(),rms.tolist()


def unique(hypotheses):
    check(len(hypotheses)==1)
    return hypotheses[0]


def measure(inputs,constants,geometry):
    reports = {}
    def observe(rgb,depth,valid,offsets,config):
        check(set(config)=={'flanks','profile'})
        prior = blade.flanks.observe(rgb,depth,valid,offsets,config['flanks'])
        check(prior['observed'] and prior['jaw']=='open')
        rows = blade.sections(rgb,depth,valid,blade.datum(rgb,depth,valid,36))
        profile = np.asarray(config['profile'])
        choices = []
        for mode in ('original','bisector'):
            report = reports[mode] = dict(updates_mm=[],valid=False)
            try:
                if mode=='original':
                    # Keep the frozen solver as a separate check on the diagnostic iteration trace.
                    tip,rms = fit(profile,rows,prior['tip_m'],report,blade.project)
                    check((tip,rms)==blade.register(profile,rows,prior['tip_m']))
                else:
                    tip,rms = fit(rotate(profile,prior['axes']),rows,prior['tip_m'],report,project)
                vector = np.subtract(prior['edge_m'],tip)*1000.
                along = float(vector@prior['axes'][1])
                check(1.<along<12.5)
                report['valid'] = True
                choices.append(dict(prior,rough_m=prior['tip_m'],tip_m=tip,profile_rms=rms,
                                    samples=int(rows[blade.FIT,4].sum()),vector_mm=vector.tolist(),along_mm=along))
            except (ValueError,ArithmeticError,np.linalg.LinAlgError):
                pass
        return unique(choices)

    with patch.object(blade,'observe',observe):
        item = base.measure(inputs,constants,geometry)
    return dict(item,profiles=reports)


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as reader:
        yield reader


if __name__=='__main__':
    fixed = base.model.calibration()
    with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda images,c:measure(images,c,fixed)):
        work.worker()
