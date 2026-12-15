"""Single-exposure registration of the visible open blade in a calibrated WORK view."""
import numpy as np

import phase4_open_flanks as flanks
from phase4_open_distance import datum, require
from phase4_open_distance_v2 import FOCAL

LEVELS = np.linspace(-4.4,.4,25)  # local height in camera mm
ROWS = 119
FIT = slice(6,111)  # omit the last few pixels of the tip and stop short of the hinge


def sections(rgb,depth,valid,ref):
    """Recover the two subpixel silhouette boundaries and noisy mean depth on each row."""
    x0,y0 = round(ref.x)-65,round(ref.y)-320
    require(0 < x0 < 1620 and 0 < y0 < 955)
    red,green,blue = rgb[y0:y0+485,x0:x0+300].astype(np.int16).transpose(2,0,1)
    y,x = np.nonzero((blue>red+5) & (green>red-5) & (blue>green+4) & (green>42) & (green<245))
    require(len(x)>1500)
    dy = y.max()-y
    centre = float(np.median(x[dy<6]))
    select = (dy<ROWS) & (x>centre-15) & (x<centre+85)
    iy,ix,row = y[select]+y0,x[select]+x0,dy[select]
    require(np.all(valid[iy,ix]) and np.isfinite(depth[iy,ix]).all())
    left,right = np.full(ROWS,1920.),np.full(ROWS,-1.)
    np.minimum.at(left,row,ix)
    np.maximum.at(right,row,ix)
    width = np.bincount(row,minlength=ROWS)
    require(np.all((width>0) & (width==right-left+1)) and width[FIT].sum()>=1800
            and np.all((width[FIT]>=8) & (width[FIT]<=48)))
    z = depth[iy,ix].astype(float)*1000.
    require(np.all((100.<z) & (z<160.)))
    means = np.bincount(row,weights=z)/width
    require(np.std(z-means[row])<.85)
    return np.column_stack([left-.5,right+.5,y0+y.max()-np.arange(ROWS),means,width])


def project(profile,tip,ys):
    """Project the calibrated metric profile at a trial translation, then sample image rows."""
    left,right,z = (profile[:,1:]+tip[[0,0,2]]).T
    require(np.all((100.<z) & (z<160.)))
    y = 719.5-FOCAL*(profile[:,0]+tip[1])/z
    require(np.all(np.diff(y)<0.) and y[-1]<=ys.min() and ys.max()<=y[0])
    values = (959.5-FOCAL*left/z,959.5-FOCAL*right/z,z)
    return np.column_stack([np.interp(ys,y[::-1],v[::-1]) for v in values])


def register(profile,sections_mm,rough_m):
    """Weighted fit of both edges and the row depths. Translation only, fixed aperture."""
    model = np.asarray(profile,dtype=float)
    tip = np.asarray(rough_m,dtype=float)*1000.
    require(tip.shape==(3,) and model.shape==(25,4) and np.isfinite(model).all()
            and np.array_equal(model[:,0],LEVELS) and np.max(abs(model))<12.
            and (model[:,1]>model[:,2]).all() and sections_mm.shape==(ROWS,5))
    rows = sections_mm[FIT]
    ys = rows[:,2]
    obs = rows[:,[0,1,3]]
    require(np.isfinite(rows).all() and np.all(rows[:,4]>0))
    weights = np.column_stack([np.ones((len(rows),2))/.32,np.sqrt(rows[:,4])/.55])
    start = tip.copy()
    for _ in range(6):
        residual = project(model,tip,ys)-obs
        jac = np.stack([(project(model,tip+e,ys)-project(model,tip-e,ys))/.0002
                        for e in np.eye(3)*.0001],axis=-1)
        step,_,rank,_ = np.linalg.lstsq((jac*weights[...,None]).reshape(-1,3),
                                       -(residual*weights).ravel(),rcond=None)
        tip += step
        require(rank==3 and np.linalg.norm(tip-start)<=.25)
        if np.linalg.norm(step)<1.e-6:
            break
    rms = np.sqrt(np.mean((project(model,tip,ys)-obs)**2,axis=0))
    require(np.linalg.norm(step)<.001 and max(rms[:2])<.60 and rms[2]<.22)
    return (tip*.001).tolist(),rms.tolist()


def observe(rgb,depth,valid,offsets,geometry):
    try:
        require(set(geometry)=={'flanks','profile'})
        prior = flanks.observe(rgb,depth,valid,offsets,geometry['flanks'])
        require(prior['observed'] and prior['jaw']=='open')
        rows = sections(rgb,depth,valid,datum(rgb,depth,valid,36))
        tip,rms = register(geometry['profile'],rows,prior['tip_m'])
        vector = np.subtract(prior['edge_m'],tip)*1000.
        along = float(vector@prior['axes'][1])
        require(1.<along<12.5)
        return dict(prior,rough_m=prior['tip_m'],tip_m=tip,profile_rms=rms,
                    samples=int(rows[FIT,4].sum()),vector_mm=vector.tolist(),along_mm=along)
    except (ValueError,TypeError,ArithmeticError,KeyError,IndexError,np.linalg.LinAlgError):
        return dict(observed=False)
