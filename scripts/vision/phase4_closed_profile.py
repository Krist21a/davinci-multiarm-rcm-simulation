"""Camera-local registration of the closed blade before opening or after parking."""
import numpy as np

from phase4_plain_read import datum, require
from phase4_open_distance_v2 import FOCAL

LEVELS = np.arange(-.3,3.101,.1)
ROWS = 88
FIT = slice(2,74)


def sections(rgb,depth,valid,ref):
    """Measure native metal pixels. The specimen can hide the distal right edge."""
    x0,y0 = round(ref.x)-65,round(ref.y)-320
    require(0<x0<1620 and 0<y0<955)
    red,green,blue = rgb[y0:y0+485,x0:x0+300].astype(np.int16).transpose(2,0,1)
    y,x = np.nonzero((blue>red+5) & (green>red-5) & (blue>green+4) & (green<245) & (green>42))
    require(len(x)>1500)
    bottom = y.max()
    centre = np.median(x[y>bottom-6])
    i = bottom-y
    keep = (i>=1) & (i<=ROWS) & (x>=centre-42) & (x<=centre+38)
    ix,iy,row = x0+x[keep],y0+y[keep],i[keep]-1
    left,right = np.full(ROWS,1920.),np.full(ROWS,-1.)
    np.minimum.at(left,row,ix)
    np.maximum.at(right,row,ix)
    n = np.bincount(row,minlength=ROWS)
    require((n>0).all() and (left[FIT]>centre+x0-41).all() and (right[19:39]<centre+x0+37).all())
    z = depth[iy,ix].astype(float)*1000.
    require(valid[iy,ix].all() and np.all((z>100.) & (z<160.)))
    mean = np.bincount(row,weights=z)/n
    return np.column_stack([left-.5,right+.5,bottom+y0-1-np.arange(ROWS),mean,n])


def features(y,tip):
    # Relative vertical distances in the plane through the estimated tip.
    # The apparent contour changes with the vertical component of the viewing ray.
    q = (719.5-y)/FOCAL
    h = q*tip[2]-tip[1]
    bases = np.maximum(0.,1.-abs(h[:,None]-LEVELS)/.1)
    require((bases.sum(axis=1)>0).all())
    bases /= bases.sum(axis=1,keepdims=True)
    angle = (q-.093)*60.
    return np.column_stack([bases,angle,angle*h,angle*h*h,angle*h*h*h])


def targets(rows,tip):
    left,right,_,z,_ = rows.T
    return np.column_stack([(959.5-left)*tip[2]/FOCAL-tip[0],
                            (959.5-right)*tip[2]/FOCAL-tip[0],z-tip[2]])


def register(model,sections_px,rough_m):
    profile = np.asarray(model,dtype=float)
    tip = np.asarray(rough_m,dtype=float)*1000.
    require(profile.shape==(len(LEVELS)+4,3) and np.max(abs(profile))<12.
            and tip.shape==(3,) and 100.<tip[2]<160. and np.isfinite(tip).all()
            and sections_px.shape==(ROWS,5) and np.isfinite(sections_px).all())
    rows = sections_px[FIT]
    left,right,y,_,n = rows.T
    require(np.all((n>0) & (right-left>=n)) and np.all(np.diff(y)==-1))
    # Use the left boundary on rows 3..74. Rows 20..39 also show the
    # outer right contour. Only continuous strips provide depth means.
    right_ok = (np.arange(3,75)>=20) & (np.arange(3,75)<=39)
    depth_ok = (np.arange(3,75)<=39) & (right-left==n)
    samples = int(n[depth_ok].sum())
    require(depth_ok.sum()>=20 and samples>=720)
    scale = FOCAL/tip[2]
    weights = np.column_stack([np.ones(len(y))*scale/.32,right_ok*scale/.32,np.sqrt(n)*depth_ok/.55])

    def residual(point):
        return targets(rows,point)-features(y,point)@profile

    start = tip.copy()
    for _ in range(8):
        jac = np.stack([(residual(tip+e)-residual(tip-e))/.0002 for e in np.eye(3)*.0001],axis=-1)
        change,_,rank,_ = np.linalg.lstsq((jac*weights[...,None]).reshape(-1,3),
                                         -(residual(tip)*weights).ravel(),rcond=None)
        tip += change
        require(rank==3 and np.linalg.norm(tip-start)<=.25)
        if np.linalg.norm(change)<1.e-6:
            break
    err = residual(tip)
    rms = [float(np.sqrt(np.mean(v*v))) for v in
           (err[:,0]*scale,err[right_ok,1]*scale,err[depth_ok,2])]
    require(np.linalg.norm(change)<.001 and max(rms[:2])<.60 and rms[2]<.22)
    return dict(tip_m=(tip*.001).tolist(),samples=samples,complete=int(depth_ok.sum()),rms=rms)


def observe(inputs,prior,profile):
    require(prior['jaw']=='closed' and prior['chart'] is not None and prior['landmark'] is not None)
    refined = register(profile,sections(*inputs,datum(*inputs,36)),prior['tip_m'])
    # This observer does not replace the existing independent material estimate.
    point = prior['landmark']['point_m']
    tip = refined['tip_m']
    chart = dict(prior['chart'],tip_m=tip)
    mark = dict(prior['landmark'],displacement_m=np.subtract(point,tip).tolist())
    return dict(prior,rough_m=prior['tip_m'],tip_m=tip,profile=refined,chart=chart,landmark=mark)
