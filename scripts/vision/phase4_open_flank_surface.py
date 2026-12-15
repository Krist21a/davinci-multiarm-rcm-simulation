"""Wider depth support for the open shutter with the original inner checks retained."""
import numpy as np

import phase4_open_surface as original
from phase4_open_surface import require, fit as inner


def fit(x,y,visible,delta):
    _,near = inner(x,y,visible,delta)
    region = (abs(x)>=1.15) & (abs(x)<4.10) & (abs(y)<1.45)
    keep = region & visible
    support,levels = [],[]
    for sign in (-1,1):
        side = region & (sign*x>0.)
        usable = side & keep
        n = int(usable.sum())
        u,v = x[usable],y[usable]
        require(n>=1250 and n>=.90*side.sum() and np.ptp(u)>2.60 and np.ptp(v)>2.60)
        plane = np.column_stack([np.ones(n),u,v])
        local,_,rank,_ = np.linalg.lstsq(plane,delta[usable],rcond=None)
        require(rank==3 and np.isfinite(local).all() and np.linalg.norm(local[1:])<.25)
        levels.append(float(local[0]))
        support.append(n)
    disagreement = abs(levels[0]-levels[1])
    require(disagreement<=.20)
    u,v = x[keep],y[keep]
    basis = np.column_stack([np.ones(len(u)),u,v,u*u,v*v,u*v])
    coeff,_,rank,_ = np.linalg.lstsq(basis,delta[keep],rcond=None)
    require(rank==6 and np.linalg.norm(coeff[1:3])<.25 and max(abs(coeff[3:]))<.10)
    residual = basis@coeff-delta[keep]
    scatter = [float(np.std(residual[sign*u>0])) for sign in (-1,1)]
    require(max(scatter)<.30)
    return float(coeff[0]),dict(support=support,disagreement_mm=disagreement,scatter_mm=scatter,inner=near)
