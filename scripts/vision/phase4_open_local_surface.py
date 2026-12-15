"""Interpolate the current surface using the asymmetric visible strip near the open blade."""
import numpy as np

import phase4_open_flank_surface as broad
from phase4_open_surface import require


def fit(x,y,visible,delta):
    _,checks = broad.fit(x,y,visible,delta)
    live = (abs(x)<4.10) & (abs(y)<1.45) & visible
    close = []
    for sign in (-1,1):
        near = live & (sign*x>0.) & (sign*x<1.15)
        require(near.sum()>=60 and np.ptp(y[near])>1.8)
        close.append(int(near.sum()))
    require(sum(close)>=240)
    u,v = x[live],y[live]
    basis = np.column_stack([np.ones(len(u)),u,v,u*u,v*v,u*v])
    w = 1./(1.+(u*u+v*v)/(1.80**2))
    coeff,_,rank,_ = np.linalg.lstsq(basis*w[:,None],delta[live]*w,rcond=None)
    require(rank==6 and np.linalg.norm(coeff[1:3])<.25 and max(abs(coeff[3:]))<.10)
    residual = basis@coeff-delta[live]
    scatter = [float(np.std(residual[sign*u>0])) for sign in (-1,1)]
    require(max(scatter)<.30)
    return float(coeff[0]),dict(checks,close=close,local_scatter_mm=scatter)
