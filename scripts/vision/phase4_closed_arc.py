"""Select the rounded end only where a complete visible horizontal section supports it."""
import numpy as np

import phase4_closed_cap as cap
from phase4_closed_cap import original, contour, FOCAL, require


def centre(sections,tip):
    first = np.asarray(sections[:4],dtype=float)
    require(first.shape==(4,5) and np.isfinite(first).all() and np.isfinite(tip).all()
            and 100.<tip[2]<160. and np.all(np.diff(first[:,2])==-1))
    left,right,_,_,n = first.T
    full = np.flatnonzero((right-left==n) & (n>=19))
    require(len(full)>0)
    i = full[0]
    lo,hi = left[i]+9.5,right[i]-9.5
    require(lo.is_integer() and hi.is_integer() and lo<=hi)
    nominal = round(959.5-FOCAL*tip[0]/tip[2])
    selected = int(np.clip(nominal,lo,hi))
    require(abs(selected-nominal)<=2)
    return selected


def boundary(inputs,sections,tip_mm):
    # Only the discrete centre is used to select pixels. The solver keeps its
    # original tip and works with absolute native pixel coordinates.
    c = centre(sections,tip_mm)
    rgb,z,valid = inputs
    bottom = int(sections[0,2])+1
    require(10<=c<1910 and 16<=bottom<1438)
    x = np.arange(c-9,c+10)
    y = bottom-np.arange(-1,15)
    r,g,b = rgb[y[:,None],x].astype(np.int16).transpose(2,0,1)
    metal = (b>r+5) & (g>r-5) & (b>g+4) & (g<245) & (g>42)
    edge = metal.argmax(axis=0)
    require(np.all((edge>=1) & (edge<=9)))
    i = edge+np.arange(4)[:,None]
    require(metal[i,np.arange(len(x))].all())
    support = z[y[i],x]
    require(valid[y[i],x].all() and np.all((support>.10) & (support<.16)))
    return np.column_stack([x,y[edge]+.5])
