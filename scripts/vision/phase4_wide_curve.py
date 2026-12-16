"""Independent curvature fits on the two sides of an unmarked, native 70-degree shutter."""
from contextlib import contextmanager
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_native_gap as first
from phase4_native_gap import (bridge,SHAPE,CENTRE,CROP,F,empty,require,Unreadable,point,face,wall,
                               classify,progress)


def fixed_edge(mask,z):
    # The fitted long edge has many samples per column. The outer corner can have just one.
    x,y,a,depth = first.fixed_edge(mask,z)
    visible = np.flatnonzero(mask.any(axis=0))
    dense = np.flatnonzero(mask.sum(0)>1)
    offset = float(dense[0]-visible[0])
    require(0.<=offset<=2.)
    column = visible[0]
    end = 735-np.argmax(mask[::-1,column])
    require(abs(end-y-(column+384-x)*math.tan(a))<1.1 and .1<z[end,column+384]<.17)
    return x-offset,y-offset*math.tan(a),a,depth


def curve(d,z,top,edge,lip,z0):
    # A fixed edge and a free lip bound a smooth profile. The visible wall is a second
    # noisy observation of the terminal level. No samples cross the centre line.
    t = np.r_[(d[top]+.5)/(lip+.5),np.ones(edge.sum())]
    observed = np.r_[z[top],z[edge]]-z0
    X = np.column_stack([t,t*(1.-t),1.-t])
    # Ridge on curvature and a measured intercept with four equivalent observations.
    design = np.vstack([X,[0.,.5,0.],[0.,0.,2.]])
    fit,_,rank,_ = np.linalg.lstsq(design,np.r_[observed,0.,0.],rcond=None)
    slope,bend,offset = fit
    residual = observed-X@fit
    require(rank==3 and slope-offset+abs(bend)<0. and abs(offset)<=.45
            and .25<=np.std(residual)<=.85 and np.max(np.abs(residual))<=2.)
    return slope,offset,residual


def transect(inputs):
    rgb,depth,valid = inputs
    require(rgb.dtype==np.uint8 and rgb.shape==(*SHAPE,3) and depth.shape==valid.shape==SHAPE
            and depth.dtype==np.float32 and valid.dtype==bool and np.isfinite(depth).all()
            and depth.min()>=0. and depth.max()<=.30 and np.array_equal(depth>0.,valid))
    skin = face(rgb[CROP])
    mid,base,a,z0 = fixed_edge(skin,depth)
    c,s = math.cos(a),math.sin(a)
    x0,y0 = int(mid)-48,int(base)-55
    require(x0>=384 and y0>=224 and x0+96<=896 and y0+96<=736)
    y,x = np.mgrid[y0:y0+96,x0:x0+96]
    lateral = c*(x-mid)+s*(y-base)
    d = s*(x-mid)-c*(y-base)
    stock = skin[y-224,x-384]
    rim = wall(rgb[y0:y0+96,x0:x0+96])
    z = depth[y,x].astype(float)*1000.
    def flank(start):
        heights = []
        for j in range(start,start+8):
            take = (lateral>=j-.5)&(lateral<j+.5)&rim&(d>15.)&(d<43.)
            if take.any():
                require(np.all((z[take]>100.)&(z[take]<170.)))
                heights.append(d[take].max())
        require(len(heights)>=6)
        return float(np.median(heights))
    wings = [flank(-19),flank(10)]
    require(abs(wings[1]-wings[0])<10.)
    outer = np.mean(wings)
    inner = lateral-CENTRE
    banks = []
    for left in (-2.,0.):
        sel = (inner>=left)&(inner<left+2.)&(d>=0.)&(d<43.)
        top,edge = sel&stock,sel&rim
        require(top.sum()>=10 and edge.sum()>=5)
        lip = float((d[top].max()+d[edge].min())*.5)
        end = float(d[edge].max())
        require(5.<lip<32. and 2.<end-lip<6. and abs(d[edge].min()-d[top].max())<1.6)
        # Test the entire observed strip, including the actual rays at the centre.
        surface = sel&(d>=.5)&(d<lip-.5)
        require(stock[surface].all() and np.all((z[sel&(stock|rim)]>100.)&(z[sel&(stock|rim)]<170.)))
        near = sel&(d>lip+.5)&(d<end-.5)
        require(near.sum()>=2 and rim[near].all())
        far = sel&(d>end)&(d<=end+4.)
        require(far.sum()>=6 and not (stock|rim)[far].any())
        margin = float(z[far].min()-z[edge].max())
        require(margin>2.)
        slope,offset,residual = curve(d,z,top,edge,lip,z0)
        u = left+1.+CENTRE
        def position(h,level):
            return point(mid+u*c+h*s,base+u*s-h*c,level)
        length = np.linalg.norm(position(lip,z0+slope)-position(-.5,z0+offset))
        require(1.<length<13.5)
        banks.append(dict(lip_px=lip,rim_px=end,gap_px=float(outer-end),margin_mm=margin,
                          length_mm=float(length),offset_mm=float(offset),rms_mm=float(np.sqrt(np.mean(residual**2))),
                          face=int(top.sum()),wall=int(edge.sum()),background=int(far.sum())))
    return dict(banks=banks,wings=wings,x=mid,y=base,angle=a,z_mm=z0)


def observe(inputs,constants):
    require(constants==[{},{}])
    try:
        data = transect(inputs)
        return dict(surface=classify(data),measurement=data)
    except (Unreadable,np.linalg.LinAlgError):
        return dict(surface='UNKNOWN',measurement=None)


@contextmanager
def channel():
    with patch.multiple(bridge,__file__=__file__,SHAPE=SHAPE,calibration=empty),bridge.channel({},{}) as reader:
        yield reader


if __name__=='__main__':
    with patch.multiple(bridge,SHAPE=SHAPE,calibration=empty,observe=observe):
        bridge.worker()
