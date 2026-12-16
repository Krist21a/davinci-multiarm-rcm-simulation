"""Native 70 degree gap witness on unprinted P1 stock. No endpoint or command interface."""
from contextlib import contextmanager
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_work_channel as bridge
from phase4_plain_read import face,wall,require,Unreadable

SHAPE = (960,1280)
F = 640/math.tan(math.radians(35))
CROP = np.s_[224:736,384:896]
# The usable centre is four native pixels across. Each ray has only one owner.
CENTRE = -1.5


def point(x,y,z):
    return np.stack(np.broadcast_arrays((639.5-x)/F,(479.5-y)/F,1.))*z


def fixed_edge(mask,z):
    cols = np.flatnonzero(mask.sum(0)>1)
    require(len(cols)>=85)
    x = cols+384
    y = 735-np.argmax(mask[::-1,cols],axis=0)
    keep = np.arange(len(x))<len(x)//2
    for radius in (3.,1.1,1.1):
        require(keep.sum()>=40)
        fit = np.polyfit(x[keep],y[keep],1)
        keep = abs(y-np.polyval(fit,x))<radius
    x,y = x[keep],y[keep]
    require(len(x)>=80 and x[0]>384 and .30<fit[0]<.75 and np.diff(x).max()<=2)
    step = np.arange(1,6)[:,None]
    zz = z[y-step,x].astype(float)
    ok = mask[y-step-224,x-384]&(zz>.10)&(zz<.17)
    require(ok.mean()>.85)
    X = np.stack(np.broadcast_arrays(np.ones_like(zz),x-x[0],-step),axis=-1)
    dz,_,rank,_ = np.linalg.lstsq(X[ok],zz[ok],rcond=None)
    require(rank==3 and np.std(zz[ok]-X[ok]@dz)<.0015)
    line = np.polyval(fit,x)
    levels = dz[0]+dz[1]*(x-x[0])
    xyz = point(x,line,levels).T
    dist = np.linalg.norm(xyz-xyz[0],axis=1)
    require(.013<dist[-1]<.024 and (np.diff(dist)>0).all())
    mid = float(np.interp(.0115,dist,x))
    a = math.atan(fit[0])
    # Last face pixel to continuous far boundary, along the image normal.
    depth = 1000.*float(np.interp(mid,x,levels)+.5*dz[2])
    require(100.<depth<170.)
    return mid,float(np.polyval(fit,mid)),a,depth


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
        t = (d[top]+.5)/(lip+.5)
        observed = z[top]-z0
        slope = float(t@observed/(t@t))
        residual = observed-t*slope
        require(.25<=np.std(residual)<=.85 and np.max(np.abs(residual))<=2. and slope<0.)
        u = left+1.+CENTRE
        def position(h,level):
            return point(mid+u*c+h*s,base+u*s-h*c,level)
        length = np.linalg.norm(position(lip,z0+slope)-position(-.5,z0))
        require(1.<length<13.5)
        banks.append(dict(lip_px=lip,rim_px=end,gap_px=float(outer-end),margin_mm=margin,
                          length_mm=float(length),rms_mm=float(np.sqrt(np.mean(residual**2))),
                          face=int(top.sum()),wall=int(edge.sum()),background=int(far.sum())))
    return dict(banks=banks,wings=wings,x=mid,y=base,angle=a,z_mm=z0)


def classify(data):
    banks = data['banks']
    gaps = [b['gap_px'] for b in banks]
    require(len(banks)==2 and abs(gaps[0]-gaps[1])<=2.)
    if max(map(abs,gaps))<=2. and all(22.<=b['lip_px']<=30. for b in banks):
        return 'CONTINUOUS'
    if min(gaps)>=4. and all(b['lip_px']<21. for b in banks):
        return 'GAP'
    return 'UNKNOWN'


def observe(inputs,constants):
    require(constants==[{},{}])
    try:
        data = transect(inputs)
        return dict(surface=classify(data),measurement=data)
    except (Unreadable,np.linalg.LinAlgError):
        return dict(surface='UNKNOWN',measurement=None)


def progress(first,now):
    """Reject missing reference, disagreements and changes of station. Never infer a final state."""
    require(first['surface']=='CONTINUOUS' and now['surface']=='GAP')
    a,b = first['measurement'],now['measurement']
    require(abs(a['angle']-b['angle'])<.01 and abs(a['z_mm']-b['z_mm'])<1.
            and math.hypot(a['x']-b['x'],a['y']-b['y'])<1.)
    base,current = [np.array([r['length_mm'] for r in t['banks']]) for t in (a,b)]
    require(base.shape==current.shape==(2,) and ((base>10.5)&(base<12.)).all()
            and np.ptp(base)<=.45 and np.ptp(current)<=.45)
    values = 13.*(1.-current/base)
    require((values>0.).all() and np.ptp(values)<=.45)
    return values.tolist()


def empty(constants):
    require(constants==[{},{}])
    return constants


@contextmanager
def channel():
    with patch.multiple(bridge,__file__=__file__,SHAPE=SHAPE,calibration=empty),bridge.channel({},{}) as reader:
        yield reader


if __name__=='__main__':
    with patch.multiple(bridge,SHAPE=SHAPE,calibration=empty,observe=observe):
        bridge.worker()
