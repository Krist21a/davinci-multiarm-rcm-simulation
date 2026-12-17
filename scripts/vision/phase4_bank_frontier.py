"""Locate the two visible ends of the unprinted material in the raw, unpadded wide image."""
from math import cos,sin
import numpy as np

import phase4_wide_curve as curve
import phase4_wide_mouth as mouth
from phase4_wide_curve import require,Unreadable

POSITIONS = ('face','middle','rim')
MODES = tuple(key+'_'+part for key in ('fixed','mouth') for part in POSITIONS)


class Plane:
    """Address the existing camera pixels at calibrated coordinates. Missing rays are errors."""
    def __init__(self,array):
        require(array.shape[:2]==(512,512) and array.ndim in (2,3))
        self.pixels = array
        self.shape = (960,1280,*array.shape[2:])
        self.dtype = array.dtype

    def __array__(self,dtype=None,copy=None):
        return np.array(self.pixels,dtype=dtype,copy=True) if copy else np.asarray(self.pixels,dtype=dtype)

    def min(self):
        return self.pixels.min()

    def max(self):
        return self.pixels.max()

    def __gt__(self,amount):
        return self.pixels>amount

    def __getitem__(self,key):
        def local(index,offset):
            if isinstance(index,slice):
                require(index.step is None and offset<=index.start<index.stop<=offset+512)
                return slice(index.start-offset,index.stop-offset)
            require(np.all((index>=offset)&(index<offset+512)))
            return index-offset
        y,x = key
        return self.pixels[local(y,224),local(x,384)]


def locate(rgb,z):
    require(rgb.shape==(512,512,3) and rgb.dtype==np.uint8 and z.shape==(512,512) and z.dtype==np.float32)
    views = tuple(Plane(a) for a in (rgb,z,z>0.))
    data = curve.transect(views)
    require(curve.classify(data)=='GAP')
    centre,notch = mouth.locate(views)
    require(notch)
    mid,base,a = data['x']-384.,data['y']-224.,data['angle']
    c,s = cos(a),sin(a)
    banks = data['banks']
    require(all(abs(banks[0][k]-banks[1][k])<=2. for k in ('lip_px','rim_px')))
    rays = {}
    for key,u in (('fixed',curve.CENTRE),('mouth',centre)):
        for mode,fraction in zip(POSITIONS,(0.,.5,1.),strict=True):
            h = np.mean([(1.-fraction)*b['lip_px']+fraction*(b['rim_px']+.5) for b in banks])
            rays[key+'_'+mode] = [float(mid+c*u+s*h),float(base+s*u-c*h)]
    return dict(rays=rays,centre=centre,angle=a,banks=banks)


def project(original,decoded,depth,k,point,**kwargs):
    """Re-run the same bilateral support, aperture and projection checks with the measured frontier."""
    xy,vis,heat,off0,off,mask,fwd,bwd = decoded
    require(vis[:2].all() and len(point)==2 and np.isfinite(point).all())
    delta = np.asarray(point)-off-xy[:2].mean(0)
    require(np.linalg.norm(delta)<=3.5*float(k[0])/457.2)
    corrected = xy.copy()
    corrected[:2] += delta
    require(np.all((corrected[:2]>=0.)&(corrected[:2]<len(mask))))
    return original((corrected,vis,heat,off0,off,mask,fwd,bwd),depth,k,**kwargs)
