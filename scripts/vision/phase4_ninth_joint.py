"""Two optical silhouette responses from one image. No recovery state or authority."""
import numpy as np
from scipy.ndimage import shift

import phase4_hold_contour_fit as model
from phase4_hold_contour_fit import check


def spacing(xyz,k):
    """Infer 9-to-14 displacement in the loaded image from the visible 1-to-14 gauge."""
    a = np.asarray(xyz,float)
    check(a.shape==(4,4,3) and np.isfinite(a).all() and k.shape==(4,) and
          np.isfinite(k).all() and (k[:2]>0.).all())
    left,end = a[:,0],a[:,2]
    span = 1000.*np.linalg.norm(left-end,axis=1)
    ok = (left[:,2]>0.)&(end[:,2]>0.)&(span>=8.)&(span<=18.)
    if ok.sum()<3:
        return None
    def project(x):
        return k[2:]-k[:2]*x[:,:2]/x[:,2:]
    q = end[ok]+(left[ok]-end[ok])*(5./13.)
    d = project(end[ok])-project(q)
    return np.median(d,axis=0)


def responses(rgb,locators):
    check(rgb.shape==(*model.SIZE,3) and rgb.dtype==np.uint8 and len(locators)==2)
    image = model.face(rgb)
    count = model.area(image)
    width = model.WIDTH
    denom = np.sqrt(np.maximum(count-count**2/float(width*width),0.))
    scale = np.divide(1.,denom,out=np.zeros_like(denom),where=denom>0)
    pad = locators[0].pad
    check(pad==locators[1].pad)
    ft = model.rfft2(image.astype(np.float32),s=pad)
    return [model.irfft2(m.spectrum*ft,s=pad)[:,width-1:model.SIZE[0],
            width-1:model.SIZE[1]]*scale for m in locators]


def pair(first,second,delta):
    if delta is None:
        return None
    check(np.shape(delta)==(2,) and np.isfinite(delta).all() and first.shape==second.shape
          and first.ndim==2 and np.isfinite(first).all() and np.isfinite(second).all())
    anchor = model.peak(second)
    if anchor is None:
        return None
    partner = shift(second,-np.asarray(delta)[::-1],order=1,mode='constant',cval=-1.,prefilter=False)
    candidate = model.peak((first+partner)*.5)
    if candidate is None or np.linalg.norm(np.add(candidate,delta)-anchor)>4.:
        return None
    x,y = np.rint(candidate).astype(int)-model.RADIUS
    if min(first[y,x],partner[y,x])<model.MINIMUM:
        return None
    return candidate
