"""Passive measurement of each lateral instrument from a fixed, unmarked wide view."""
import numpy as np
from scipy import ndimage,signal

from phase4_open_visible_entry import metal
from phase4_parallax_edge import F,SIZE,require
from phase4_left_motion import direction

RADIUS = 9
METHODS = ('outline','texture','agreement')
SIDES = ('left','right')


def components(pixels):
    rgb,z,valid = pixels
    require(rgb.shape==(*SIZE[::-1],3) and rgb.dtype==np.uint8 and z.shape==valid.shape==SIZE[::-1]
            and valid.dtype==bool and z.dtype==np.float32 and np.array_equal(valid,z>0.)
            and np.isfinite(z).all())
    labels,_ = ndimage.label(metal(rgb)&valid,np.ones((3,3)))
    boxes = ndimage.find_objects(labels)
    result = []
    for side,x in enumerate((0,SIZE[0]-1)):
        candidates = []
        for j in np.unique(labels[:,x]):
            if not j:
                continue
            y,b = boxes[j-1]
            if b.stop-b.start>=128 and b.stop-b.start<SIZE[0]*.60 and 32<=y.stop-y.start<SIZE[1]//2:
                candidates.append((j,y,b))
        if len(candidates)!=1:
            result.append(None)
            continue
        j,y,b = candidates[0]
        # Include the nearest visible joint and collar. Leave room in both frames for the search.
        x0,x1 = (max(0,b.stop-224),b.stop) if not side else (b.start,min(SIZE[0],b.start+224))
        box = [x0-12,y.start-12,x1+12,y.stop+12]
        if min(*box[:2],SIZE[0]-box[2],SIZE[1]-box[3])<=RADIUS:
            result.append(None)
            continue
        mask = labels==j
        roi = mask[y,x0:x1]
        if roi.sum()<2000:
            result.append(None)
            continue
        depth = float(np.median(z[y,x0:x1][roi]))
        gray = rgb.mean(axis=2,dtype=np.float32)
        result.append(dict(mask=mask,gray=gray,box=box,depth=depth))
    return result


def correlate(source,target,mode):
    """Normalize the contrast at each shift. Texture uses only common metal interiors."""
    x,y,right,t = source['box']
    r = RADIUS
    def window(view,pad):
        sl = np.s_[y-pad:t+pad,x-pad:right+pad]
        mask = view['mask'][sl]
        if mode=='outline':
            return mask.astype(float),np.ones(mask.shape)
        interior = ndimage.binary_erosion(mask,iterations=3)
        return view['gray'][sl].astype(float),interior.astype(float)
    a,m = window(source,0)
    b,n = window(target,r)
    def cross(a,b):
        return signal.correlate(b,a,mode='valid',method='fft')
    count = cross(m,n)
    if m.sum()<800 or count.max()<.75*m.sum():
        return None
    count = np.maximum(count,1.)
    sa,sb = cross(a*m,n),cross(m,b*n)
    aa = cross(a*a*m,n)-sa*sa/count
    bb = cross(m,b*b*n)-sb*sb/count
    ab = cross(a*m,b*n)-sa*sb/count
    score = ab/np.sqrt(np.maximum(aa*bb,1.e-8))
    score[(count<.75*m.sum())|(aa<1.)|(bb<1.)] = -1.
    i,j = np.unravel_index(np.argmax(score),score.shape)
    peak = score[i,j]
    if peak<.8 or min(i,j,2*r-i,2*r-j)<1:
        return None
    def offset(a,b):
        den = 2.*peak-a-b
        if den<=1.e-7:
            raise ValueError('flat correlation peak')
        return .5*(b-a)/den
    try:
        du = j-r+offset(score[i,j-1],score[i,j+1])
        dv = i-r+offset(score[i-1,j],score[i+1,j])
    except ValueError:
        return None
    return dict(uv=[float(du),float(dv)],score=float(peak),coverage=float(count[i,j]/m.sum()))


def pair(source,target,u,side):
    require(side in (0,1) and np.shape(u)==(3,) and np.isfinite(u).all()
            and abs(np.linalg.norm(u)-1.)<1.e-6)
    out = {}
    for mode in METHODS[:-1]:
        reading = out[mode] = dict(state='unresolved',mm=None)
        if source is None or target is None:
            continue
        f = correlate(source,target,mode)
        b = correlate(target,source,mode)
        if not f or not b:
            continue
        cycle = float(np.linalg.norm(np.add(f['uv'],b['uv'])))
        reading.update(forward=f,reverse=b,cycle_px=cycle)
        if cycle>.75:
            continue
        uv = .5*np.subtract(f['uv'],b['uv'])
        depth = .5*(source['depth']+target['depth'])
        mm = float((2*side-1)*1000.*depth*(uv@u[:2])/F)
        reading.update(mm=mm,state=direction(mm))
    a,b = out['outline'],out['texture']
    state = a['state'] if a['state']==b['state'] else 'unresolved'
    out['agreement'] = dict(state=state)
    return out


def compare(first,last,axis):
    require(len(first)==len(last)==2)
    return {k:pair(first[i],last[i],axis,i) for i,k in enumerate(SIDES)}
