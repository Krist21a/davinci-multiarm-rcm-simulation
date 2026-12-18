"""Passive, image-only tracking of exposed stock boundaries and the nearby instrument."""
import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

from phase4_plain_read import face,wall
from phase4_open_visible_entry import metal
from s1b_planes_v4 import station_depth

RADIUS = 64
SEARCH = 48
PAD = 12


def rays(xyz,k):
    return k[2:]-k[:2]*xyz[:,:2]/xyz[:,2:]


def features(image,centre,kind):
    """Separate physical stock edges from occluder edges. Zero invalid regions, never fill depth."""
    rgb,z = image
    x,y = np.rint(centre).astype(int)
    r = RADIUS+SEARCH+PAD
    if min(x,y,z.shape[1]-1-x,z.shape[0]-1-y)<r:
        return None
    area = np.s_[y-r:y+r+1,x-r:x+r+1]
    pixels = rgb[area]
    tool = metal(pixels)
    invalid = ~(np.isfinite(z[area])&(z[area]>0.))
    if kind=='stock':
        # Distinguish the free edge and the surface-to-wall junction. Suppress jaw outlines.
        masks = (face(pixels),wall(pixels))
        invalid |= tool
    elif kind=='jaw':
        masks = (tool,)
    else:
        raise ValueError('unknown optical region')
    supported = ~ndimage.maximum_filter(invalid,size=2*PAD+1)
    layers = []
    for mask in masks:
        smooth = ndimage.gaussian_filter(mask.astype(float),sigma=2.)
        layers.extend(d[PAD:-PAD,PAD:-PAD] for d in np.gradient(smooth)*supported[None])
    return np.array(layers)


def shift(a,b):
    """Cosine similarity of oriented gradients with a local energy normalizer."""
    if a is None or b is None:
        return None
    template = a[:,SEARCH:-SEARCH,SEARCH:-SEARCH]
    energy = np.sum(template**2)
    if energy<=1.e-8:
        return None
    cross = fftconvolve(b,template[:,::-1,::-1],mode='valid',axes=(1,2)).sum(0)
    box = np.ones(template.shape[1:])
    norm = fftconvolve((b*b).sum(0),box,mode='valid')
    scores = np.divide(cross,np.sqrt(energy*np.maximum(0.,norm)),out=np.full_like(norm,-np.inf),
                       where=norm>1.e-8)
    y,x = np.unravel_index(scores.argmax(),scores.shape)
    peak = scores[y,x]
    if peak<=0 or min(x,y,2*SEARCH-x,2*SEARCH-y)==0:
        return None
    yy,xx = np.indices(scores.shape)
    rival = scores[(xx-x)**2+(yy-y)**2>25].max()
    if not np.isfinite(rival) or peak-rival<1.e-8:
        return None
    return dict(uv=[int(x-SEARCH),int(y-SEARCH)],score=float(peak),gap=float(peak-rival))


def track(a,b,point,kind,scale):
    """A forward match is always checked with a new template around its observed destination."""
    reference = features(a,point,kind)
    fwd = shift(reference,features(b,point,kind))
    if fwd is None:
        return None
    now = point+np.asarray(fwd['uv'])
    bwd = shift(features(b,now,kind),features(a,now,kind))
    if bwd is None:
        return None
    cycle = float(np.linalg.norm(np.add(fwd['uv'],bwd['uv']))/scale)
    return dict(forward=fwd,backward=bwd,cycle_hd=cycle,valid=cycle<=1.5)


def lift(image,point,k):
    """Local inverse-depth plane on native tissue pixels with the HD angular neighbourhood."""
    rgb,z = image
    x,y = np.rint(point).astype(int)
    r = round(6*k[0]/457.2)
    if min(x,y,z.shape[1]-1-x,z.shape[0]-1-y)<r:
        return None
    region = np.s_[y-r:y+r+1,x-r:x+r+1]
    patch = z[region]
    skin = face(rgb[region])&(patch>0.)&np.isfinite(patch)
    if not skin[r,r]:
        return None
    v,u = np.mgrid[-r:r+1,-r:r+1]
    dx,dy = x+u-point[0],y+v-point[1]
    ok = ndimage.binary_erosion(skin)&(dx*dx+dy*dy<=r*r)
    depth = station_depth(np.column_stack((dx[ok],dy[ok])),patch[ok])
    if depth is None or abs(depth-patch[r,r])>.003:
        return None
    return np.r_[(k[2:]-point)/k[:2],1.]*depth


def sample(a,b,start,inner,k,scale):
    """Only tissue observations can contribute an outer point. The jaw is a separate diagnostic."""
    xyz = np.asarray(start,float)
    reference = xyz[:,0]
    chosen = reference[:,2]>0.
    if chosen.sum()<3:
        return None
    centre = np.median(rays(reference[chosen],k),axis=0)
    jaw = track(a,b,centre,'jaw',scale)
    initial,now = np.zeros_like(xyz),np.zeros_like(xyz)
    initial[:,2] = xyz[:,2]
    now[:,2] = np.asarray(inner,float)
    logs = {}
    for i in np.flatnonzero(chosen):
        origin = rays(reference[i:i+1],k)[0]
        match = track(a,b,origin,'stock',scale)
        logs[str(i+4)] = match
        if not match or not match['valid']:
            continue
        q = origin+match['forward']['uv']
        p1,p2 = lift(a,origin,k),lift(b,q,k)
        if p1 is not None and p2 is not None:
            initial[i,0],now[i,0] = p1,p2
    return dict(start=initial.tolist(),current=now.tolist(),jaw=jaw,stock=logs)
