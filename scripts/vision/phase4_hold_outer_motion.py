"""Estimate the local lateral motion of a contacted sheet patch from two unmarked RGB-D views."""
import numpy as np

from phase4_plain_read import face

RADIUS = 16


def require(ok,message):
    if not ok:
        raise ValueError(message)


def project(xyz,k):
    require(np.isfinite(xyz).all() and (xyz[:,2]>0).all(),'invalid rays')
    return k[2:]-k[:2]*xyz[:,:2]/xyz[:,2:]


def match(first,second,x,y):
    """Zero-mean normalized correlation. Keep ambiguous and textureless areas unmeasured."""
    r = RADIUS
    fn = np.lib.stride_tricks.sliding_window_view
    template = first[y-r:y+r+1,x-r:x+r+1].astype(float)
    template -= template.mean()
    block = second[y-2*r:y+2*r+1,x-2*r:x+2*r+1].astype(float)
    windows = fn(block,template.shape)
    denom = np.linalg.norm(template)*np.sqrt(np.maximum(0.,np.sum(windows**2,axis=(2,3))-
                                    np.sum(windows,axis=(2,3))**2/template.size))
    value = np.einsum('ijxy,xy->ij',windows,template)
    return np.divide(value,denom,out=np.full_like(value,-np.inf),where=denom>1.e-8)


def peak(scores):
    if not np.isfinite(scores).any():
        return None
    y,x = np.unravel_index(scores.argmax(),scores.shape)
    yy,xx = np.indices(scores.shape)
    best = scores[y,x]
    other = scores[(xx-x)**2+(yy-y)**2>4].max()
    if not np.isfinite(other) or best<=other or best<=0.:
        return None
    return dict(shift=[int(x-RADIUS),int(y-RADIUS)],correlation=float(best),margin=float(best-other))


def estimate(ref,cur,anchor,k):
    xyz = np.asarray(anchor['facts']['xyz'],float)[:,0]
    valid = xyz[:,2]>0
    if valid.sum()<3:
        return None
    x,y = np.rint(np.median(project(xyz[valid],k),axis=0)).astype(int)
    h,w = ref[1].shape
    if min(x,y,w-1-x,h-1-y)<2*RADIUS:
        return None
    def features(frame):
        rgb,z = frame
        require(rgb.shape==(h,w,3) and z.shape==(h,w) and np.isfinite(z).all(),'wrong frame')
        return rgb.mean(axis=2),face(rgb)&(z>0)
    a,b = [match(i,j,x,y) for i,j in zip(features(ref),features(cur),strict=True)]
    peaks = [peak(v) for v in (a,b,(a+b)*.5)]
    if any(p is None for p in peaks):
        return None
    shift = np.array([p['shift'] for p in peaks])
    # Two independently evaluated features must agree within the original cycle tolerance.
    separation = float(np.linalg.norm(shift[0]-shift[1]))
    accepted = separation<=1.5 and np.max(abs(shift))<RADIUS
    return dict(luma=peaks[0],surface=peaks[1],joint=peaks[2],separation=separation,accepted=bool(accepted))


def align(frame,shift):
    """Integer reindexing without wrapping, depth extrapolation or fabricated pixels."""
    dx,dy = shift
    require(all(type(v) is int and abs(v)<RADIUS for v in shift),'unsupported displacement')
    def axis(n,v):
        return slice(max(0,v),min(n,n+v)),slice(max(0,-v),min(n,n-v))
    (y,v),(x,u) = [axis(n,d) for n,d in zip(frame[1].shape,(dy,dx),strict=True)]
    def sample(a):
        out = np.zeros_like(a)
        out[v,u] = a[y,x]
        return out
    return tuple(sample(a) for a in frame)


def combine(direct,aligned,frame,shift,k):
    """Preserve the native inner contour. Invert the outer ray shift before comparing 3-D widths."""
    require(direct['facts']==aligned['facts'] and direct['points']==aligned['points'],'changed reference')
    native = np.asarray(direct['current']['facts']['xyz'],float).copy()
    outer = np.asarray(aligned['current']['facts']['xyz'],float)[:,0].copy()
    require(native.shape==(4,4,3) and outer.shape==(4,3) and np.isfinite(outer).all(),'invalid stations')
    outer[:,:2] -= outer[:,2:]*np.asarray(shift)/k[:2]
    for i in np.flatnonzero(outer[:,2]>0):
        u,v = np.rint(project(outer[i:i+1],k)[0]).astype(int)
        z = frame[1]
        if not (0<=v<z.shape[0] and 0<=u<z.shape[1] and z[v,u]>0 and abs(z[v,u]-outer[i,2])<=.003):
            outer[i] = 0.
    native[:,0] = outer
    return dict(facts=dict(xyz=native.tolist()))
