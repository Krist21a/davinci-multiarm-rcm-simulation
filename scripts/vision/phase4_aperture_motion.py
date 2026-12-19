"""Image-only transverse displacement of the natural opening and visible left free corner.

These observations are not point identities. In particular no exposed lip certifies
motion, retention or slip of the hidden right jaw.
"""
import numpy as np

from phase4_plain_read import face,wall
from phase4_open_visible_entry import metal
from phase4_transverse_observer import corner,require

LEVELS = (1.5,2.,2.5,3.)
OFFSETS = np.linspace(-3.,3.,601)


def transect(rgb,z,xy,depth):
    """Bracket one continuous, deeper recess between two visible banks, in native pixels."""
    require(xy.shape==(len(OFFSETS),2) and np.isfinite(xy).all() and
            depth.shape==OFFSETS.shape and np.isfinite(depth).all() and np.all(depth>0.))
    pixels = np.rint(xy).astype(int)
    if np.any(pixels<0) or np.any(pixels>=np.asarray(z.shape[::-1])):
        return None
    runs = np.r_[0,np.flatnonzero(np.any(np.diff(pixels,axis=0),axis=1))+1,len(pixels)]
    x,y = pixels[runs[:-1]].T
    colours = rgb[y,x][None,...]
    cloth = (face(colours)|wall(colours))[0]
    # Require direct evidence of both boundaries. A clipped edge, metal or dropout
    # cannot create a new opening.
    if not (cloth[0] and cloth[-1]) or metal(colours).any():
        return None
    start = np.flatnonzero(cloth[:-1]!=cloth[1:])+1
    if len(start)!=2:
        return None
    i,j = map(int,start)
    if i<3 or j-i<3 or len(cloth)-j<3:
        return None
    usable = np.isfinite(z[y,x])&(z[y,x]>0.)
    residual = z[y,x]-depth[runs[:-1]]
    both = np.r_[i-3:i,j:j+3]
    if (not usable[both].all() or np.any(abs(residual[both])>.003)
            or not usable[i:j].all() or not np.all(residual[i:j]>.005)):
        return None
    left,right = [float(np.mean(OFFSETS[runs[q]-1:runs[q]+1])) for q in (i,j)]
    return dict(left=left,right=right,width=right-left,
                banks=pixels[runs[[i-1,j]]].tolist(),background=j-i)


def observe(image,front,u,v,k,centre):
    """The only inputs are native images, optical calibration and visible reference landmarks."""
    rgb,z = image
    require(z.ndim==2 and rgb.shape==(*z.shape,3) and rgb.dtype==np.uint8 and z.dtype==np.float32
            and np.shape(k)==(4,) and np.isfinite(k).all() and min(k[:2])>0.
            and np.shape(centre)==(2,) and np.isfinite(centre).all())
    front,u,v = np.asarray([front,u,v],float)
    require(front.shape==(3,) and np.isfinite([front,u,v]).all() and .01<front[2]<.30
            and np.allclose(np.array([u,v])@np.array([u,v]).T,np.eye(2),rtol=0.,atol=1.e-6))
    sections = []
    for t in LEVELS:
        points = front+.001*(OFFSETS[:,None]*u+t*v)
        xy = k[2:]-k[:2]*points[:,:2]/points[:,2:]
        sections.append(transect(rgb,z,xy,points[:,2]))
    return dict(sections=sections,corner=corner(image,centre))


def difference(before,after,u,k):
    """Compare the same optical levels, never extrapolate through a missing bank."""
    require(len(before['sections'])==len(after['sections'])==len(LEVELS))
    rows = [(i,x,y) for i,(x,y) in enumerate(zip(before['sections'],after['sections'],strict=True))
            if x is not None and y is not None]
    result = dict(levels=[i for i,_,_ in rows],corner_mm=None,opening_mm=None,
                  left_mm=None,right_mm=None,scatter_mm=None)
    a,b = before['corner'],after['corner']
    if a and b:
        uv = np.subtract(b['uv'],a['uv'])
        result['corner_mm'] = float(-1000.*a['z']*(uv/k[:2])@u[:2])
    if len(rows)<3 or any(len({tuple(w['banks'][side]) for w in shots})!=len(rows)
                          for shots in zip(*[(x,y) for _,x,y in rows]) for side in range(2)):
        return result
    deltas = np.array([[y[k]-x[k] for k in ('left','right','width')] for _,x,y in rows])
    require(np.isfinite(deltas).all() and np.allclose(deltas[:,1]-deltas[:,0],deltas[:,2],atol=1.e-9))
    medians = np.median(deltas,axis=0)
    scatter = np.median(abs(deltas-medians),axis=0)
    result['scatter_mm'] = scatter.tolist()
    if max(scatter)<=.15:
        result.update(zip(('left_mm','right_mm','opening_mm'),medians.tolist(),strict=True))
    return result
