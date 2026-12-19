"""Passive optical states for a plain sheet. No commands, true spans, timing or stage labels."""
import numpy as np

import phase4_aperture_motion as direct
from phase4_aperture_motion import face,require,corner,LEVELS,OFFSETS

UNKNOWN = 'unresolved'


def skin(xyz,rgb,k,normal,half_mm):
    """Predict depth at each illuminated face using the loaded optical midplane and rim width."""
    require(.15<half_mm<.45 and np.isfinite(half_mm) and xyz.shape==(len(OFFSETS),3)
            and np.isfinite(xyz).all() and (xyz[:,2]>0.).all())
    rays = xyz/xyz[:,2:]
    xy = k[2:]-k[:2]*rays[:,:2]
    pixels = np.rint(xy).astype(int)
    if np.any(pixels<0) or np.any(pixels>=np.asarray(rgb.shape[1::-1])):
        return None
    visible = face(rgb[pixels[:,1],pixels[:,0]][None])[0]
    component = rays@normal
    if np.min(component)<=.15:
        return None
    # Preserve the original depth test on the wall and on the full background recess.
    depth = xyz[:,2]-.001*half_mm*visible/component
    return xy,depth


def observe(image,front,u,v,k,centre,half_mm):
    """Compare at identical native pixels. No retry, relabeling or substitution of missing ranges."""
    rgb,z = image
    require(z.ndim==2 and z.dtype==np.float32 and rgb.shape==(*z.shape,3) and rgb.dtype==np.uint8
            and np.shape(k)==(4,) and np.isfinite(k).all() and min(k[:2])>0.
            and np.shape(centre)==(2,) and np.isfinite(centre).all()
            and np.shape(front)==(3,) and .01<front[2]<.30)
    normal = np.cross(u,v)
    basis = np.asarray([u,v,normal],float)
    require(basis.shape==(3,3) and np.isfinite(basis).all()
            and np.allclose(basis@basis.T,np.eye(3),atol=1.e-6,rtol=0.))
    sections = []
    for t in LEVELS:
        xyz = front+.001*(OFFSETS[:,None]*u+t*v)
        profile = skin(xyz,rgb,k,normal,half_mm)
        sections.append(None if profile is None else direct.transect(rgb,z,*profile))
    return dict(sections=sections,corner=corner(image,centre))


def classify(delta,jaw_mm):
    """Separate jaw-correlated motion, opening at rest and quiet evidence; never grant HOLD."""
    j,c = jaw_mm,delta['corner_mm']
    left,right,gap = (delta[k] for k in ('left_mm','right_mm','opening_mm'))
    scatter = delta['scatter_mm']
    levels = delta['levels']
    if (any(x is None for x in (j,c,left,right,gap)) or scatter is None or len(levels)<3
            or levels!=sorted(set(levels)) or not set(levels)<=set(range(len(LEVELS)))):
        return UNKNOWN
    if (len(scatter)!=3 or not np.isfinite([j,c,left,right,gap,*scatter]).all()
            or min(scatter)<0. or max(scatter)>.15 or abs(j-c)>.30):
        return UNKNOWN
    dl,dr,dg = scatter
    if j>.12 and c>.12 and gap+dg<0.:
        return 'inward'
    if j<-.12 and c<-.12 and gap-dg>0.:
        return 'outward'
    if abs(j)<=.12:
        if left+dl<0. and right-dr>0. and gap-dg>.12:
            return 'opening'
        if abs(c)<=.12 and abs(gap)+dg<=.12:
            return 'quiet'
    return UNKNOWN


def measure(a,b,u,k,track,ids):
    """Frame identity and the independent jaw measurement are compulsory for every state."""
    require(len(ids)==2 and len(set(ids))==2 and all(type(t) is str and len(t)==64 for t in ids))
    delta = direct.difference(a,b,u,k)
    jaw = None
    if track and a['corner'] and track['valid']:
        v = np.asarray(track['forward']['uv'],float)
        require(v.shape==(2,) and np.isfinite(v).all() and 0.<=track['cycle_hd']<=1.5)
        jaw = float(-1000.*a['corner']['z']*(v/k[:2])@u[:2])
    return dict(delta=delta,jaw_mm=jaw,state=classify(delta,jaw),ids=ids)
