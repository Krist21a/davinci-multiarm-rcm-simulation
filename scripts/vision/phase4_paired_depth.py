"""Single-pair surface refits at fixed, prevalidated HD rays. No pose or motion input."""
import numpy as np
from scipy import ndimage

from phase4_plain_read import face,require
from s1b_planes_v4 import station_depth

MODES = ('native','shared')
SCALES = (1,2)
COLUMNS = (0,2)


def sample(image,xyz,k,radius):
    """Use native pixels only. Subpixel offsets retain each exposure's own optical centre."""
    rgb,z = image
    point = k[2:]-k[:2]*xyz[:2]/xyz[2]
    x,y = np.rint(point).astype(int)
    r = radius
    if min(x,y,z.shape[1]-1-x,z.shape[0]-1-y)<=r:
        return None
    area = np.s_[y-r-1:y+r+2,x-r-1:x+r+2]
    patch = z[area]
    mask = face(rgb[area])&np.isfinite(patch)&(patch>0.)
    if not mask[r+1,r+1]:
        return None
    inner = ndimage.binary_erosion(mask)[1:-1,1:-1]
    v,u = np.mgrid[-r:r+1,-r:r+1]
    dx,dy = u+x-point[0],v+y-point[1]
    return dict(z=patch[1:-1,1:-1],dx=dx,dy=dy,centre=patch[r+1,r+1],
                valid=inner&(dx*dx+dy*dy<=r*r),fold=(u%2)+2*(v%2))


def fit(s,valid):
    xy = np.column_stack((s['dx'][valid],s['dy'][valid]))
    depth = station_depth(xy,s['z'][valid])
    if depth is None or abs(depth-s['centre'])>.003:
        return None
    return float(depth)


def refit(pair,xyz,k,radius):
    samples = [sample(f,x,k,radius) for f,x in zip(pair,xyz,strict=True)]
    if any(s is None for s in samples):
        return None
    common = samples[0]['valid'] & samples[1]['valid']
    out = dict(pixels=[int(s['valid'].sum()) for s in samples],overlap=int(common.sum()))
    for mode in MODES:
        masks = [s['valid'] if mode=='native' else common for s in samples]
        depths = [fit(s,v) for s,v in zip(samples,masks,strict=True)]
        out[mode] = None
        if None in depths:
            continue
        # Four disjoint spatial phases measure within-frame sampling sensitivity only.
        splits = []
        for i in range(4):
            z = [fit(s,v&(s['fold']==i)) for s,v in zip(samples,masks,strict=True)]
            if None not in z:
                splits.append(1000.*(z[1]-z[0]))
        out[mode] = dict(z=depths,phases=len(splits),
            range_mm=float(np.ptp(splits)) if len(splits)==4 else None)
    return out


def measure(pair,anchor,current,rows,k):
    xyz = np.array([anchor,current],float)
    k = np.asarray(k,float)
    require(xyz.shape==(2,4,4,3) and np.isfinite(xyz).all() and (xyz[:,:,:,2]>=0.).all()
            and k.shape==(4,) and np.isfinite(k).all() and min(k[:2])>0.
            and 3<=len(rows)<=4 and rows==sorted(set(rows)) and set(rows)<=set(range(4,8)))
    require(len(pair)==2 and all(rgb.shape==(*z.shape,3) and rgb.dtype==np.uint8
            and z.ndim==2 and np.issubdtype(z.dtype,np.floating) for rgb,z in pair)
            and pair[0][1].shape==pair[1][1].shape)
    results = {}
    for scale in SCALES:
        radius = round(6.*k[0]/(457.2*scale))
        require(radius>=4)
        result = results[str(scale)] = {}
        for row in rows:
            for col in COLUMNS:
                rays = xyz[:,row-4,col]
                require((rays[:,2]>0.).all())
                result[f'{row}/{col}'] = refit(pair,rays,k,radius)
    return results


def replace(anchor,current,rows,records,mode,columns):
    """No recovered rows, changed rays, partial column replacement or depth imputation."""
    require(mode in MODES and tuple(columns) in ((0,),(2,),COLUMNS))
    xyz = np.array([anchor,current],float)
    for row in rows:
        for col in columns:
            rec = records[f'{row}/{col}']
            if rec is None or rec[mode] is None:
                return None
            old = xyz[:,row-4,col]
            z = np.asarray(rec[mode]['z'])
            require(z.shape==(2,) and np.isfinite(z).all() and (z>0.).all() and (old[:,2]>0.).all())
            old *= (z/old[:,2])[:,None]
    return xyz
