"""Re-read an unprinted sheet tip and surface at native scale. Diagnostic only."""
import numpy as np
from scipy import ndimage

import phase4_transverse_observer as original
from phase4_transverse_observer import local,require
from phase4_transverse_channel import K

# Compare the stock four-scanline median with two independently fitted contour intersections.
HEIGHTS = (4,8,12)
RADII = (round(6*K[0]/457.2),round(3*K[0]/457.2),round(1.5*K[0]/457.2))
METHODS = ('bearing','depth','joint','spatial')


def apex(frame,tip,height):
    """Fit the two exposed borders locally. Do not extrapolate through holes or jaw pixels."""
    require(height in HEIGHTS)
    if height==4:
        return np.asarray(tip['uv'],float)
    rgb,z = frame
    x,y = np.rint(tip['uv']).astype(int)
    r = local.RADIUS
    if min(x,y,z.shape[0]-1-y,z.shape[1]-1-x)<r:
        return None
    region = np.s_[y-r:y+r+1,x-r:x+r+1]
    labels,_ = ndimage.label(local.face(rgb[region]))
    ids = labels[r-3:r+4,r-3:r+4]
    found = np.unique(ids[ids>0])
    if len(found)!=1:
        return None
    mask = labels==found[0]
    top = int(np.where(mask)[0].min())
    if abs(top-r)>4:
        return None
    edges = []
    for i in range(top,top+height):
        row = np.flatnonzero(mask[i])
        if not len(row) or row[-1]-row[0]+1!=len(row) or row[0]==0 or row[-1]==2*r:
            return None
        edges.append([row[0]-.5-r,row[-1]+.5-r])
    design = np.column_stack((np.arange(height),np.ones(height)))
    fit = np.linalg.lstsq(design,edges,rcond=None)[0]
    slope,offset = fit
    if not slope[0]<0.<slope[1] or np.max(np.abs(design@fit-edges))>2.:
        return None
    dy = (offset[0]-offset[1])/(slope[1]-slope[0])
    if abs(dy)>4.:
        return None
    return np.array([x+offset[0]+dy*slope[0],y+top-r+dy])


def lift(frame,p,r):
    """Fit at the actual optical ray using the existing robust inverse-depth solver."""
    require(r in RADII)
    if r==RADII[0]:
        return local.lift(frame,p,K)
    rgb,z = frame
    x,y = np.rint(p).astype(int)
    if min(x,y,z.shape[1]-1-x,z.shape[0]-1-y)<r:
        return None
    sl = np.s_[y-r:y+r+1,x-r:x+r+1]
    patch = z[sl]
    skin = local.face(rgb[sl])&(patch>0.)&np.isfinite(patch)
    if not skin[r,r]:
        return None
    v,u = np.mgrid[-r:r+1,-r:r+1]
    dx,dy = x+u-p[0],y+v-p[1]
    ok = ndimage.binary_erosion(skin)&(dx*dx+dy*dy<=r*r)
    estimate = local.station_depth(np.column_stack((dx[ok],dy[ok])),patch[ok])
    if estimate is None or abs(estimate-patch[r,r])>.003:
        return None
    return np.r_[(K[2:]-p)/K[:2],1.]*estimate


def points(frame,anchor,delta,radius):
    xyz = np.zeros_like(anchor)
    xyz[:,2] = anchor[:,2]
    if delta is not None and np.max(abs(delta))<local.SEARCH:
        for i in np.flatnonzero(anchor[:,0,2]>0.):
            p = local.rays(anchor[i:i+1,0],K)[0]+delta
            value = lift(frame,p,radius)
            if value is not None:
                xyz[i,0] = value
    return xyz


def envelope(cases,mode):
    """Compare the same original rows in every requested variation. No row imputation."""
    require(mode in METHODS)
    use = [v for v in cases if (mode!='depth' or v['height']==4)
           and (mode!='bearing' or v['radius']==RADII[0])]
    expected = len(HEIGHTS if mode!='depth' else [4])*len(RADII if mode!='bearing' else [RADII[0]])
    require(len(use)==expected and len({(v['height'],v['radius']) for v in use})==expected)
    keys = ('u','chord','norm') if mode=='spatial' else ('u','chord')
    rows = sorted(set.intersection(*(set(v['rows']) for v in use)))
    if len(rows)<3:
        return dict(rows=rows,label='unknown',reason='support',bounds=None)
    medians = []
    for v in use:
        for key in keys:
            x = [v[key][v['rows'].index(i)] for i in rows]
            require(np.isfinite(x).all())
            centre = float(np.median(x))
            if np.median(abs(np.subtract(x,centre)))>.15:
                return dict(rows=rows,label='unknown',reason='dispersion',bounds=None)
            medians.append(centre)
    lo,hi = min(medians),max(medians)
    labels = {original.action(v) for v in medians}
    ok = len(labels)==1 and hi-lo<=.15
    return dict(rows=rows,label=original.action(lo) if ok else 'unknown',
                reason='stable' if ok else 'disagree',bounds=[lo,hi])


def evaluate(ref,now,anchor,current,u,chord,obs):
    require(all(len(f)==2 and f[0].shape==f[1].shape+(3,) and np.isfinite(f[1]).all()
                for f in (ref,now)))
    a,b = np.array(anchor,float),np.array(current,float)
    require(a.shape==b.shape==(4,4,3) and np.isfinite([a,b]).all()
            and original.unit(u)@original.unit(chord)>=np.cos(np.deg2rad(2.)))
    rows = np.flatnonzero(a[:,0,2]>0.)
    require(len(rows)>=3)
    centre = np.median(local.rays(a[rows,0],K),axis=0)
    tips = [original.corner(f,centre) for f in (ref,now)]
    require(tips==obs['corners'] and all(tips))
    base = {r:points(ref,a,np.zeros(2),r) for r in RADII}
    cases = []
    for h in HEIGHTS:
        x,y = [apex(f,t,h) for f,t in zip((ref,now),tips,strict=True)]
        delta = y-x if x is not None and y is not None else None
        for r in RADII:
            before = base[r].copy()
            after = points(now,a,delta,r)
            after[:,2] = b[:,2]
            missing = (before[:,0,2]<=0.)|(after[:,0,2]<=0.)
            before[missing,0] = after[missing,0] = 0.
            if h==4 and r==RADII[0]:
                require(np.array_equal(before,obs['reference']) and np.array_equal(after,obs['current'])
                        and original.span(before,after,u)==obs['corner']
                        and original.span(before,after,chord)==obs['chord'])
            v = np.array([1000.*(p[:,2]-p[:,0]) for p in (before,after)])
            measures = dict(u=v@u,chord=v@chord,norm=np.linalg.norm(v,axis=-1))
            visible = ~missing&(before[:,2,2]>0.)&(after[:,2,2]>0.)
            for z in measures.values():
                visible &= ((z>=8.)&(z<=18.)).all(axis=0)
            cases.append(dict(height=h,radius=r,rows=(np.flatnonzero(visible)+4).tolist(),
                              shift=None if delta is None else delta.tolist(),
                              **{k:(z[0]-z[1])[visible].tolist() for k,z in measures.items()}))
    return dict(cases=cases,methods={k:envelope(cases,k) for k in METHODS},authority=False)
