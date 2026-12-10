"""Exact registered observer with widened integer products for the RGB predicate."""
import numpy as np
from scipy import ndimage

from s2a2_outer import _edge, _failed, colour_counts, compare, sanitize, xyz


def observe(rgb,decoded_z_m,intr,reference=None):
    intr=np.asarray(intr,dtype=float)
    if intr.shape!=(4,) or not np.isfinite(intr).all() or min(intr)<=0:
        raise ValueError('invalid intrinsics')
    w,h,f,far=intr;W,H=int(w),int(h)
    if (w,h) not in ((640,480),(1280,960)) or rgb.dtype!=np.uint8 or rgb.shape!=(H,W,3) or decoded_z_m.shape!=(H,W):
        raise ValueError('unregistered optical packet')
    if reference is not None and (reference['intrinsics']!=intr.tolist() or reference['reason'] is not None):
        return _failed(intr,'invalid_reference')
    ox,oy=W//4,H//4
    r,g,b=np.moveaxis(rgb[oy:H-oy,ox:W-ox].astype(np.int32),2,0)
    mat=(100*r>=120*b)&(1000*b>=1025*g)&(r-b>=12)&(b-g>=2)
    step=W//640
    closed=ndimage.binary_closing(mat,iterations=step)
    labels,n=ndimage.label(closed,structure=np.ones((3,3),bool))
    if not n:
        return _failed(intr,'no_material')
    sizes=np.bincount(labels.ravel());winner=1+sizes[1:].argmax()
    region=labels==winner
    supported=region&mat
    y,x=np.nonzero(supported)
    if len(x)<80*step**2 or min(x.min(),y.min(),mat.shape[1]-1-x.max(),mat.shape[0]-1-y.max())<=step+1:
        return _failed(intr,'small_or_clipped')
    uv=np.column_stack((x,y));centre=uv.mean(0)
    eigen,vec=np.linalg.eigh(np.cov(uv.T))
    if eigen[1]<1.35*max(eigen[0],1e-9):
        return _failed(intr,'ambiguous_sheet_axis')
    trans=vec[:,1]
    if trans[0]<0:
        trans=-trans
    axial=np.array([-trans[1],trans[0]])
    depth=decoded_z_m[oy:H-oy,ox:W-ox]
    z=depth[y,x];valid=np.isfinite(z)&(z>0)&(z<far*.999)
    if valid.sum()<40*step**2:
        return _failed(intr,'no_surface_depth')
    z0=float(np.median(z[valid]))
    if reference is not None:
        axis=np.array(reference['transverse'])
        if abs(trans@axis)<np.cos(np.deg2rad(18)) or np.linalg.norm(centre-reference['centre'])*z0/f>.004:
            return _failed(intr,'unmatched_view')
        trans=axis;axial=np.array([-axis[1],axis[0]])
    along=uv@axial;across=uv@trans
    lo,hi=np.percentile(along,[2,98]);span=np.ptp(np.percentile(across,[2,98]))
    if not (12<=1000*span*z0/f<=38 and 5<=1000*(hi-lo)*z0/f<=24):
        return _failed(intr,'implausible_sheet_extent')
    positions=(lo+(hi-lo)*np.array([.2,.35,.5,.65,.8]) if reference is None else reference['positions'])
    widths=[]
    for p in positions:
        lines=[]
        for shift in (-step,0,step):
            orig=(p+shift)*axial
            t=np.arange(np.floor(across.min())-8,np.ceil(across.max())+9)
            coords=orig+t[:,None]*trans
            ix,iy=np.rint(coords).astype(int).T
            in_roi=(ix>=0)&(iy>=0)&(ix<mat.shape[1])&(iy<mat.shape[0])
            ids=np.flatnonzero(in_roi)
            valid_ids=ids[supported[iy[ids],ix[ids]]]
            if len(valid_ids)<10 or len(valid_ids)<.70*(1+np.ptp(valid_ids)):
                continue
            points=[]
            for index,sign in ((valid_ids[0],-1),(valid_ids[-1],1)):
                end=coords[index]+sign*.5*trans
                got=_edge(mat,depth,*end,sign*trans,step,far)
                if got is not None:
                    u,v,d=got
                    points.append(xyz(u+ox,v+oy,d,intr))
            if len(points)==2:
                lines.append(float(1000*np.linalg.norm(points[1]-points[0])))
        widths.append(float(np.median(lines)) if len(lines)>=2 else None)
    return dict(intrinsics=intr.tolist(),reason=None if sum(y is not None for y in widths)>=3 else 'insufficient_visible_edges',
                widths_mm=widths,centre=centre.tolist(),transverse=trans.tolist(),positions=list(map(float,positions)))
