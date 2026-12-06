import math
import numpy as np
from scipy import ndimage


def _station_depth(offset_px,depth):
    d = np.asarray(depth,dtype=float)
    u = np.asarray(offset_px,dtype=float)
    if len(d)<5 or u.shape!=(len(d),2) or not np.isfinite(u).all() or not np.isfinite(d).all() or np.any(d<=0):
        return None
    med = np.median(d)
    near = abs(d-med)<=.003
    A = np.column_stack((u,np.ones(len(u))))
    def solve(use):
        if use.sum()<5:
            return None
        beta,_,rank,s = np.linalg.lstsq(A[use],1/d[use],rcond=None)
        if rank!=3 or s[-1]<1e-4*s[0] or beta[-1]<=0:
            return None
        inv = A@beta
        if not np.isfinite(inv).all() or np.any(inv<=0):
            return None
        return 1/beta[-1],d-1/inv
    fit = solve(near)
    if fit is None:
        return None
    err = fit[1]
    bias = np.median(err[near])
    mad = np.median(abs(err[near]-bias))
    keep = near&(abs(err-bias)<=max(.0001,min(.003,3*1.4826*mad)))
    fit = fit if np.array_equal(keep,near) else solve(keep)
    if fit is None:
        return None
    value,res = fit
    if (abs(value-med)>.003 or np.median(abs(res-np.median(res)))>.0015 or
        np.median(abs(res[keep]-np.median(res[keep])))>.0015 or np.sum(keep&(abs(res)<=.003))<5):
        return None
    return value,float(np.median(abs(err[keep])))*1000,float(keep.mean())


def planes_with_quality(mask,z,xy,k,valid):
    out = np.full((*xy.shape[:-1],3),np.nan)
    quality = np.full((*xy.shape[:-1],2),np.nan)
    rad = max(1,round(6*float(k[0])/457.2))
    interiors=ndimage.binary_erosion(np.stack((mask==2,mask==3)), structure=ndimage.generate_binary_structure(2,1)[None,:,:])
    for bank in range(2):
        interior=interiors[bank]
        for i in np.flatnonzero(valid):
            p = xy[i,bank]
            if not np.isfinite(p).all():
                continue
            x,y = np.rint(p).astype(int)
            x0,y0 = max(0,x-rad),max(0,y-rad)
            sub = np.s_[y0:y+rad+1,x0:x+rad+1]
            depth = z[sub]
            yy,xx = np.mgrid[y0:y0+depth.shape[0],x0:x0+depth.shape[1]]
            use = interior[sub]&(depth>0)&np.isfinite(depth)&((xx-p[0])**2+(yy-p[1])**2<=rad**2)
            val = _station_depth(np.column_stack((xx[use]-p[0],yy[use]-p[1])),depth[use])
            if val is not None:
                value,residual,fraction=val
                out[i,bank] = np.r_[(k[2:]-p)/k[:2],1.]*value
                quality[i,bank]=residual,fraction
    both=np.isfinite(out).all((1,2))
    if not both.any():
        return out,None
    q=quality[both]
    return out,(float(np.median(q[:,:,0])),float(np.mean(q[:,:,1])))


def bank_neighborhoods(mask,r):
    rad=math.ceil(math.sqrt(2)*r);y,x=np.ogrid[-rad:rad+1,-rad:rad+1];kernel=(x*x+y*y<=2*r*r)
    return np.stack([ndimage.binary_dilation(mask==b,structure=kernel) for b in (2,3)])
