"""Metric silhouette transects of a non-anatomical sheet. No controller or scorer inputs."""
import numpy as np
from scipy import ndimage


def _colours(rgb):
    r,g,b=np.moveaxis(np.asarray(rgb,dtype=np.int16),2,0)
    i=np.rint((r-32)/48).astype(np.int16)
    ink=np.zeros(r.shape,dtype=bool)
    for hi,lo in ((g,b),(b,g)):
        k=np.rint((lo-35)/46).astype(np.int16)
        ink|=(abs(hi-235)<=6)&(abs(r-32-48*i)<=6)&(abs(lo-35-46*k)<=6)&(i>=0)&(i<4)&(k>=0)&(i+4*k<=12)
    marker=(r==0)&(b==0)&(g>=40)
    for a,c,d in ((0,255,255),(255,255,0),(255,0,255)):
        # Limit the squared distance calculation to values that cannot overflow int16.
        dr,dg,db=(np.minimum(abs(y-x),60).astype(np.int32) for y,x in ((r,a),(g,c),(b,d)))
        marker|=dr*dr+dg*dg+db*db<3600
    return ink,marker


def colour_counts(rgb):
    a,b=_colours(rgb)
    return dict(ink_px=int(a.sum()),marker_colour_px=int(b.sum()))


def sanitize(rgb,z):
    a,b=_colours(rgb)
    mask=ndimage.binary_dilation(a|b,iterations=2)
    im=rgb.copy();depth=z.copy()
    im[mask]=0;depth[mask]=0
    post=colour_counts(im)
    if any(post.values()):
        raise ValueError('forbidden colour remained')
    return im,depth,dict(before=dict(ink_px=int(a.sum()),marker_colour_px=int(b.sum())),
                         after=post,erased_px=int(mask.sum()))


def xyz(u,v,z,intr):
    w,h,f,_=intr
    return np.stack(((w/2-.5-u)*z/f,(h/2-.5-v)*z/f,z),axis=-1)


def _failed(intr,reason):
    return dict(intrinsics=list(map(float,intr)),reason=reason,widths_mm=[None]*5)


def _edge(im,z,u,v,direction,step,far):
    # Optical edge first, then require supported interior surface and visible exterior.
    # Missing depth just outside a silhouette is common; it is never our background witness.
    def sample(offset):
        x=np.rint(u+direction[0]*offset).astype(int)
        y=np.rint(v+direction[1]*offset).astype(int)
        if np.any((x<0)|(y<0)|(x>=z.shape[1])|(y>=z.shape[0])):
            return None
        return x,y,z[y,x],im[y,x]
    inside=sample(-np.arange(1,6)*step)
    outside=sample(np.arange(1,8)*step)
    if inside is None or outside is None:
        return None
    x,y,zi,material=inside
    good=material&np.isfinite(zi)&(zi>0)&(zi<far*.999)
    if good.sum()<3:
        return None
    plane=float(np.median(zi[good]))
    if np.median(abs(zi[good]-plane))>.0015:
        return None
    _,_,zo,more=outside
    seen=np.isfinite(zo)&(zo>0)&(zo<=far)
    if more[1:].any() or (seen&(zo<plane-.001)).any() or (seen&~more&(zo>=plane+.003)).sum()<2:
        return None
    # Project the verified subpixel colour boundary using local inboard measured depth.
    return u,v,plane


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
    r,g,b=np.moveaxis(rgb[oy:H-oy,ox:W-ox].astype(np.int16),2,0)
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


def compare(ref,cur):
    pairs=[a-b if a is not None and b is not None else None for a,b in zip(ref['widths_mm'],cur['widths_mm'],strict=True)]
    vals=[x for x in pairs if x is not None and np.isfinite(x)]
    e=mad=None;action='missing'
    if ref['intrinsics']==cur['intrinsics'] and ref['reason'] is None and cur['reason'] is None and len(vals)>=3:
        e=float(np.median(vals));mad=float(np.median(abs(np.array(vals)-e)))
        action='dispersion' if mad>.15 else 'would_pull' if e>.12 else 'overstretch_veto' if e<-.12 else 'in_band'
    return dict(action=action,e_out_mm=e,mad_out_mm=mad,paired_width_deltas_mm=pairs,usable=action not in ('missing','dispersion'))
