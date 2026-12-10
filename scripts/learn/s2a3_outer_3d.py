"""Five locally witnessed metric cross-sections of a simulation sheet, in camera space."""
import numpy as np
from scipy import ndimage

from s2a2_outer import compare, xyz


def _project(points,k):
    return np.array([(k[0]-1)/2,(k[1]-1)/2])-k[2]*points[...,:2]/points[...,2,None]


def _rays(uv,k):
    xy=(np.array([(k[0]-1)/2,(k[1]-1)/2])-uv)/k[2]
    return np.concatenate((xy,np.ones((*xy.shape[:-1],1))),axis=-1)


def _basis(points):
    ctr=points.mean(0);delta=points-ctr
    eig,vec=np.linalg.eigh(delta.T@delta/len(delta))
    n=vec[:,0];t=vec[:,2]
    if n@ctr>0:
        n=-n
    if t[np.argmax(abs(t))]<0:
        t=-t
    return ctr,t,np.cross(n,t),n,eig


def _plane(points):
    sample=points[::max(1,(len(points)+2047)//2048)]
    idx=np.random.default_rng(31017).integers(len(sample),size=(40,3))
    a,b,c=(sample[idx[:,j]] for j in range(3))
    normals=np.cross(b-a,c-a);length=np.linalg.norm(normals,axis=1)
    valid=length>1e-8
    if not valid.any():
        return None
    normals=normals[valid]/length[valid,None]
    dst=np.abs(sample@normals.T-np.sum(a[valid]*normals,axis=1))
    keep=dst<=.0015
    best=keep.sum(0).argmax();good=keep[:,best]
    if good.sum()<max(18,.55*len(sample)):
        return None
    ctr,_,_,normal,_=_basis(sample[good])
    return ctr,normal


def _shapes(mask,depth,k,ref):
    valid=mask&np.isfinite(depth)&(depth>0)&(depth<k[3]*.999)
    comp,count=ndimage.label(valid,structure=np.ones((3,3),bool))
    if not count:
        return [],{}
    counts=np.bincount(comp.ravel());counts[0]=0
    labels=np.argsort(-counts)[:12]
    labels=labels[(labels!=0)&(counts[labels]>=24*int(k[0]/640)**2)]
    if not len(labels):
        return [],{}
    y,x=np.nonzero(np.isin(comp,labels));lab=comp[y,x]
    points=xyz(x,y,depth[y,x],k);eligible=[];diag={}
    for j in labels:
        seed=points[lab==j];centre=np.median(seed,axis=0)
        if ref is not None and np.linalg.norm(centre-np.array(ref['centre']))>.035:
            continue
        model=_plane(seed)
        if model is None:
            continue
        pivot,n=model
        select=(abs((points-pivot)@n)<=.002)&(np.linalg.norm(points-centre,axis=1)<=.038)
        own=select&(lab==j)
        if not np.any(own) or np.percentile(np.linalg.norm(points[own]-centre,axis=1),95)>.023:
            continue
        candidate=points[select]
        if len(candidate)<60:
            continue
        centre3,t,a,n,ev=_basis(candidate)
        proj=candidate-centre3
        trim=abs(proj@n)<=.002
        if trim.sum()<max(60,.72*len(candidate)):
            continue
        candidate=candidate[trim];centre3,t,a,n,ev=_basis(candidate)
        xy=(candidate-centre3)@np.stack((t,a),axis=1)
        bounds=np.percentile(xy,[1,99],axis=0);extent=1000*(bounds[1]-bounds[0])
        diag[str(j)]=dict(plane_px=len(candidate),extent_mm=extent.tolist())
        if ev[2]<1.25*ev[1] or not (14<=extent[0]<=34 and 7<=extent[1]<=22):
            continue
        if ref is not None:
            if (np.linalg.norm(centre3-ref['centre'])>.004 or abs(t@ref['e_trans'])<np.cos(np.deg2rad(18))
                    or n@ref['e_norm']<np.cos(np.deg2rad(35))):
                continue
        eligible.append((len(candidate),centre3,t,a,n,bounds,extent))
    eligible.sort(key=lambda v:-v[0])
    return eligible,diag


def _endpoint(p,q,side,mat,z,k,n):
    # The line is only a search locus. Each boundary must have its own measured depth support.
    h,w=z.shape;scale=w//640
    d=q-p;norm=np.linalg.norm(d)
    if norm<1:
        return None
    across=d/norm*side
    steps=np.arange(-5,9,dtype=float)*scale
    uv=np.rint(p+steps[:,None]*across).astype(int)
    if np.any((uv[:,0]<8)|(uv[:,0]>=w-8)|(uv[:,1]<8)|(uv[:,1]>=h-8)):
        return None
    vals=z[uv[:,1],uv[:,0]]
    coloured=mat[uv[:,1],uv[:,0]]
    finite=np.isfinite(vals)&(vals>0)&(vals<=k[3])
    inside=(steps<0)&coloured&finite&(vals<.999*k[3])
    if inside.sum()<3:
        return None
    meas=xyz(uv[inside,0],uv[inside,1],vals[inside],k)
    off=meas@n;level=np.median(off)
    if np.median(abs(off-level))>.0015:
        return None
    ray=_rays(p,k);den=ray@n
    if abs(den)<.08:
        return None
    z_edge=level/den
    if not 0<z_edge<k[3]:
        return None
    ext=steps>=scale;far=finite&ext
    if (coloured&(steps>=2*scale)).any() or (far&(vals<z_edge-.001)).any() or (far&~coloured&(vals>=z_edge+.003)).sum()<2:
        return None
    return ray*z_edge


def _lines(mat,z,k,centre,t,a,n,stations,bounds):
    widths=[];support=[]
    for station in stations:
        values=[]
        for delta in (-.00030,0.,.00030):
            here=centre+(station+delta)*a
            xyz0=np.stack((here+(bounds[0]-.004)*t,here+(bounds[1]+.004)*t))
            ends=_project(xyz0,k);p,q=ends;dist=np.linalg.norm(q-p)
            if not 8<=dist<=k[0]:
                continue
            # Native half-pixel sampling of the projected 3D section. Intersecting just
            # the two outside silhouettes allows a completely unobserved central seam.
            uv=np.linspace(p,q,int(np.ceil(2*dist))+1)
            pix=np.rint(uv).astype(int);x,y=pix.T
            safe=(x>=8)&(x<k[0]-8)&(y>=8)&(y<k[1]-8)
            ids=np.flatnonzero(safe)
            if not len(ids):
                continue
            coloured=mat[y[ids],x[ids]]
            measured=z[y[ids],x[ids]]
            cam=_rays(uv[ids],k)*measured[:,None]
            good=coloured&np.isfinite(measured)&(measured>0)&(measured<.999*k[3])&(abs((cam-centre)@n)<=.002)
            hits=np.flatnonzero(good)
            if len(hits)<6:
                continue
            # Only extend a measured wing through contiguous material colour to its
            # optical edge (at most 1.25 mm in image scale), never across a dark hole.
            ends2=[]
            for j,sgn in ((hits[0],-1),(hits[-1],1)):
                limit=max(2,int(np.ceil(.00125*k[2]/measured[j]*2)))
                for _ in range(limit):
                    other=j+sgn
                    if not 0<=other<len(ids) or not coloured[other]:
                        break
                    j=other
                uv_edge=uv[ids[j]]+.25*sgn*(q-p)/dist
                ends2.append(_endpoint(uv_edge,uv_edge+q-p,sgn,mat,z,k,n))
            if any(e is None for e in ends2):
                continue
            l,r=ends2
            if (l-here)@t>=-.004 or (r-here)@t<=.004 or abs((r-l)@a)>.0015:
                continue
            values.append(float(1000*np.linalg.norm(r-l)))
        support.append(len(values))
        widths.append(float(np.median(values)) if len(values)>=2 else None)
    return widths,support


def observe(rgb,z,intr,reference=None):
    k=np.asarray(intr,float)
    if k.shape!=(4,) or not np.isfinite(k).all() or min(k)<=0 or tuple(k[:2]) not in ((640,480),(1280,960)):
        raise ValueError('unregistered camera')
    w,h=map(int,k[:2])
    if rgb.dtype!=np.uint8 or rgb.shape!=(h,w,3) or z.shape!=(h,w):
        raise ValueError('wrong sensor shape')
    out=dict(intrinsics=k.tolist(),reason=None,widths_mm=[None]*5)
    if reference is not None and (reference['intrinsics']!=out['intrinsics'] or reference['reason'] is not None):
        return dict(out,reason='invalid_reference')
    r,g,b=np.moveaxis(rgb.astype(np.int32),2,0)
    mat=(r>=34)&(100*r>=120*g)&(100*r>=113*b)&(r-np.minimum(b,g)>=15)&(100*b>=76*g)&(100*g>=62*b)
    # Keep the original frame; enforce margin at actual boundaries rather than cropping to a work ROI.
    mat[:8]=False;mat[-8:]=False;mat[:,:8]=False;mat[:,-8:]=False
    shapes,diagnostic=_shapes(mat,z,k,reference)
    out['candidate_geometry']=diagnostic
    if not shapes:
        return dict(out,reason='no_qualified_3d_sheet')
    _,centre,t,a,n,bounds,extent=shapes[0]
    if any(np.linalg.norm(candidate[1]-centre)>.005 for candidate in shapes[1:]):
        return dict(out,reason='ambiguous_3d_sheet')
    if reference is None:
        stations=bounds[0,1]+(bounds[1,1]-bounds[0,1])*np.array([.20,.35,.50,.65,.80])
        lateral=bounds[:,0]
    else:
        # Keep the I0 axial coordinates: intersect each registered axial plane with
        # the current observed surface, not with an invented material row.
        axis=np.array(reference['e_axial'])
        t=np.cross(axis,n);t/=np.linalg.norm(t)
        if t@reference['e_trans']<0:
            t=-t
        a=np.cross(n,t)
        denom=axis@a
        if abs(denom)<.8:
            return dict(out,reason='unmatched_3d_section')
        stations=(np.asarray(reference['stations_m'])+(np.array(reference['centre'])-centre)@axis)/denom
        lateral=np.array([-1,1])*extent[0]*.0005
    widths,support=_lines(mat,z,k,centre,t,a,n,stations,lateral)
    return dict(out,reason=None if sum(x is not None for x in widths)>=3 else 'insufficient_bilateral_3d_edges',
        widths_mm=widths,lines_supported=support,centre=centre.tolist(),e_trans=t.tolist(),e_axial=a.tolist(),
        e_norm=n.tolist(),extent_mm=extent.tolist(),stations_m=stations.tolist())
