"""Scorer-only interventions for the paired D_train diagnostic. No model or sensor writes."""
from collections import Counter
import math

import numpy as np
from scipy import ndimage
import torch

import calibrate_conformal_stage1_v2 as cal


def stats(values):
    x = np.asarray(values,dtype=float)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite observation')
    keys = ('min','p10','p50','p90','max')
    return dict(n=int(x.size),**dict(zip(keys,np.percentile(x,[0,10,50,90,100]).tolist() if x.size
                                         else [None]*5,strict=True)))


def rate(p,n):
    return dict(count=int(p),denominator=int(n),fraction=float(p/n) if n else None)


def normal_angle(dx,dy,ray):
    n = np.cross(dx,dy)
    length = np.linalg.norm(n,axis=2)
    cos = np.abs((n*ray).sum(2))/np.maximum(length*np.linalg.norm(ray,axis=2),1e-12)
    return length>1e-12,cos<math.cos(math.radians(70))


def attribute(rgb,raw,intr,crop,stream_valid):
    """Exact native stencil on a halo; safe counterfactual never invents a missing normal."""
    y,x = (s.start for s in crop)
    h,w = stream_valid.shape
    region = np.s_[y-2:y+h+2,x-2:x+w+2]
    d = raw[region].astype(float)
    ok = np.isfinite(d)&(d>0)&(d<=intr[3])
    d = np.where(ok,d,0.)
    jump = np.zeros(d.shape,bool)
    hx,hy = np.abs(np.diff(d,axis=1))>.003,np.abs(np.diff(d,axis=0))>.003
    jump[:,:-1] |= hx
    jump[:,1:] |= hx
    jump[:-1] |= hy
    jump[1:] |= hy
    yy,xx = np.mgrid[y-2:y+h+2,x-2:x+w+2]
    ray = np.stack(((intr[0]/2-xx-.5)/intr[2],(intr[1]/2-yy-.5)/intr[2],np.ones_like(d)),2)
    xyz = ray*d[...,None]
    c,l,r,u,b = (np.s_[2:-2,2:-2],np.s_[2:-2,1:-3],np.s_[2:-2,3:-1],
                 np.s_[1:-3,2:-2],np.s_[3:-1,2:-2])
    dx,dy = (xyz[r]-xyz[l])/2,(xyz[b]-xyz[u])/2
    finite,steep = normal_angle(dx,dy,ray[c])
    grazing = ok[c]&~jump[c]&ok[l]&ok[r]&ok[u]&ok[b]&finite&steep
    safe = ok&~jump
    def sided(neg,pos,central):
        return np.where((safe[neg]&safe[pos])[...,None],central,
                        np.where(safe[pos][...,None],xyz[pos]-xyz[c],xyz[c]-xyz[neg]))
    finite2,steep2 = normal_angle(sided(l,r,dx),sided(u,b,dy),ray[c])
    known = safe[c]&(safe[l]|safe[r])&(safe[u]|safe[b])&finite2
    spec = rgb[crop].min(2)>240
    clean = ok[c]&~jump[c]&~spec&~grazing
    if not np.array_equal(clean,stream_valid):
        raise ValueError('attribution failed pixelwise equivalence to registered make_stream_rgbd')
    # Bits 4/8/16 partition the original grazing positives. Bit 2 can overlap with any cause.
    bits = (jump[c].astype('u1')+2*spec+4*(grazing&known&~steep2)+8*(grazing&known&steep2)
            +16*(grazing&~known)).astype('u1')
    return dict(bits=bits,raw_ok=ok[c],near_jump=jump[l]|jump[r]|jump[u]|jump[b],
                safe_new_grazing=~grazing&known&steep2)


def region_counts(out,codes,idx):
    ok = codes['raw_ok'][idx]
    bits = codes['bits'][idx][ok]
    out['sites'] += int(ok.size)
    out['raw_valid'] += int(ok.sum())
    for bit,count in zip(*np.unique(bits,return_counts=True),strict=True):
        out[f'bits_{bit:02d}'] += int(count)
    for name,bit in (('jump',1),('specular',2),('grazing_refuted',4),
                     ('grazing_supported',8),('grazing_unresolved',16)):
        out[name] += int(((bits&bit)!=0).sum())
    out['kept'] += int((bits==0).sum())
    out['original_grazing_adjacent_to_jump'] += int(((bits>=4)&codes['near_jump'][idx][ok]).sum())
    out['alternative_only_grazing'] += int(codes['safe_new_grazing'][idx][ok].sum())


def ui(xy,shape):
    finite = np.isfinite(xy).all(-1)
    ix = np.rint(np.where(finite[...,None],xy,0)).astype(int)
    valid = finite&(ix>=0).all(-1)&(ix<np.array(shape[::-1])).all(-1)
    return ix.clip([0,0],np.array(shape[::-1])-1),valid


def oracle_prediction(pred,uv,visible):
    """Only replace station outputs in a new tensor dictionary; use the actual peaks/seed_chart."""
    heat = pred['heat'].clone()
    logits = pred['visibility'].clone()
    heat[0,3:] = -1
    xy,inside = ui(uv.reshape(-1,2),heat.shape[-2:])
    for j,((x,y),ok) in enumerate(zip(xy,visible.flatten()&inside,strict=True),3):
        logits[0,j] = 1 if ok else -1
        heat[0,j,y,x] = 1
    return {**pred,'heat':heat,'visibility':logits}


def geometry_only(centres):
    delta = np.diff(centres,axis=0)
    scale = np.linalg.norm(delta,axis=1)/np.diff(cal.STATIONS)
    axis = centres[-1]-centres[0]
    if np.min(scale)<=0 or np.max(scale)>2*np.min(scale) or (delta@delta[0]<=0).any() or axis@axis<=0:
        return 'inconsistent_station_scale'
    fraction = (centres-centres[0])@axis/(axis@axis)
    return 'uncorroborated_reference_row_scale' if np.max(abs(fraction*13-cal.STATIONS))>1 else 'pass'


def local_z(mask,z,p,bank,method,k):
    rr = 2 if method=='median_r2' else cal.LOCAL_PX
    x,y = p
    x0,y0 = max(0,x-rr),max(0,y-rr)
    sub = np.s_[y0:y+rr+1,x0:x+rr+1]
    ds = z[sub]
    yy,xx = np.mgrid[y0:y0+ds.shape[0],x0:x0+ds.shape[1]]
    bank_mask = mask==bank
    if method=='plane_r6_interior':
        bank_mask = ndimage.binary_erosion(bank_mask)
    use = bank_mask[sub]&(ds>0)&np.isfinite(ds)&((xx-x)**2+(yy-y)**2<=rr**2)
    if use.sum()<3:
        return None
    if method.startswith('median'):
        return float(np.median(ds[use]))
    # For a 3D plane, inverse depth is affine in normalized image coordinates.
    A = np.column_stack(((xx[use]-x)/k[0],(yy[use]-y)/k[1],np.ones(use.sum())))
    beta,_,rank,_ = np.linalg.lstsq(A,1/ds[use].astype(float),rcond=None)
    return float(1/beta[2]) if rank==3 and beta[2]>0 else None


def measure_pitch(uv,mask,z,k,method):
    pts,ok = ui(uv,mask.shape)
    centres = []
    for pair,inview in zip(pts,ok,strict=True):
        depth = [local_z(mask,z,p,b,method,k) if inside else None
                 for p,b,inside in zip(pair,(2,3),inview,strict=True)]
        if None in depth:
            centres.append(None)
        else:
            d = np.array(depth)
            centres.append(np.column_stack(((k[2:]-pair)*d[:,None]/k[:2],d)).mean(0))
    return [None if a is None or b is None else float(1000*np.linalg.norm(b-a)/dr)
            for a,b,dr in zip(centres[:-1],centres[1:],np.diff(cal.STATIONS),strict=True)]


def bracket(mask,gap):
    """A near gap pixel must have genuinely opposite, distinct bank supports (not one blended edge)."""
    offsets = [(x,y) for x in range(-3,4) for y in range(-3,4) if 0<x*x+y*y<=9]
    h,w = mask.shape
    for p in gap:
        x,y = p
        left,right = [],[]
        for dx,dy in offsets:
            if 0<=x+dx<w and 0<=y+dy<h:
                label = mask[y+dy,x+dx]
                if label==2:
                    left.append((dx,dy))
                elif label==3:
                    right.append((dx,dy))
        for a in left:
            for b in right:
                if a[0]*b[0]+a[1]*b[1]<0:
                    yield p,p+a,p+b


def veto_candidates(mask,z,holes_only=False):
    # A separate no-aperture stress test measures how much protection segmentation provides.
    if holes_only:
        disk = np.fromfunction(lambda y,x:(y-3)**2+(x-3)**2<=9,(7,7))
        m = (z==0)&~np.isin(mask,[2,3,4])&ndimage.binary_dilation(mask==2,disk)&ndimage.binary_dilation(mask==3,disk)
    else:
        m = mask==1
    labels,_ = ndimage.label(m)
    counts = Counter()
    for j,sub in enumerate(ndimage.find_objects(labels),1):
        if sub is None:
            continue
        yy,xx = np.where(labels[sub]==j)
        if len(xx)<cal.v1.APERTURE_MIN_PX:
            continue
        gap = np.column_stack((xx+sub[1].start,yy+sub[0].start))
        counts['components'] += 1
        accepted = set()
        for p,l,r in bracket(mask,gap):
            banks = [cal.bank_depth(mask,z,q,b) for q,b in ((l,2),(r,3))]
            if None in banks:
                continue
            nearby = gap[np.linalg.norm(gap-p,axis=1)<=cal.LOCAL_PX]
            ds = z[nearby[:,1],nearby[:,0]]
            ds = ds[ds>0]
            if not ds.size:
                accepted.add('hole_accept')
                break
            if np.median(ds)>max(banks)+.002:
                accepted.add('median_measured_accept')
            if np.all(ds>max(banks)+.002):
                accepted.add('measured_accept')
        counts.update(accepted)
    return counts
