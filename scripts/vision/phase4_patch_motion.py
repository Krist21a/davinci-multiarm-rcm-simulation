"""Local RGB-D registration for passive checks of a closed scissor approach.

Only raw native views and visual material stations enter the estimator. The forward
and reverse translations are fitted independently in camera millimetres.
"""
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('vision','learn')]

from phase4_endpoint_motion import SHAPE,K,local,fingerprint,require
from phase4_plain_read import face,wall

RADII = (48,80)
HALF = max(RADII)+24
MODES = ('contour','depth','joint')
FIELDS = ('loaded','near','rgb0','depth0','valid0','rgb1','depth1','valid1')


def project(p):
    return K[2:]-K[:2]*p[...,:2]/p[...,2:]


def validate(frame):
    rgb,z,ok = frame
    require(rgb.shape==(*SHAPE,3) and rgb.dtype==np.uint8 and z.shape==ok.shape==SHAPE and
            z.dtype==np.float32 and ok.dtype==bool and np.array_equal(ok,z>0.) and
            np.isfinite(z).all() and z.min()>=0. and z.max()<.30)


def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-10)


def patch(frame,centre):
    """Two disjoint optical surfaces. Exclude the silhouette of metal from both."""
    x,y = np.rint(centre).astype(int)
    r = HALF
    if min(x,y,SHAPE[1]-x-1,SHAPE[0]-y-1)<r:
        return None
    sl = np.s_[y-r:y+r+1,x-r:x+r+1]
    rgb,z,ok = [a[sl] for a in frame]
    z = z.astype(float)*1000.
    ok = ok&~ndimage.maximum_filter(local.metal(rgb),size=7)
    yv,xv = np.mgrid[y-r:y+r+1,x-r:x+r+1]
    uv = np.stack((xv,yv),axis=2).astype(float)
    q = (K[2:]-uv)/K[:2]
    kind = face(rgb).astype(np.int8)+2*wall(rgb)
    parts = []
    edges = []
    for label in (1,2):
        mask = (kind==label)&ok
        smooth = ndimage.gaussian_filter(mask.astype(float),1.5)
        depth = ndimage.gaussian_filter(mask*z,1.5)/np.maximum(smooth,1.e-10)
        grad = np.stack(np.gradient(depth)[::-1],2)
        # Surface normal to z(u,v)*[(cx-u)/f,(cy-v)/f,1]. Retain oblique stock faces.
        nxy = K[:2]*grad/np.maximum(depth[...,None],1.e-8)
        normals = unit(np.dstack((nxy,1.-np.sum(nxy*q,axis=2))))
        xyz = np.dstack((q,np.ones_like(z)))*depth[...,None]
        keep = ndimage.binary_erosion(mask,iterations=2)&(smooth>.90)&(abs(z-depth)<.25)
        keep[:2] = keep[-2:] = keep[:,:2] = keep[:,-2:] = False
        # A fixed subgrid controls computation and is independent of depth and orientation.
        take = keep&(yv%2==0)&(xv%2==0)
        parts.append((uv[take],xyz[take],keep,xyz,normals))
        strength = ndimage.gaussian_filter((kind==label).astype(float),1.5)
        direction = unit(np.stack(np.gradient(strength)[::-1],2))
        for other in range(label):
            points = []
            for axis in (0,1):
                a = (slice(None,-1),slice(None)) if axis==0 else (slice(None),slice(None,-1))
                b = (slice(1,None),slice(None)) if axis==0 else (slice(None),slice(1,None))
                select = ((kind[a]==label)&(kind[b]==other))|((kind[b]==label)&(kind[a]==other))
                i,j = np.nonzero(select&ok[a]&ok[b])
                if len(i):
                    pos = (uv[a][i,j]+uv[b][i,j])*.5
                    normal = unit(direction[a][i,j]+direction[b][i,j])
                    points.append(np.c_[pos,normal])
            if not points:
                edges.append(None)
            else:
                samples = np.concatenate(points)
                edges.append((samples,cKDTree(samples*[1.,1.,3.,3.])))
    return dict(origin=np.array([x-r,y-r]),planes=parts,edges=edges)


def planes(a,b,centre,r):
    groups = []
    for src,dst in zip(a['planes'],b['planes'],strict=True):
        uv,xyz = src[:2]
        keep = np.linalg.norm(uv-centre,axis=1)<=r
        groups.append((xyz[keep],*dst[2:]))
    return groups


def surfaces(groups,origin,shift):
    """Project into the other image and linearize point-to-plane error there."""
    rows = []
    for src,mask,points,normals in groups:
        if not len(src):
            continue
        xyz = src+shift
        u,v = np.rint(project(xyz)-origin).astype(int).T
        k = (u>=0)&(u<mask.shape[1])&(v>=0)&(v<mask.shape[0])
        idx = np.flatnonzero(k)
        idx = idx[mask[v[idx],u[idx]]]
        if not len(idx):
            continue
        at = v[idx],u[idx]
        n = normals[at]
        delta = points[at]-xyz[idx]
        keep = abs(delta[:,2])<=.75
        rows.append(np.c_[n,np.sum(n*delta,axis=1)][keep])
    return np.concatenate(rows) if rows else np.empty((0,4))


def boundaries(a,b,centre,r):
    groups = []
    for src,dst in zip(a['edges'],b['edges'],strict=True):
        if src is None or dst is None:
            continue
        keep = np.linalg.norm(src[0][:,:2]-centre,axis=1)<=r
        if keep.any():
            groups.append((src[0][keep],*dst))
    return groups


def contours(groups,point,shift):
    """Same type and oriented normal. Convert point-to-line error into camera mm."""
    rows = []
    uv = project(point+shift)-project(point)
    for src,target,tree in groups:
        x = src[:,:2]+uv
        dist,index = tree.query(np.c_[x,3.*src[:,2:]],distance_upper_bound=10.)
        keep = np.isfinite(dist)
        if not keep.any():
            continue
        hit = target[index[keep]]
        n = hit[:,2:]
        ray = (point+shift)[:2]/(point[2]+shift[2])
        residual = np.sum(n*(hit[:,:2]-x[keep]),axis=1)
        rows.append(np.c_[n,-n@ray,-residual*(point[2]+shift[2])/K[0]])
    return np.concatenate(rows) if rows else np.empty((0,4))


def solve(groups,dimensions):
    """One robust iteration. Equal total weight per available feature family."""
    A = np.zeros((dimensions,dimensions))
    b = np.zeros(dimensions)
    for rows in groups:
        if len(rows)<12 or not np.isfinite(rows).all():
            return None
        J,e = rows[:,:dimensions],rows[:,3]
        w = 1./(1.+(e/.10)**2)
        A += (J.T*w)@J/len(rows)
        b += J.T@(w*e)/len(rows)
    eigen = np.linalg.eigvalsh(A)
    if eigen[0]<1.e-4*max(1.e-8,eigen[-1]) or eigen[-1]<1.e-8:
        return None
    return np.pad(np.linalg.solve(A,b),(0,3-dimensions)),float(eigen[0]/eigen[-1])


def estimate(a,b,point,r,mode):
    require(mode in MODES and r in RADII)
    if a is None or b is None:
        return None
    centre = project(point)
    p = planes(a,b,centre,r)
    e = boundaries(a,b,centre,r)
    shift = np.zeros(3)
    for _ in range(12):
        groups = []
        if mode!='contour':
            groups.append(surfaces(p,b['origin'],shift))
        if mode!='depth':
            groups.append(contours(e,point,shift))
        answer = solve(groups,2 if mode=='contour' else 3)
        if answer is None:
            return None
        step,condition = answer
        shift += step
        if np.linalg.norm(shift)>.75:
            return None
        if np.linalg.norm(step)<.0005:
            break
    return dict(mm=shift.tolist(),condition=condition,support=[len(q) for q in groups],
                residual_mm=[float(np.median(abs(q[:,3]))) for q in groups])


def measure(anchor,here):
    def widths(x):
        w = np.linalg.norm(x[:,1]-x[:,0],axis=1)
        return np.where((x[:,:,2]>0.).all(1)&(w>=8.)&(w<=18.),w,np.nan)
    delta = widths(anchor)-widths(here)
    idx = np.flatnonzero(np.isfinite(delta))
    if len(idx)<3:
        return dict(rows=[],mm=None,mad=None,action='missing')
    mm = float(np.median(delta[idx]))
    mad = float(np.median(abs(delta[idx]-mm)))
    return dict(rows=(idx+4).tolist(),mm=mm,mad=mad,
        action='dispersion' if mad>.15 else 'would_pull' if mm>.12 else
               'overstretch_veto' if mm<-.12 else 'in_band')


def assess(loaded,near,records):
    """The range is a sensitivity diagnostic. It has no probability or control interpretation."""
    widths = []
    cycle = []
    for r in RADII:
        pair = records[str(r)]
        if any(x is None for side in pair for x in side):
            continue
        a,b = np.array([[x['mm'] for x in side] for side in pair]).transpose(1,0,2)
        cycle.extend(np.linalg.norm(a+b,axis=1).tolist())
        for shift in (a,-b):
            now = np.where((near[:,:,2:]>0.),near+shift,0.)
            widths.append(measure(loaded,now))
    state = 'unresolved'
    span = None
    if len(widths)==4 and all(q['mm'] is not None for q in widths):
        values = [q['mm'] for q in widths]
        span = [min(values),max(values)]
        actions = {q['action'] for q in widths}
        if len(actions)==1 and 'dispersion' not in actions and max(cycle)<=.12 and span[1]-span[0]<=.15:
            state = widths[0]['action']
    return dict(interval=span,cycle_mm=max(cycle,default=None),state=state,widths=widths)


def observe(loaded,near,first,second):
    start = perf_counter_ns()
    for x in (loaded,near):
        require(x.shape==(4,2,3) and x.dtype==np.float64 and np.isfinite(x).all() and
                (x[:,:,2]>=0.).all() and (x[:,:,2]<300.).all() and (x[:,:,2]>0.).all(1).sum()>=3)
    for frame in (first,second):
        validate(frame)
    ids = [fingerprint(frame) for frame in (first,second)]
    require(ids[0]!=ids[1])
    baseline = measure(loaded,near)
    require(baseline['action']=='in_band')
    idx = np.array(baseline['rows'])-4
    points = np.median(near[idx],axis=0)
    crops = [[patch(frame,project(point)) for frame in (first,second)] for point in points]
    results = {}
    for mode in MODES:
        details = {}
        for r in RADII:
            details[str(r)] = [[estimate(x,y,p,r,mode) for x,y in ((a,b),(b,a))]
                               for p,(a,b) in zip(points,crops,strict=True)]
        results[mode] = dict(fits=details,**assess(loaded,near,details))
    return dict(images=ids,baseline=baseline,methods=results,authority=False,
                ms=(perf_counter_ns()-start)*1.e-6)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as packet:
        require(tuple(packet.files)==FIELDS)
        x = [packet[k] for k in FIELDS]
    print(json.dumps(observe(x[0],x[1],x[2:5],x[5:]),allow_nan=False))
