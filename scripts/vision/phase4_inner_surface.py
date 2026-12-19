"""Compare observed face rays and inferred midsurface rays at fixed optical landmarks."""
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
from scipy import ndimage

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('vision','learn')]

import phase4_jaw_origin as jaw
from phase4_jaw_origin import require,project,local,K,offsets,summarize

METHODS = ('optical','plane','curved','middle_plane','middle_curved')
R = round(6*K[0]/457.2)
V,U = np.mgrid[-R:R+1,-R:R+1]


def quadratic(uv,depth):
    """Robust fit in inverse depth. Scaled coordinates keep the rank check meaningful."""
    z = np.asarray(depth,float)
    if len(z)<12 or uv.shape!=(len(z),2) or not np.isfinite(z).all() or (z<=0.).any():
        return None
    u,v = uv.T/R
    a = np.column_stack((u*u,u*v,v*v,u,v,np.ones_like(u)))
    if not np.isfinite(a).all():
        return None
    med = np.median(z)
    near = abs(z-med)<=.003
    keep = near
    for iteration in range(2):
        if keep.sum()<12:
            return None
        b,_,rank,s = np.linalg.lstsq(a[keep],1./z[keep],rcond=None)
        inv = a@b
        if rank!=6 or s[-1]<1.e-4*s[0] or b[-1]<=0. or not np.isfinite(inv).all() or min(inv)<=0.:
            return None
        err = z-1./inv
        if not iteration:
            bias = np.median(err[near])
            mad = np.median(abs(err[near]-bias))
            keep = near&(abs(err-bias)<=np.clip(3.*1.4826*mad,.0001,.003))
    def scatter(x):
        return np.median(abs(x-np.median(x)))
    if (abs(1./b[-1]-med)>.003 or max(scatter(err),scatter(err[keep]))>.0015
            or np.sum(keep&(abs(err)<=.003))<12):
        return None
    return float(1./b[-1])


def sample(frame,pixel):
    """Only the connected, eroded face containing the exact sightline may support its fit."""
    rgb,z,valid = frame
    x,y = np.rint(pixel).astype(int)
    if min(x,y,z.shape[1]-1-x,z.shape[0]-1-y)<R:
        return None
    region = np.s_[y-R:y+R+1,x-R:x+R+1]
    depth = z[region]
    ok = local.face(rgb[region])&valid[region]&(depth>0.)&np.isfinite(depth)
    du,dv = x+U-pixel[0],y+V-pixel[1]
    mask = ndimage.binary_erosion(ok)&(du*du+dv*dv<=R*R)
    if not mask[R,R]:
        return None
    labels,_ = ndimage.label(mask)
    use = labels==labels[R,R]
    return np.column_stack((du[use],dv[use])),depth[use],float(depth[R,R])


def estimate(frame,point,shift):
    """Translate the material ray onto the visible face, then check the reprojection."""
    ray = point/point[2]
    pixel = project(point-shift)
    patch = sample(frame,pixel)
    if patch is None:
        return (None,None)
    uv,z,centre = patch
    result = []
    for fn in (local.station_depth,quadratic):
        value = fn(uv,z)
        if value is None or abs(value-centre)>.003:
            result.append(None)
            continue
        target = ray*(value+shift[2])
        if (not 0.<target[2]<.30 or target[2]<=shift[2] or
                np.linalg.norm(project(target-shift)-pixel)>.5):
            result.append(None)
        else:
            result.append(target)
    return result

def lift(frame,stations,shift):
    result = {k:np.zeros_like(stations) for k in METHODS}
    valid = jaw.depth_support(frame,stations[:,0])&jaw.depth_support(frame,stations[:,1])
    for i in np.flatnonzero(valid):
        x,y = stations[i]
        result['optical'][i] = x,y
        if y[2]<=max(0.,shift[2]):
            continue
        pts = (*estimate(frame,y,np.zeros(3)),*estimate(frame,y,shift))
        for k,q in zip(METHODS[1:],pts,strict=True):
            if q is not None:
                result[k][i] = x,q
    return result


def measure(a,b,u):
    return {k:dict(**summarize(offsets(a[k],b[k],u)['chord']),
                   dz_mm=[float(1000.*(q[2]-p[2])) if p[2]>0. and q[2]>0. else None
                          for p,q in zip(a[k][:,1],b[k][:,1],strict=True)]) for k in METHODS}


def evaluate(raw):
    n = (len(raw.files)-2)//len(jaw.FIELDS)
    require(2<=n<=24 and raw.files==['axes','half']+[f'{k}_{i}' for i in range(n) for k in jaw.FIELDS])
    axes,half = raw['axes'],float(raw['half'])
    require(axes.shape==(2,3) and axes.dtype==np.float64 and np.isfinite(axes).all()
            and np.allclose(axes@axes.T,np.eye(2),rtol=0.,atol=1.e-6) and .15<half<.45)
    shift = np.cross(*axes)*(.001*half)
    require(shift[2]>0.)
    ids,outputs = [],[]
    for i in range(n):
        rgb,z,valid,stations = [raw[f'{k}_{i}'] for k in jaw.FIELDS]
        frame = rgb,z,valid
        digest = jaw.inspect(frame,stations)
        require(digest not in ids)
        ids.append(digest)
        t = perf_counter_ns()
        sample = lift(frame,stations,shift)
        if not i:
            first = sample
            setup = (perf_counter_ns()-t)*1.e-6
        else:
            methods = measure(first,sample,axes[0])
            outputs.append(dict(methods=methods,ms=(perf_counter_ns()-t)*1.e-6))
        invalid = lift((rgb,np.zeros_like(z),np.zeros_like(valid)),stations,shift)
        if not i:
            blank = invalid
        else:
            for a,b in ((blank,sample),(first,invalid)):
                require(all(v['action']=='missing' and not v['rows'] for v in measure(a,b,axes[0]).values()))
    return dict(images=ids,setup_ms=setup,outputs=outputs,negatives=2*(n-1),authority=False)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(evaluate(raw),allow_nan=False))
