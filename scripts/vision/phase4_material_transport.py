"""Native unmarked sheet transport along the transverse axis of the loaded optical frame."""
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

from phase4_endpoint_motion import K,SHAPE,SCALE,local,require,fingerprint
from phase4_transverse_observer import unit

RADII = (64,96)
STEPS = np.linspace(-2.,2.,161)
METHODS = ('direct','bridge')
MODES = ('lateral','surface')


def validate(frame):
    rgb,z,valid = frame
    require(rgb.dtype==np.uint8 and rgb.shape==(*SHAPE,3) and valid.shape==z.shape==SHAPE
            and z.dtype==np.float32 and valid.dtype==bool and np.array_equal(valid,z>0.)
            and np.isfinite(z).all() and z.min()>=0. and z.max()<.30)


def contours(frame):
    """Half-pixel edges. Exclude jaw silhouettes, holes in depth and all non-stock textures."""
    rgb,z,valid = frame
    face,wall = local.face(rgb),local.wall(rgb)
    ok = valid&~ndimage.maximum_filter(local.metal(rgb),size=7)
    kind = face.astype(np.uint8)+2*wall
    result = []
    # Separate face-to-wall, face-to-air and wall-to-air transitions in both directions.
    for a,b in ((1,2),(1,0),(2,0)):
        rows = []
        for axis in (0,1):
            low = (slice(None,-1),slice(None)) if not axis else (slice(None),slice(None,-1))
            high = (slice(1,None),slice(None)) if not axis else (slice(None),slice(1,None))
            x,y = kind[low],kind[high]
            selected = ok[low]&ok[high]&(((x==a)&(y==b))|((x==b)&(y==a)))
            v,u = np.nonzero(selected)
            rows.append(np.column_stack((u+.5*axis,v+.5*(1-axis))))
        points = np.concatenate(rows)
        if not len(points):
            result.append(None)
            continue
        # Oriented nearest-neighbour distance separates parallel opposite banks at a cut.
        low = points.min(0).astype(int)-8
        high = points.max(0).astype(int)+10
        low = np.maximum(low,0)
        smooth = ndimage.gaussian_filter((kind[low[1]:high[1],low[0]:high[0]]==a).astype(float),2.)
        normal = np.stack([ndimage.map_coordinates(g,(points-low).T[::-1],order=1,mode='nearest')
                           for g in np.gradient(smooth)[::-1]],axis=-1)
        length = np.linalg.norm(normal,axis=1)
        good = length>1.e-4
        normal = normal[good]/length[good,None]
        samples = np.column_stack((points[good],3.*normal))
        result.append((samples,cKDTree(samples)) if len(samples) else None)
    return result


def project(xyz):
    return K[2:]-K[:2]*xyz[...,:2]/xyz[...,2:]


def tracks(a,b,point,u):
    """Bounded robust contour loss at two spatial scales, with no commanded motion prior."""
    paths = project(point+.001*STEPS[:,None]*u)
    centre = project(point)
    travel = paths-centre
    tangent = travel[-1]-travel[0]
    tangent /= np.linalg.norm(tangent)
    cost = np.zeros((len(RADII),len(STEPS)))
    weights = np.zeros(len(RADII))
    for first,last in zip(a,b,strict=True):
        if first is None or last is None:
            continue
        samples,_ = first
        radius = np.linalg.norm(samples[:,:2]-centre,axis=1)
        keep = radius<=max(RADII)
        if not keep.any():
            continue
        features = samples[keep]
        # An edge parallel to the proposed flow contributes very little information.
        energy = (features[:,2:]@tangent/3.)**2
        w = np.array([energy*np.maximum(0.,1.-(radius[keep]/r)**2) for r in RADII])
        test = features[None,:,:]+np.pad(travel,((0,0),(0,2)))[:,None,:]
        distance = last[1].query(test,distance_upper_bound=12.)[0]
        # Geman-McClure saturates at one, allowing for cut edges without a counterpart.
        cost += w@(1.-4./(4.+distance**2)).T
        weights += w.sum(1)
    answers = []
    for scores,weight in zip(cost,weights,strict=True):
        item = dict(weight=float(weight),mm=None,loss=None,gap=None)
        if weight>=4.:
            scores = scores/weight
            i = int(np.argmin(scores))
            if 0<i<len(STEPS)-1:
                left,best,right = scores[i-1:i+2]
                denom = left+right-2*best
                rivals = scores[abs(STEPS-STEPS[i])>.12]
                if denom>1.e-10 and rivals.min()>best:
                    delta = .5*(left-right)/denom
                    item.update(mm=float(STEPS[i]+delta*(STEPS[1]-STEPS[0])),
                                loss=float(best),gap=float(rivals.min()-best))
        answers.append(item)
    return answers

def lift(frame,xyz):
    valid = np.zeros((4,2,3))
    for i,j in np.ndindex(4,2):
        guess = xyz[i,j]
        if guess[2]<=0.:
            continue
        value = local.lift(frame[:2],project(guess),K)
        if value is not None:
            valid[i,j] = value
    return valid


def measure(original,now):
    """Widths are always measured against the loaded exposure on matching rows."""
    def span(x):
        width = 1000.*np.linalg.norm(x[:,1]-x[:,0],axis=1)
        return np.where((x[:,:,2]>0.).all(1)&(width>=8.)&(width<=18.),width,np.nan)
    diff = span(original)-span(now)
    rows = np.flatnonzero(np.isfinite(diff))
    out = dict(rows=(rows+4).tolist(),mm=None,mad=None,action='missing')
    if len(rows)>=3:
        x = diff[rows]
        value = float(np.median(x))
        mad = float(np.median(abs(x-value)))
        state = ('dispersion' if mad>.15 else 'would_pull' if value>.12 else
                 'overstretch_veto' if value<-.12 else 'in_band')
        out.update(mm=value,mad=mad,action=state)
    return out


def displacement(before,after,origin,axis):
    """Reverse from each matched location. Do not fill or average rejected observations."""
    prior = tracks(before,after,origin,axis)
    estimates = []
    for i,a in enumerate(prior):
        item = dict(forward=a,reverse=None,cycle_px=None,mm=None)
        if a['mm'] is not None:
            dest = origin+.001*a['mm']*axis
            b = item['reverse'] = tracks(after,before,dest,axis)[i]
            if b['mm'] is not None:
                err = project(dest+.001*b['mm']*axis)-project(origin)
                item['cycle_px'] = float(np.linalg.norm(err))
                if item['cycle_px']<=1.5*SCALE:
                    item['mm'] = .5*(a['mm']-b['mm'])
        estimates.append(item)
    return estimates


def propagate(before,after,source,axis,loaded):
    """Two support radii are sensitivity estimates. Only a common shift advances the track."""
    obs = []
    candidates = [np.zeros_like(source) for _ in RADII]
    for j in range(2):
        keep = source[:,j,2]>0.
        matches = None
        if keep.sum()>=3:
            centre = np.median(source[keep,j],axis=0)
            matches = displacement(before,after[0],centre,axis)
            for target,match in zip(candidates,matches,strict=True):
                if match['mm'] is not None:
                    target[keep,j] = source[keep,j]+.001*match['mm']*axis
        obs.append(matches)
    valid = all(pair is not None and all(v['mm'] is not None for v in pair)
                and abs(pair[0]['mm']-pair[1]['mm'])<=.15 for pair in obs)
    centre = np.mean(candidates,axis=0) if valid else np.zeros_like(source)
    samples = []
    for xyz in [*candidates,centre]:
        surface = lift(after[1],xyz)
        xyz[surface[:,:,2]<=0.] = 0.
        samples.append(dict(lateral=measure(loaded,xyz),surface=measure(loaded,surface)))
    return dict(observations=obs,agreed=valid,radii=samples[:-1],combined=samples[-1]),centre


def evaluate(raw):
    names = ('rgb','depth','valid')
    n = (len(raw.files)-2)//3
    require(3<=n<=7 and raw.files==['points','axis']+[f'{key}_{i}' for i in range(n) for key in names])
    a,axis = raw['points'],unit(raw['axis'])
    require(a.shape==(4,2,3) and np.isfinite(a).all() and (a[:,:,2]>.01).all()
            and (a[:,:,2]<.30).all() and np.linalg.norm(axis[:2])>.5)
    ids,results = [],[]
    for i in range(n):
        frame = tuple(raw[f'{key}_{i}'] for key in names)
        validate(frame)
        sig = fingerprint(frame)
        require(sig not in ids)
        ids.append(sig)
        t0 = perf_counter_ns()
        edges = contours(frame)
        if i==0:
            loaded = lift(frame,a)
            initial = edges
        else:
            direct,points = propagate(initial,(edges,frame),loaded,axis,loaded)
            if i==1:
                parked = edges,points
                item = dict(direct=direct)
            else:
                via,_ = propagate(parked[0],(edges,frame),parked[1],axis,loaded)
                item = dict(direct=direct,bridge=via)
            results.append(dict(readings=item,ms=(perf_counter_ns()-t0)*1.e-6))
        blank = (frame[0],np.zeros_like(frame[1]),np.zeros_like(frame[2]))
        require(not any(contours(blank)) and not lift(blank,a).any())
    return dict(images=ids,loaded=loaded.tolist(),results=results,negatives=n)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(evaluate(raw),allow_nan=False))
