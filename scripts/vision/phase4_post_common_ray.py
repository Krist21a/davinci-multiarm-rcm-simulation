"""Common native front-ray support after a change in slit topology. No motion or world inputs."""
from itertools import product
from unittest.mock import patch

import numpy as np

import phase4_return_corroboration as rim
from phase4_open_contour import tracking,values,require,supports,ray
from phase4_material_transport import K,local,project,SCALE
from phase4_surface_consensus import points

MODES = ('fixed','transport','intersection')


def grid(predictions):
    """Enumerate native centres in the intersection of all one-tracker-pixel discs."""
    p = np.asarray(predictions,float)
    require(p.ndim==2 and p.shape[1]==2 and len(p)>0 and np.isfinite(p).all())
    lo = np.ceil(p.max(0)-SCALE).astype(int)
    hi = np.floor(p.min(0)+SCALE).astype(int)
    found = []
    for x,y in product(*(range(i,j+1) for i,j in zip(lo,hi,strict=True))):
        dist = float(np.linalg.norm(p-[x,y],axis=1).max()/SCALE)
        if dist<=1.:
            found.append((dist,(x,y)))
    return sorted(found)


def extent(intervals):
    """Median and conservative MAD bounds for every combination of admissible local matches."""
    q = np.asarray(intervals,float)
    require(q.shape in ((3,2),(4,2)) and np.isfinite(q).all() and (q[:,0]<=q[:,1]).all())
    lo,hi = np.median(q,axis=0)
    upper = np.median(np.maximum(hi-q[:,0],q[:,1]-lo))
    return dict(low=float(lo),high=float(hi),max_mad=float(upper),
                inside=bool(-.12<=lo<=hi<=.12 and upper<=.15))


def length(a,b):
    d = float(1000.*np.linalg.norm(a-b))
    return d if 8.<=d<=18. else None


def endpoint(image,uv):
    return local.lift(image[:2],np.array(uv),K)


def probes(images,outer,inner,current,ray_groups):
    """A target pixel must fit in every source too. Only surface pixels can supply depth."""
    expected = [(i,x,project(outer[i])+x) for i,group in enumerate(ray_groups) for x in group]
    candidates = grid([q for _,_,q in expected])
    readings = []
    bases = [length(p,z) for p,z in zip(outer,inner,strict=True)]
    if None in bases or current[2]<=0.:
        return []
    for distance,uv in candidates:
        y = endpoint(images[-1],uv)
        if y is None:
            continue
        size = length(y,current)
        if size is None:
            continue
        changes = [v-size for v in bases]
        for i,delta,_ in expected:
            prior = endpoint(images[i],uv-delta)
            if prior is None or np.linalg.norm(ray(prior)-ray(outer[i]))>1.:
                break
            width = length(prior,inner[i])
            if width is None:
                break
            changes.append(width-size)
        else:
            readings.append(dict(uv=list(uv),distance=distance,point=y.tolist(),mm=changes))
    return readings


def aggregate(rows,measurements):
    require(len(rows) in (3,4) and rows==sorted(set(rows)) and set(rows)<=set(range(4,8))
            and len(measurements)==len(rows))
    counts = [len(z) for z in measurements]
    out = dict(rows=rows,counts=counts,complete=all(counts),authority=False,
               raw=False,paired=False,robust=False)
    if not all(counts):
        return out
    best = [v[0] for v in measurements]
    q = np.asarray([x['mm'] for x in best])
    require(np.isfinite(q).all() and q.shape[1] in (4,6,8))
    mm = np.median(q,axis=0)
    mad = np.median(np.abs(q-mm),axis=0)
    bounds = [extent([(min(y['mm'][i] for y in v),max(y['mm'][i] for y in v)) for v in measurements])
              for i in range(q.shape[1])]
    good = (abs(mm)<=.12)&(mad<=.15)
    ids = [tuple(np.rint(ray(np.array(x['point'])))) for x in best]
    distinct = len(set(ids))==len(rows)
    return dict(out,mm=mm.tolist(),mad=mad.tolist(),bounds=bounds,
                nearest=best,distinct=distinct,raw=bool(distinct and good[:2].all()),
                paired=bool(distinct and good[2:].all()),
                robust=bool(distinct and all(m['inside'] for m in bounds)))


def evaluate(loaded,arrived,frame,single,u):
    """Keep the two original references, all common rows and both contour scales."""
    axis = tracking.unit(np.asarray(u,float))
    images = (loaded[0],arrived[0],frame)
    for f in images:
        tracking.validate(f)
    ids = [tracking.fingerprint(f) for f in images]
    require(len(set(ids))==3)
    originals = [points(q) for _,q in (loaded,arrived)]
    rows = arrived[1]['measurement']['rows']
    require(len(rows)>=3 and rows==sorted(set(rows)) and set(rows)<=set(range(4,8))
            and set(rows)<=set(loaded[1]['measurement']['rows']))
    idx = np.asarray(rows)-4
    current = values(single)[:,2]
    info = dict(images=ids,rows=rows,inner=[int(i+4) for i in idx if current[i,2]>0.],
                methods={},authority=False)
    destination = tracking.contours(frame)
    matches = [tracking.displacement(tracking.contours(view),destination,np.median(p[idx,0],axis=0),axis)
               for view,p in zip(images[:2],originals,strict=True)]
    info.update(matches=matches,motion=all(supports(s) for s in matches))
    for mode in MODES:
        groups = []
        for i in idx:
            tests = []
            if mode=='fixed' or info['motion']:
                outer = [v[i,0] for v in originals]
                inner = [v[i,1] for v in originals]
                require(all(p[2]>0. for p in outer+inner))
                deltas = []
                for p,pair in zip(outer,matches,strict=True):
                    a = [np.zeros(2)] if mode!='transport' else []
                    if mode!='fixed':
                        a.extend(project(p+.001*v['mm']*axis)-project(p) for v in pair)
                    deltas.append(a)
                tests = probes(images,outer,inner,current[i],deltas)
            groups.append(tests)
        info['methods'][mode] = dict(summary=aggregate(rows,groups),tests=groups)
    return info


def aperture(axes,initial,park,now):
    """Evaluate existing 4- and 7-section checks. These are secondary vetoes only."""
    xyz = points(initial)[:,0]
    require((xyz[:,2]>0.).sum()>=3)
    centre = np.median(project(xyz[xyz[:,2]>0.]),axis=0)
    basis = [np.asarray(axes[k],float) for k in ('front_m','u','v')]
    out = {}
    for name,levels in (('original',rim.aperture.LEVELS),('dense',rim.DENSE)):
        with patch.object(rim.aperture,'LEVELS',levels),patch.object(rim.aperture.direct,'LEVELS',levels):
            a,b = [rim.aperture.observe(f[:2],*basis,K,centre,axes['half_mm']) for f in (park,now)]
            change = rim.aperture.direct.difference(a,b,basis[1],K)
            size = rim.width(b)
            high,extra = rim.baseline.UPPER
            delta = change['opening_mm']
            valid = (size is not None and delta is not None and len(change['levels'])>=len(levels)//2+1)
            out[name] = dict(width=size,delta=delta,levels=change['levels'],available=valid,
                             quiet=bool(valid and size<=high and delta<=extra))
    return dict(out,quiet=all(v['quiet'] for v in out.values()),authority=False)
