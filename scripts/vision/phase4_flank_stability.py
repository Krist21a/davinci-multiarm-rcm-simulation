"""Compare still-visible sheet faces at fixed camera rays. No inference of motion along the face."""
import numpy as np
from scipy.ndimage import binary_erosion

from phase4_material_transport import K,validate,fingerprint,local,require

SIDES = ('left','right')
ROWS = (4,5,6,7)
COLUMNS = (3,4,5,6)
MINIMUM = 12
LEVELS = ('normal','depth')


def basis(axes):
    origin,u,v = np.asarray([axes[k] for k in ('front_m','u','v')],float)
    pitch = float(axes['length_mm'])/13.
    frame = np.array([u,v,np.cross(u,v)])
    require(np.isfinite([origin,u,v]).all() and .01<origin[2]<.30 and .70<pitch<1.10
            and np.allclose(frame@frame.T,np.eye(3),rtol=0.,atol=1.e-6))
    return origin,frame,pitch


def mask(frame):
    validate(frame)
    rgb,z,valid = frame
    return binary_erosion(valid&local.face(rgb)&~local.metal(rgb),np.ones((3,3),bool))


def support(old,new,axes):
    """Use every shared native ray with two valid depth samples in the same nominal cell."""
    origin,frame,pitch = basis(axes)
    keep = mask(old)&mask(new)
    y,x = np.nonzero(keep)
    ray = np.column_stack(((K[2]-x)/K[0],(K[3]-y)/K[1],np.ones(len(x))))
    before,after = [im[1][y,x].astype(float) for im in (old,new)]
    dz = 1000.*(after-before)
    normal = dz*(ray@frame[2])
    cells = []
    for depth in (before,after):
        uv = (ray*depth[:,None]-origin)@frame[:2].T*(1000./pitch)
        cells.append(np.stack((uv[:,0]>0.,np.floor(abs(uv[:,0])),np.floor(uv[:,1]+.5)),axis=1))
    same = (cells[0]==cells[1]).all(axis=1)
    identifiers = cells[0][same].astype(int)
    return identifiers,np.column_stack((normal[same],dz[same]))


def aggregate(indices,values):
    require(indices.ndim==2 and indices.shape[1]==3 and values.shape==(len(indices),2)
            and np.isfinite(values).all())
    report = {}
    for side,name in enumerate(SIDES):
        tiles = []
        for r in ROWS:
            for col in COLUMNS:
                use = (indices==[side,col,r]).all(axis=1)
                q = values[use]
                if len(q)<MINIMUM:
                    continue
                m = np.median(q,axis=0)
                mad = np.median(abs(q-m),axis=0)
                tiles.append(dict(row=r,column=col,n=len(q),mm=m.tolist(),mad=mad.tolist()))
        report[name] = tiles
    return report


def evaluate(tiles):
    """Require three rows on each side with both an inner and an outer tile. Keep all vetoes."""
    require(list(tiles)==list(SIDES))
    sides = {}
    for name,seq in tiles.items():
        rows = {r:{x['column'] for x in seq if x['row']==r} for r in ROWS}
        require(len(seq)==sum(len(x) for x in rows.values()) and
                all(x['column'] in COLUMNS and x['n']>=MINIMUM and
                    np.shape([x['mm'],x['mad']])==(2,2) and np.isfinite([x['mm'],x['mad']]).all()
                    and min(x['mad'])>=0. for x in seq))
        both = [r for r,cols in rows.items() if cols.intersection(COLUMNS[:2]) and cols.intersection(COLUMNS[2:])]
        tests = {}
        for j,k in enumerate(LEVELS):
            peak = max((abs(q['mm'][j]) for q in seq),default=None)
            spread = max((q['mad'][j] for q in seq),default=None)
            tests[k] = dict(peak=peak,spread=spread,stable=len(both)>=3 and peak<=.12 and spread<=.15)
        sides[name] = dict(rows=both,rays=sum(x['n'] for x in seq),tests=tests)
    common = sorted(set.intersection(*(set(v['rows']) for v in sides.values())))
    quiet = {k:len(common)>=3 and all(s['tests'][k]['stable'] for s in sides.values()) for k in LEVELS}
    return dict(sides=sides,common=common,tests=quiet,stable=all(quiet.values()))


def observe(references,now,axes):
    require(len(references)==2)
    ids = [fingerprint(f) for f in (*references,now)]
    require(len(set(ids))==3)
    readings = []
    for ref in references:
        cells = aggregate(*support(ref,now,axes))
        readings.append(dict(tiles=cells,verdict=evaluate(cells)))
    common = sorted(set.intersection(*(set(x['verdict']['common']) for x in readings)))
    stable = len(common)>=3 and all(x['verdict']['stable'] for x in readings)
    return dict(images=ids,comparisons=readings,common=common,stable=stable,authority=False)
