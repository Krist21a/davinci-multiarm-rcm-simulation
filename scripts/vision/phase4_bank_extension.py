"""Passive two-bank transverse motion estimates. Inputs are only optical images and calibration."""
from functools import lru_cache
from unittest.mock import patch

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

import phase4_terminal_aperture_optics as aperture
import phase4_shaft_transfer as transfer
import phase4_global_change as motion
from phase4_global_change import require,shaft
from phase4_material_transport import fingerprint
from phase4_bank_strain import FRACTION,classify

MODES = ('split','local','extended')
SCALES = ('raw','monotone')
CHANNELS = ('wide_texture','wide_outline')
NAMES = ('left','right','full')


@lru_cache(maxsize=32)
def influence(first,last):
    """Harmonic coordinates on a nominal two-bank chart, in half-pitch units.

    Four boundary values are the two gripper translations and the two lip translations.
    The centre is split up to station seven. Other boundaries have free normal derivative.
    No particle locations, springs, measured strains or fitted material coefficients enter.
    """
    require(0<=first<last<14)
    def key(x,y,side):
        return (x,y,side if x==21 and y<14 else 0)
    edges = set()
    for side,xs in enumerate((range(22),range(21,43))):
        for y in range(27):
            for x in xs:
                v = key(x,y,side)
                if x>xs.start:
                    edges.add((key(x-1,y,side),v))
                if y>0:
                    edges.add((key(x,y-1,side),v))
    points = sorted({p for pair in edges for p in pair})
    boundary = {}
    for p in points:
        x,y,side = p
        if x in (0,42):
            boundary[p] = int(x==42)
        elif x==21 and first<=y<=last:
            boundary[p] = 2+side
    free = {p:i for i,p in enumerate(p for p in points if p not in boundary)}
    r,c,w = [],[],[]
    source = np.zeros((len(free),4))
    for a,b in sorted(edges):
        for p,q in ((a,b),(b,a)):
            if p not in free:
                continue
            i = free[p]
            r.append(i)
            c.append(i)
            w.append(1.)
            if q in boundary:
                source[i,boundary[q]] += 1.
            else:
                r.append(i)
                c.append(free[q])
                w.append(-1.)
    matrix = coo_matrix((w,(r,c)),shape=(len(free),len(free))).tocsc()
    u = spsolve(matrix,source)
    require(np.isfinite(u).all() and abs(u.sum(axis=1)-1.).max()<1.e-9 and u.min()>-1.e-10)
    # Nominal columns 9 and 14, relative to the two outer columns 1 and 22.
    result = np.array([[u[free[(x,2*j,0)]] for x in (16,26)] for j in range(4,8)])
    result.flags.writeable = False
    return result


def boundary(pitch,mode):
    require(.70<pitch<1.10 and mode in MODES)
    if mode=='split':
        m = [[FRACTION,0.,1.-FRACTION,0.],[0.,FRACTION,0.,1.-FRACTION]]
        return np.broadcast_to(m,(4,2,4))
    first,last = (int(np.ceil(3./pitch)),int(np.floor(6./pitch))) if mode=='local' else (0,13)
    return influence(first,last)


def estimate(inward,lip,pitch,mode):
    """Both arms report inward positive. Both observed lips use the common left-to-right axis."""
    require(len(inward)==len(lip)==2 and np.isfinite([*inward,*lip]).all())
    a,b = inward[0],-inward[1]
    x9,x14 = (boundary(pitch,mode)@np.array([a,b,*lip])).T
    values = (a-x14,x9-b,np.repeat(a-b,4))
    out = {}
    for name,v in zip(NAMES,values,strict=True):
        mm = float(np.median(v))
        mad = float(np.median(abs(v-mm)))
        out[name] = dict(rows=v.tolist(),mm=mm,mad=mad,
                         action=classify(mm) if mad<=.15 else 'dispersion')
    return out


def displacement(a,b):
    """No choice of transect by its displacement. Keep every co-visible section."""
    fields = [q['bands']['near'] for q in (a,b)]
    ok = all(s['summary']['visible'] for s in fields)
    ids = [i for i,(x,y) in enumerate(zip(*(s['rows'] for s in fields),strict=True)) if x and y]
    if not ok or len(ids)<4:
        return None
    moves = np.array([[fields[1]['rows'][i][k]-fields[0]['rows'][i][k]
                       for k in ('left','right','width')] for i in ids])
    require(np.isfinite(moves).all() and np.allclose(moves[:,1]-moves[:,0],moves[:,2],atol=1.e-9))
    median = np.median(moves,axis=0)
    mad = np.median(abs(moves-median),axis=0)
    if mad.max()>.15:
        return None
    return dict(ids=ids,mm=median.tolist(),mad=mad.tolist())


def observe(frames,axes,table):
    require(len(frames)==4 and set(axes)=={'u','v','front_m','half_mm','length_mm'})
    ids = [fingerprint(f) for f in frames]
    require(len(set(ids))==4)
    origin,current = frames[:2],frames[2:]
    u = np.asarray(axes['u'],float)
    views = [aperture.observe(f,np.asarray(axes['front_m']),u,np.asarray(axes['v']),
                              axes['half_mm'],axes['length_mm']) for f in (origin[0],current[0])]
    lip = displacement(*views)
    supported = views[1]['bands']['middle']['summary']['visible'] and all(
        not views[1]['bands'][k]['summary']['visible'] for k in ('terminal','beyond'))
    with patch.object(shaft,'RADIUS',motion.RADIUS):
        wide = shaft.compare(shaft.components(origin[1]),shaft.components(current[1]),u)
    raw = {name:[wide[side][name[5:]]['mm'] for side in shaft.SIDES] for name in CHANNELS}
    proposal = transfer.estimate(raw,table)
    fits = {}
    available = bool(supported and lip and all(None not in v for v in raw.values()))
    if available:
        for scale in SCALES:
            pairs = proposal['methods'][scale]['mm']
            fits[scale] = {method:{name:estimate(pairs[name],lip['mm'][:2],views[1]['pitch'],method)
                for name in CHANNELS} for method in MODES}
    return dict(ids=ids,lip=lip,wide=wide,proposals=proposal,available=available,supported=supported,
                pitch=views[1]['pitch'],fits=fits,authority=False)
