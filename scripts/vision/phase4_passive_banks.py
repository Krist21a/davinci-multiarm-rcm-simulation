"""Recompute passive support from visible depth. No progression or completion inference."""
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

import phase4_bank_extension as bank
import phase4_passive_rays as rays
from phase4_bank_extension import require,CHANNELS,SCALES,NAMES
from phase4_passive_rays import ray,points

LENGTHS = (7,8,9)


@lru_cache(maxsize=32)
def influence(tip):
    """Harmonic coordinates on a nominal two-bank chart, in half-pitch units.

    Four boundary values are the two gripper translations and the two lip translations.
    The possible slit length changes, but only the original seven stations are anchored. Other boundaries have free normal derivative.
    No particle locations, springs, measured strains or fitted material coefficients enter.
    """
    require(tip in LENGTHS)
    def key(x,y,side):
        return (x,y,side if x==21 and y<2*tip else 0)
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
        elif x==21 and y<14:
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


def estimate(inward,lip,tip):
    require(len(inward)==len(lip)==2 and np.isfinite([*inward,*lip]).all())
    a,b = inward[0],-inward[1]
    x9,x14 = (influence(tip)@np.array([a,b,*lip])).T
    out = {}
    for key,v in zip(NAMES,(a-x14,x9-b,np.repeat(a-b,4)),strict=True):
        mm = float(np.median(v))
        mad = float(np.median(abs(v-mm)))
        out[key] = dict(rows=v.tolist(),mm=mm,mad=mad,
                        action=bank.classify(mm) if mad<=.15 else 'dispersion')
    return out


def family(measurement):
    lip = measurement['lip']
    if not lip or len(lip['ids'])<4 or max(lip['mad'])>.15:
        return {}
    out = {}
    for scale in SCALES:
        pair = measurement['proposals']['methods'][scale]['mm']
        if any(None in pair[c] for c in CHANNELS):
            return {}
        out[scale] = {c:{str(t):estimate(pair[c],lip['mm'][:2],t) for t in LENGTHS} for c in CHANNELS}
        if measurement['available']:
            require(all(out[scale][c]['7']==measurement['fits'][scale]['extended'][c] for c in CHANNELS))
    return out


def passive(fits):
    """Every length, both channels and scales must agree on no pull and stable global width."""
    if tuple(fits)!=SCALES:
        return False
    for group in fits.values():
        if tuple(group)!=CHANNELS:
            return False
        for models in group.values():
            if tuple(models)!=tuple(map(str,LENGTHS)):
                return False
            for v in models.values():
                if tuple(v)!=NAMES or v['full']['action']!='in_band':
                    return False
                if not all(x['action']==bank.classify(x['mm']) and x['mm']<=.12 and 0.<=x['mad']<=.15
                           and x['action'] in ('in_band','overstretch_veto') for x in v.values()):
                    return False
    return True


def local(loaded,anchors,now,direct):
    """Measure a distinct nearest native centre per row, retaining every alternate in the bounds."""
    test = rays.observe(loaded,anchors,now,direct)
    result = dict(test=test,accepted=False,hits=[],authority=False)
    if not test['passive']:
        return result
    images = [x[0] for x in anchors]+[now]
    xyz = [points(x[1]) for x in anchors]
    inner = points(direct)[:,1]
    for j,r in enumerate(test['rows']):
        i = r-4
        a,b = ([x[i,k] for x in xyz] for k in range(2))
        cells = ray.probes(images,a,b,inner[i],[[np.zeros(2)],[np.zeros(2)]])
        require(len(cells)==test['counts'][j] and
                np.array_equal(np.rint(ray.ray(np.asarray(cells[0]['point']))),test['chosen'][j]))
        result['hits'].append(dict(row=r,pixel=list(map(int,cells[0]['uv'])),xyz=cells[0]['point']))
    ids = {tuple(np.rint(ray.ray(inner[r-4]))) for r in test['rows']}
    valid = len(ids)==len(result['hits'])==len({tuple(h['pixel']) for h in result['hits']})
    return dict(result,accepted=valid)


def compare(pair,now,axes):
    """Only vetoes. A missing terminal band is unknown. Never issue a stop or release token."""
    args = [np.asarray(axes[k]) for k in ('front_m','u','v')]
    reading = bank.aperture.observe(now,*args,axes['half_mm'],axes['length_mm'])
    bands = {k:v['summary'] for k,v in reading['bands'].items()}
    shape = bands['near']['visible'] and bands['middle']['visible'] and not bands['beyond']['visible']
    labels = pair['view']['uncertainty']['labels']
    quiet = labels['direct']=='quiet' and all(v in ('quiet','unresolved') for v in labels.values())
    fits = family(pair['bank'])
    ok = bool(shape and quiet and passive(fits))
    return dict(bands=bands,shape=bool(shape),labels=labels,quiet=quiet,fits=fits,accepted=ok,authority=False)
