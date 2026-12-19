"""Track the visual midpoint or one bank of a slit from its first parked reference."""
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('vision','learn')]

import phase4_material_transport as prior
from phase4_material_transport import K,SCALE,local,project,require,validate,fingerprint
import phase4_aperture_state as aperture
from phase4_left_motion import jointly,UNKNOWN

OUTER = ('corner','jaw')
INNER = ('midpoint','bank')
MODES = ('chord','transverse')
METHODS = tuple('_'.join((mode,outer,inner)) for mode in MODES for outer in OUTER for inner in INNER)


def offsets(loaded,parked,u):
    """Keep each row's measured width change, and all missing rows, through the cut."""
    values = []
    for p in (loaded,parked):
        require(p.shape==(4,2,3) and np.isfinite(p).all())
        vec = 1000.*(p[:,1]-p[:,0])
        length = np.linalg.norm(vec,axis=1)
        projection = vec@u
        ok = (p[:,:,2]>0.).all(1)&(length>=8.)&(length<=18.)
        values.append(dict(chord=np.where(ok,length,np.nan),
                           transverse=np.where(ok&(projection>=8.)&(projection<=18.),projection,np.nan)))
    return {mode:values[0][mode]-values[1][mode] for mode in MODES}


def summarize(x):
    rows = np.flatnonzero(np.isfinite(x))
    r = dict(rows=(rows+4).tolist(),mm=None,mad=None,action='missing')
    if len(rows)>=3:
        v = x[rows]
        e = float(np.median(v))
        mad = float(np.median(abs(v-e)))
        r.update(mm=e,mad=mad,action='dispersion' if mad>.15 else
                 'would_pull' if e>.12 else 'overstretch_veto' if e<-.12 else 'in_band')
    return r


def hypotheses(change,jaw,initial):
    """Keep simultaneous hypotheses. Levels are optical sections, never assigned to material rows."""
    result = {}
    a,b,c = (change[x] for x in ('left_mm','right_mm','corner_mm'))
    spread = change['scatter_mm']
    supported = (None not in (a,b,c,jaw) and np.isfinite([a,b,c,jaw]).all()
                 and len(change['levels'])>=3 and spread is not None and max(spread)<=.15)
    witness = bool(supported and jointly(jaw,c)!=UNKNOWN)
    for mode in MODES:
        for outer in OUTER:
            for inner in INNER:
                key = '_'.join((mode,outer,inner))
                delta = None
                if supported:
                    end = (a+b)/2. if inner=='midpoint' else b
                    delta = (jaw if outer=='jaw' else c)-end
                result[key] = summarize(initial[mode]+delta if delta is not None else np.full(4,np.nan))
    return dict(widths=result,agreement=agreement(result,witness),witness=witness)


def agreement(result,witness):
    """Require all eight corroborating readings. The range is not a statistical confidence bound."""
    values = [result[k] for k in METHODS]
    ok = [m['mm'] for m in values if m['action'] in ('would_pull','overstretch_veto','in_band')]
    states = {m['action'] for m in values}
    span = [min(ok),max(ok)] if len(ok)==len(METHODS) else None
    state = (values[0]['action'] if span is not None and witness and len(states)==1 and
             span[1]-span[0]<=.15 else 'unresolved')
    return dict(state=state,interval=span)


def measure(a,b,centre,axes,half):
    first,last = [aperture.observe(f[:2],*axes,K,centre,half) for f in (a,b)]
    change = aperture.direct.difference(first,last,axes[1],K)
    jaw = None
    if first['corner'] and last['corner']:
        hit = local.track(a[:2],b[:2],centre,'jaw',SCALE)
        if hit and hit['valid']:
            uv = np.subtract(hit['forward']['uv'],hit['backward']['uv'])*.5
            jaw = float(-1000.*first['corner']['z']*(uv/K[:2])@axes[1,:2])
    return change,jaw


def evaluate(raw):
    names = ('rgb','depth','valid')
    n = (len(raw.files)-4)//3
    require(3<=n<=7 and raw.files==['loaded','parked','axes','half']+
            [f'{name}_{i}' for i in range(n) for name in names])
    first,second,axes = (raw[name] for name in ('loaded','parked','axes'))
    half = float(raw['half'])
    require(axes.shape==(3,3) and np.isfinite(axes).all())
    initial = offsets(first,second,axes[1])
    for value in initial.values():
        require(np.isfinite(value).sum()>=3)
    centre = np.median(project(second[second[:,0,2]>0.,0]),axis=0)
    images,steps = [],[]
    for i in range(n):
        frame = tuple(raw[f'{name}_{i}'] for name in names)
        validate(frame)
        mark = fingerprint(frame)
        require(mark not in images)
        images.append(mark)
        if i==0:
            require(np.all(prior.lift(frame,first)[:,:,2]>0.))
        elif i==1:
            park = frame
        else:
            t0 = perf_counter_ns()
            change,jaw = measure(park,frame,centre,axes,half)
            observed = hypotheses(change,jaw,initial)
            ms = (perf_counter_ns()-t0)*1.e-6
            for source,target in ((park,frame),(frame,park)):
                rgb,z,v = source
                invalid = rgb,np.zeros_like(z),np.zeros_like(v)
                broken = (invalid,target) if source is park else (target,invalid)
                failed = hypotheses(*measure(*broken,centre,axes,half),initial)
                require(all(m['action']=='missing' for m in failed['widths'].values())
                        and failed['agreement']['state']=='unresolved')
            steps.append(dict(observed,change=change,jaw=jaw,ms=ms,negatives=2))
    return dict(images=images,initial={k:summarize(v) for k,v in initial.items()},steps=steps)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(evaluate(raw),allow_nan=False))
