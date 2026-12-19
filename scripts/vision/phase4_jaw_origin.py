"""Loaded-to-current contact proxy. Image-only estimates, never a contact certificate."""
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k) for k in ('vision','learn')]

import phase4_bank_transport as bank
from phase4_bank_transport import local,project,require,fingerprint,K,SCALE,summarize,offsets
from phase4_endpoint_motion import supported

DIRECT = ('jaw_axis','jaw_chord')
BRIDGE = ('axis_bank','chord_bank')
METHODS = ('original_bank',*DIRECT,*BRIDGE)
FIELDS = ('rgb','depth','valid','stations')


def inspect(frame,stations):
    bank.validate(frame)
    require(stations.shape==(4,2,3) and stations.dtype==np.float64 and np.isfinite(stations).all())
    require(np.all((stations[:,:,2]>=0.)&(stations[:,:,2]<.30)))
    return fingerprint(frame)


def depth_support(frame,points):
    # Enforce a current valid measured ray close to each station. Never copy earlier depth.
    ok = points[:,2]>0.
    for i in np.flatnonzero(ok):
        p = points[i]
        x,y = np.rint(project(p)).astype(int)
        depth = frame[1]
        if not (0<=x<depth.shape[1] and 0<=y<depth.shape[0] and frame[2][y,x]
                and abs(float(depth[y,x])-p[2])<=.003):
            ok[i] = False
    return ok


def register(a,b,anchor,u):
    """Infer motion along u from two-way jaw flow and the calibrated projection Jacobian."""
    x = anchor[:,0]
    keep = depth_support(a,x)
    if keep.sum()<3:
        return None
    centre = np.median(project(x[keep]),axis=0)
    hit = local.track(a[:2],b[:2],centre,'jaw',SCALE)
    if not supported(hit):
        return None
    flow = .5*np.subtract(hit['forward']['uv'],hit['backward']['uv'])
    c = np.median(x[keep],axis=0)
    end = (K[2:]-project(c)-flow)/K[:2]
    # Find alpha such that (c_xy + alpha u_xy) / (c_z + alpha u_z) = end.
    h = u[:2]-end*u[2]
    require(float(h@h)>.1)
    metres = float((end*c[2]-c[:2])@h/(h@h))
    if c[2]+metres*u[2]<=0.:
        return None
    mismatch = float(np.linalg.norm(project(c+metres*u)-project(c)-flow))
    if mismatch>1.5*SCALE:
        return None
    return dict(mm=metres*1000.,error_px=mismatch,flow=flow.tolist(),cycle_hd=hit['cycle_hd'],
                minimum_score=min(hit[k]['score'] for k in ('forward','backward')))


def estimate(first,now,anchor,current,u):
    """A jaw offset is a displacement hypothesis, not a re-detected material point."""
    match = register(first,now,anchor,u)
    empty = np.full(4,np.nan)
    if match is None:
        return dict(transverse=empty,chord=empty),None
    ref = anchor.copy()
    ref[~depth_support(first,ref[:,0]),0] = 0.
    ref[~depth_support(first,ref[:,1]),1] = 0.
    here = ref.copy()
    here[:,1] = current[:,1]
    here[~depth_support(now,here[:,1]),1] = 0.
    keep = here[:,0,2]>0.
    here[keep,0] += match['mm']*.001*u
    require(np.all(here[keep,0,2]>0.))
    return offsets(ref,here,u),match


def decide(values):
    rows = [summarize(x) for x in values]
    states = {m['action'] for m in rows}
    valid = [m for m in rows if m['action'] not in ('missing','dispersion')]
    bounds = [min(m['mm'] for m in valid),max(m['mm'] for m in valid)] if len(valid)==len(rows) else None
    known = bool(bounds and len(states)==1 and bounds[1]-bounds[0]<=.15
                 and len(set.intersection(*(set(m['rows']) for m in rows)))>=3)
    return dict(action=rows[0]['action'] if known else 'unresolved',bounds=bounds)


def evaluate(raw):
    require(len(raw.files)>=2+3*len(FIELDS) and (len(raw.files)-2)%len(FIELDS)==0)
    n = (len(raw.files)-2)//len(FIELDS)
    require(raw.files==['axes','half']+[f'{k}_{i}' for i in range(n) for k in FIELDS])
    axes,half = raw['axes'],float(raw['half'])
    require(axes.shape==(3,3) and np.isfinite(axes).all() and .15<half<.45
            and np.allclose(axes[1:]@axes[1:].T,np.eye(2),atol=1.e-6,rtol=0.))
    u = axes[1]
    ids,outputs = [],[]
    for i in range(n):
        rgb,z,v,stations = [raw[f'{k}_{i}'] for k in FIELDS]
        frame = (rgb,z,v)
        digest = inspect(frame,stations)
        require(digest not in ids)
        ids.append(digest)
        if i==0:
            first,anchor = frame,stations
            continue
        start = perf_counter_ns()
        values,match = estimate(first,frame,anchor,stations,u)
        direct = [values['transverse'],values['chord']]
        if i==1:
            park = frame
            original = offsets(anchor,stations,u)['chord']
            centre = np.median(project(stations[stations[:,0,2]>0.,0]),axis=0)
            origin = direct
            initial = dict(original=summarize(original),match=match,
                methods={k:summarize(x) for k,x in zip(DIRECT,direct,strict=True)})
        else:
            delta,jaw = bank.measure(park,frame,centre,axes,half)
            old = bank.hypotheses(delta,jaw,dict(chord=original,transverse=original))['widths']['chord_jaw_bank']
            shift = jaw-delta['right_mm'] if old['mm'] is not None else np.nan
            bridged = [x+shift for x in origin]
            readings = dict(original_bank=old,**{k:summarize(x) for k,x in zip(
                DIRECT+BRIDGE,direct+bridged,strict=True)})
            outputs.append(dict(match=match,methods=readings,agreement=decide(direct+bridged),
                increment=float(shift) if np.isfinite(shift) else None,
                ms=(perf_counter_ns()-start)*1.e-6))
        # Both missing-depth tests reuse only the current pair and cannot borrow later images.
        for a,b in ((first,frame),(frame,first)):
            blank = a[0],np.zeros_like(a[1]),np.zeros_like(a[2])
            x,y = (blank,b) if a is first else (b,blank)
            invalid,hit = estimate(x,y,anchor,stations,u)
            require(hit is None and all(not np.isfinite(p).any() for p in invalid.values()))
    return dict(images=ids,origin=initial,outputs=outputs,negatives=2*(n-1),authority=False)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(evaluate(raw),allow_nan=False))
