"""Image-only third-park support proposal. No trial identity, kinematics or contact labels."""
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('vision','learn')]

import phase4_aperture_state as aperture
import phase4_stationary_peaks as peaks
from phase4_material_transport import validate,project,K,fingerprint,require

FIELDS = ('rgb','depth','valid')
META = ('front_m','u','v','half_mm','xyz')
# Earlier optical envelopes, never a substitute for the three physical width checks.
UPPER = (1.4200000000000002,.30000000000000027)


def width(view):
    seq = [x for x in view['sections'] if x]
    if len(seq)<3 or any(len({tuple(x['banks'][i]) for x in seq})!=len(seq) for i in (0,1)):
        return None
    arr = np.array([x['width'] for x in seq])
    require(np.isfinite(arr).all() and (arr>0).all())
    m = np.median(arr)
    return float(m) if np.median(abs(arr-m))<=.15 else None


def side_state(evidence,index):
    if not evidence['observed']:
        return 'unknown'
    channels = [evidence['channels'][k] for k in peaks.FEATURES]
    # Both forward and reverse estimates must have the expected projection sign,
    # independently in texture and outline. This says nothing about absolute travel.
    if all(p['direction']==1-2*index and p['mm']<0. for p in channels):
        return 'out'
    if evidence['center'] and all(p['direction']==0 for p in channels):
        return 'still'
    return 'unknown'


def decision(widths,since_second,increment,screen):
    sides = [side_state(screen['sides'][k],i) for i,k in enumerate(peaks.shaft.SIDES)]
    p,q = widths[-2:]
    grew = increment['opening_mm']
    scatter = increment['scatter_mm']
    valid = (None not in (*widths,since_second,grew) and scatter is not None and
             np.isfinite([*widths,since_second,grew,*scatter]).all() and
             len(scatter)==3 and 0.<=min(scatter)<=max(scatter)<=.15)
    wider = bool(valid and q>p and grew>scatter[2] and (q>UPPER[0] or since_second>UPPER[1]))
    proposal = [False,False]
    if wider and 'unknown' not in sides:
        proposal = [x=='out' for x in sides]
    return dict(sides=sides,wider=wider,return_sides=proposal,cut=False,release=False)


def evaluate(raw):
    require(raw.files==list(META)+[k+str(i) for i in range(5) for k in FIELDS])
    front,u,v,half,xyz = (raw[k] for k in META)
    require(xyz.ndim==2 and xyz.shape[1]==3 and np.isfinite(xyz).all() and (xyz[:,2]>0.).sum()>=3)
    centre = np.median(project(xyz[xyz[:,2]>0.]),axis=0)
    frames = [tuple(raw[k+str(i)] for k in FIELDS) for i in range(5)]
    ids = [fingerprint(x) for x in frames]
    require(len(set(ids))==5)
    views = []
    for f in frames[:3]:
        validate(f)
        views.append(aperture.observe(f[:2],front,u,v,K,centre,float(half)))
    parts = [peaks.shaft.components(f) for f in frames[3:]]
    screen = peaks.screen(peaks.shaft.compare(*parts,u),u)
    widths = [width(x) for x in views]
    delta,inc = [aperture.direct.difference(x,views[-1],u,K) for x in views[:2]]
    choice = decision(widths,delta['opening_mm'],inc,screen)
    return dict(images=ids,views=views,widths=widths,change=delta,increment=inc,screen=screen,choice=choice)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(evaluate(raw),allow_nan=False))
