"""Freeze a non-executable displacement hypothesis from paired optics only."""
import math

import phase4_bilateral_warning as reader
from phase4_bilateral_warning import require

MODES = ('hold','equal','flagged','independent')


def schedule(mm):
    """Allocate eight single-hand updates, each followed by its own stationary step."""
    require(len(mm)==2 and all(math.isfinite(x) and 0.<=x<=.25 for x in mm) and sum(mm)<=.30)
    if sum(mm)==0.:
        return [[0.,0.] for _ in range(8)]
    # Split the update count to minimize the largest per-hand increment.
    choices = [i for i in range(9) if (i>0)==(mm[0]>0.) and (8-i>0)==(mm[1]>0.)]
    left = min(choices,key=lambda i:max(mm[0]/max(i,1),mm[1]/max(8-i,1)))
    increments = [a/max(n,1) for a,n in zip(mm,(left,8-left),strict=True)]
    require(max(increments)<=.05)
    return [[increments[0],0.] if round((i+1)*left/8)>round(i*left/8) else [0.,increments[1]]
            for i in range(8)]


def forecast(samples,radii,limits):
    """Stop scanning as soon as an outward warning is observed, even on conflict."""
    for i,x in enumerate(samples):
        v = reader.evidence(samples[:i+1],radii,limits)[-1]
        if not v or not any(v['warnings']):
            continue
        channels = x['channels']
        values = reader.measure(channels)
        if any(y is None for y in values.values()) or any(y>=0. for y in values.values()):
            return dict(index=i,reason='discordant',authority=False)
        speeds = channels[reader.PRIMARY]['sides']
        # Widening of the non-alerting side needs independent signs in all available channels.
        mm = [-a if all(q['sides'][j]<0. for q in channels.values()) else 0.
              for j,a in enumerate(speeds)]
        flags = v['warnings']
        if any(f and a==0. for f,a in zip(flags,mm,strict=True)) or max(mm)>.25 or sum(mm)>.30:
            return dict(index=i,reason='unsupported',authority=False)
        # Use matched total travel for independent and equal. Never infer movement of a missing jaw.
        cases = dict(hold=[0.,0.],equal=[sum(mm)/2.]*2,
                     flagged=[a if f else 0. for a,f in zip(mm,flags,strict=True)],independent=mm)
        return dict(index=i,images=x['pair'],warnings=flags,mm=cases,
                    steps={k:schedule(q) for k,q in cases.items()},authority=False)
    return None
