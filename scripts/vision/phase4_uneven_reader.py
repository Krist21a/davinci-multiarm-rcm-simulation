"""Estimate signed hand imbalance from stationary paired optics. No task, motion or state input."""
from statistics import median
import math

from phase4_bilateral_warning import measure,require,SOURCES

WIDE = tuple(SOURCES[1:])


def gains(calibration):
    require(len(calibration)==4)
    for x in calibration:
        measure(x)
        require(all(q is not None and q>0. for k in WIDE for q in x[k]['sides']))
    return {k:[1.5/median(x[k]['sides'][i] for x in calibration) for i in range(2)] for k in WIDE}


def side(delta):
    return 'left' if delta>.12 else 'right' if delta<-.12 else 'even'


def observe(channels,scale):
    measure(channels)
    require(list(scale)==list(WIDE) and all(len(x)==2 and all(math.isfinite(a) and a>0. for a in x)
                                          for x in scale.values()))
    if any(channels[k]['mm'] is None or min(channels[k]['sides'])<=.12 for k in WIDE):
        return dict(side='unknown',raw='unknown',estimate=None,offsets=None)
    values = {k:[u*v for u,v in zip(channels[k]['sides'],scale[k],strict=True)] for k in WIDE}
    offsets = [values[k][0]-values[k][1] for k in WIDE]
    agree = {side(z) for z in offsets}
    raw = channels['wide_texture']['sides']
    return dict(side=side(offsets[0]) if len(agree)==1 else 'unknown',raw=side(raw[0]-raw[1]),
                estimate=values['wide_texture'],offsets=offsets)


def forecast(pair,scale):
    require(len(pair)==2 and all(len(x['images'])==len(set(x['images']))==5 for x in pair))
    ids = [x['images'] for x in pair]
    require(ids[0][:3]==ids[1][:3] and len(set(ids[0]+ids[1]))==7)
    views = [observe(x['channels'],scale) for x in pair]
    def confirm(key):
        a,b = (v[key] for v in views)
        return a if a==b else 'unknown'
    stable = all(v['estimate'] is not None for v in views) and all(
        abs(x-y)<=.01 for x,y in zip(views[0]['estimate'],views[1]['estimate'],strict=True))
    return dict(views=views,stable=stable,raw=confirm('raw'),side=confirm('side') if stable else 'unknown',
                authority=False)
