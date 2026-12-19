"""Passive image evidence for an unresolved stationary side. No new travel or blade permit."""
from unittest.mock import patch

import numpy as np

import phase4_return_reader as baseline
from phase4_return_reader import aperture,require,K,project,validate,width,fingerprint

DENSE = (1.5,1.75,2.,2.25,2.5,2.75,3.)


def resample(frames,geometry,xyz,view):
    """Same three HD images, same native pixels, and the unchanged wide evidence."""
    require(len(frames)==3 and [fingerprint(x) for x in frames]==view['images'][:3])
    centre = np.median(project(xyz[xyz[:,2]>0.]),axis=0)
    front,u,v = [np.asarray(geometry[k],float) for k in ('front_m','u','v')]
    views = []
    with patch.object(aperture,'LEVELS',DENSE),patch.object(aperture.direct,'LEVELS',DENSE):
        for frame,old in zip(frames,view['views'],strict=True):
            validate(frame)
            q = aperture.observe(frame[:2],front,u,v,K,centre,geometry['half_mm'])
            require(q['sections'][::2]==old['sections'])
            views.append(q)
        change,inc = [aperture.direct.difference(q,views[2],u,K) for q in views[:2]]
    widths = [width(q) for q in views]
    # Retain a majority of all scheduled levels even if the original minimum was three.
    if min(len(q['levels']) for q in (change,inc))<4:
        inc = dict(inc,opening_mm=None)
    choice = baseline.decision(widths,change['opening_mm'],inc,view['screen'])
    return dict(view,widths=widths,increment=inc,change=change,views=views,choice=choice)



def labels(screen,delta):
    gap = delta['opening_mm']
    bank = [delta['left_mm'],delta['right_mm']]
    spread = delta['scatter_mm']
    if (None in (gap,*bank) or spread is None or len(spread)!=3 or
            not np.isfinite([gap,*bank,*spread]).all() or min(spread)<0. or max(spread)>.15):
        return ['unknown','unknown']
    states = []
    for i,key in enumerate(('left','right')):
        obs = screen['sides'][key]
        current = baseline.side_state(obs,i)
        channels = obs['channels']
        # Same bracket as the existing peak observer: both integer peaks at
        # zero and at least one forward/reverse interval straddles zero.
        bracket = (obs['observed'] and obs['center'] and obs['unresolved']
                   and all(channels[k]['center'] for k in baseline.peaks.FEATURES)
                   and any(channels[k]['span_px'][0]<=0.<=channels[k]['span_px'][1]
                           for k in baseline.peaks.FEATURES))
        if current=='unknown' and bracket and abs(bank[i])<=spread[i]:
            current = 'still'
        states.append(current)
    return states


def inspect(view):
    widths,inc,screen = view['widths'],view['increment'],view['screen']
    original = baseline.decision(widths,view['change']['opening_mm'],inc,screen)
    sides = labels(screen,inc)
    request = [False,False]
    if original['wider'] and 'unknown' not in sides:
        request = [v=='out' for v in sides]
    return dict(sides=sides,wider=original['wider'],return_sides=request,cut=False,release=False)
