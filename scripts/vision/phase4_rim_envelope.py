"""Bound raw image displacement before any registration. Only estimates projected movement."""
import numpy as np

import phase4_flank_ribbons as rim
from phase4_flank_ribbons import require,LEVELS,SIDES,surface,local


def evaluate(levels,scale,pitch):
    baseline = rim.evaluate(levels,scale)
    require(.70<pitch<1.10 and np.isfinite([pitch,scale]).all())
    metric = {}
    layers = {}
    for key,sides in levels.items():
        metric[key] = {}
        for side,seq in sides.items():
            # Each crossing lies between two adjacent pixels. Reserve half a pixel per image.
            metric[key][side] = [None if r['distances'] is None else
                                  (r['distances']['peak']+1.)*pitch/scale for r in seq]
        layers[key] = all(m is not None and m<=.12 for pair in metric[key].values() for m in pair)
    shared = baseline['shared']
    return dict(layers=layers,shared=shared,projected_mm=metric,
                stable=all(layers.values()) and all(len(s)>=3 for s in shared.values()))


def observe(references,now,axes):
    raw = rim.observe(references,now,axes)
    pitch = surface.basis(axes)[2]
    return dict(raw,pitch=pitch,votes=evaluate(raw['levels'],raw['scale'],pitch))


def verify(rim_reading,normal):
    require(rim_reading['images']==normal['images'] and len(set(normal['images']))==3
            and not rim_reading['authority'] and not normal['authority']
            and len(normal['comparisons'])==2)
    tests = evaluate(rim_reading['levels'],rim_reading['scale'],rim_reading['pitch'])
    require(tests==rim_reading['votes'])
    comparisons = [surface.evaluate(r['tiles']) for r in normal['comparisons']]
    common = sorted(set.intersection(*(set(r['common']) for r in comparisons)))
    require(common==normal['common'] and comparisons==[r['verdict'] for r in normal['comparisons']])
    return bool(tests['stable'] and len(common)>=3 and all(r['tests']['normal'] for r in comparisons))
