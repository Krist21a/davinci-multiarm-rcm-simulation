"""Causal shadow readings. No motion, time, slot, or physical labels."""
from math import isfinite

import phase4_global_uncertainty as interval
from phase4_approach_interval_reader import approaching


def signed(previous,current,radii,limits):
    vote = interval.screen(current,radii)['labels']['combined']
    direct = all(interval.direction(current[k])=='quiet' for k in interval.SOURCES)
    falling = approaching(previous,current,radii)
    bounds = None
    if vote=='unresolved' and direct and falling:
        if not (len(limits)==2 and all(type(x) is float and isfinite(x) for x in limits)
                and limits[0]<=0.<=limits[1]):
            raise ValueError('invalid error envelope')
        bounds = [current[interval.PRIMARY]+x for x in limits]
    quiet = bool(bounds and all(interval.direction(v)=='quiet' for v in bounds))
    return dict(original=vote,agreement=direct,falling=falling,bounds=bounds,added=quiet,
                label='quiet' if quiet else vote,authority=False)


def causal(stream,radii,limits):
    """One additional read using the same reference, provided all views agree on stationarity."""
    previous = reference = None
    ids = set()
    results = []
    for images,measurement in stream:
        if len(images)!=2 or len(set(images))!=2 or ids.intersection(images):
            raise ValueError('reused or incomplete images')
        ids.update(images)
        fresh = signed(previous,measurement,radii,limits)
        static = bool(reference and all(measurement[k] is not None and previous[k] is not None and
                      abs(measurement[k]-previous[k])<=.01 for k in interval.SOURCES))
        repeat = signed(reference,measurement,radii,limits) if static else None
        reference = previous if fresh['added'] else None
        results.append(dict(images=list(images),fresh=fresh,stationary=static,repeat=repeat,
                            label=repeat['label'] if repeat else fresh['label']))
        previous = measurement
    return results
