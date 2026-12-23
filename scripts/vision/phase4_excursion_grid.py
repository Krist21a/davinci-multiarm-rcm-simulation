"""Diagnostic return eligibility. All histories consist only of apparent optical shifts."""
from math import isfinite

from phase4_return_memory import prior_excursion
from phase4_centre_bounds import predict,PULL,NORMAL,UNKNOWN,require

MODES = ('separate','both','outward','returning')


def classify(prefix):
    """Only use observations up to the current image. No elapsed time or trajectory IDs."""
    require(len(prefix)>0)
    left,right = prefix[-1]
    current = predict(left,right)['votes']
    votes = dict(separate=current['separate'],both=current['both'],outward=UNKNOWN,returning=UNKNOWN)
    result = dict(votes=votes,outside=None,returning=False,authority=False)
    if any(a is None or b is None for a,b in prefix):
        return result
    for a,b in prefix:
        require(len(a)==2 and len(b)==4 and all(type(v) in (int,float) and isfinite(v)
                for v in (*a,*b)) and max(a)-min(a)<=.05 and max(b)-min(b)<=.05)
    # A single previously observed outward excursion on any optical patch vetoes.
    flags = [prior_excursion([(a[i],b[j]) for a,b in prefix])
             for i in range(2) for j in range(4)]
    result['outside'] = any(x in ('outward','both') for pair in flags for x in pair)
    if not result['outside']:
        votes['outward'] = current['both']
        # Both arms must show a return from the same earlier inward excursion.
        # Take extremes over the channels, including their disagreement.
        result['returning'] = any(min(a)>.12 and min(b)>.12 and
                min(a)-max(left)>.12 and min(b)-max(right)>.12 for a,b in prefix[:-1])
        if result['returning']:
            votes['returning'] = current['both']
    return result


def forecast(prefix,travel_um):
    """Translate the last optical readings by hypothetical travel, no new observation."""
    require(len(travel_um)==2 and all(type(v) is int and 0<=v<=300 for v in travel_um))
    sample = tuple(None if x is None else [v-d*.001 for v in x]
                   for x,d in zip(prefix[-1],travel_um,strict=True))
    return classify([*prefix,sample])
