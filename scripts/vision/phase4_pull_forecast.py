"""Forecast remaining optical contraction from two signed observations. No command interface."""
from statistics import median
import math

from s2b_m6a_policy import expected_action

# Microns retained for the next observation. All quantities in the model are in mm.
DELAYS = (0,50,100,150)
AXES = ('corner','chord')


def values(m):
    rows = m['rows']
    if not (m['usable'] is True and m['pair']==[1,14] and 3<=len(rows)<=4
            and rows==sorted(set(rows)) and set(rows)<=set(range(4,8))
            and len(m['ref_mm'])==len(m['cur_mm'])==len(rows)
            and all(math.isfinite(v) and 8.<=v<=18. for v in m['ref_mm']+m['cur_mm'])):
        return None
    x = [a-b for a,b in zip(m['ref_mm'],m['cur_mm'],strict=True)]
    e = median(x)
    mad = median(abs(v-e) for v in x)
    if (abs(m['e_out_mm']-e)<=1.e-9 and abs(m['MAD_out_mm']-mad)<=1.e-9
            and expected_action(e,mad)==m['action']=='would_pull'):
        return dict(zip(rows,x,strict=True))
    return None


def predict(pair):
    """Secant response versus one-to-one transport on exactly the same visible rows."""
    if len(pair)!=2 or any(p['paired'] is not True or p['mode']!='transverse' or
            p['baseline']!='missing' or p['wide']!='inward' or not p['jaw'] for p in pair):
        return None
    if len({i for p in pair for i in p['images']})!=4 or any(len(p['images'])!=2 for p in pair):
        return None
    channels = []
    for k in AXES:
        a,b = [values(p[k]) for p in pair]
        if not a or not b or a.keys()!=b.keys() or any(a[j]<=b[j] for j in a):
            return None
        if min(median(x.values()) for x in (a,b))*1.5<.60:
            return None
        channels.append([(a[j],b[j]) for j in a])
    if any(pair[i]['corner']['rows']!=pair[i]['chord']['rows'] for i in range(2)):
        return None
    result = {}
    for kept in DELAYS:
        travel = .60-kept/1000.
        remaining = .30+kept/1000.
        def estimate(unit):
            lengths = [b-travel*(1. if unit else (a-b)/.60) for data in channels for a,b in data]
            return dict(mm=median(lengths),minimum=min(lengths),maximum=max(lengths),
                        full_request=min(lengths)>.12 and 1.5*min(lengths)>=remaining)
        result[str(kept)] = dict(unit=estimate(True),secant=estimate(False))
    return dict(candidates=result,authority=False)
