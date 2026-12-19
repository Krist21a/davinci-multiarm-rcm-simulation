"""Calibrate optical shaft motion to commanded displacement, separately per side.

Fit only with previous fixture commands. Application uses a frozen table and two
frame-derived readings. No tool pose, control state, motion label or material input.
"""
from math import copysign,isfinite
from statistics import median

from phase4_left_motion import direction

CHANNELS = ('wide_texture','wide_outline')
METHODS = ('raw','linear','monotone')
UNKNOWN = 'unresolved'


def require(test):
    if not test:
        raise ValueError('invalid shaft calibration')


def number(x):
    return type(x) in (float,int) and isfinite(x)


def fit(samples):
    """Pool signs and keep the origin fixed. Enforce monotone response versus excursion."""
    groups = {}
    for measured,command in samples:
        require(number(command) and abs(command)<=.300001)
        if measured is None or not command:
            continue
        require(number(measured))
        groups.setdefault(abs(command),[]).append(measured*(1 if command>0 else -1))
    columns = [(key,median(values)) for key,values in sorted(groups.items())]
    require(len(columns)>=3 and all(q>0. and v>0. for q,v in columns))
    slope = sum(v*q for q,v in columns)/sum(v*v for _,v in columns)
    blocks = []
    for q,v in columns:
        blocks.append([(q,v)])
        def level(b):
            return sum(t[1] for t in b)/len(b)
        while len(blocks)>1 and level(blocks[-2])>=level(blocks[-1]):
            blocks[-2:] = [blocks[-2]+blocks[-1]]
    knots = [[0.,0.]]+[[level(b),sum(t[0] for t in b)/len(b)] for b in blocks]
    require(len(knots)>=3 and isfinite(slope) and slope>0.)
    return dict(slope=slope,knots=knots,n=sum(len(a) for a in groups.values()))


def project(x,model,method):
    require(method in METHODS and (x is None or number(x)))
    if x is None or method=='raw':
        return x
    if method=='linear':
        return x*model['slope']
    knots = model['knots']
    require(knots[0]==[0.,0.] and len(knots)>=3 and all(
            a<c and b<d and number(c) and number(d) for (a,b),(c,d) in zip(knots,knots[1:])))
    # Outside the observed range use the final origin-to-knot slope, never clip a large excursion.
    for (a,b),(c,d) in zip(knots,knots[1:]):
        if abs(x)<=c:
            return copysign(b+(d-b)*(abs(x)-a)/(c-a),x)
    return x*knots[-1][1]/knots[-1][0]


def estimate(inputs,models):
    require(list(inputs)==list(models)==list(CHANNELS) and all(
            len(inputs[k])==len(models[k])==2 for k in CHANNELS))
    answers = {}
    for method in METHODS:
        values = {k:[project(v,m,method) for v,m in zip(inputs[k],models[k],strict=True)] for k in CHANNELS}
        decisions = {}
        for k,pair in values.items():
            decisions[k] = [direction(v) for v in pair]
        a,b = [decisions[k] for k in CHANNELS]
        decisions['agreement'] = [x if x==y else UNKNOWN for x,y in zip(a,b,strict=True)]
        answers[method] = dict(mm=values,labels=decisions)
    return dict(methods=answers,authority=False)
