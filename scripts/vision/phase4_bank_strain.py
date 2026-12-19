"""Estimate changes in left and right transverse spans from synchronized, unmarked views."""
import json
import math
import sys

# Nominal support landmark labels 1, 9, 14, 22. The two inner landmarks lie on opposite banks.
# These are optical gauge fractions, not measured coordinates or deformation labels.
FRACTION = (14-9)/(22-1)
SIDES = ('left','right','outer')
MODELS = ('lip','continuous','split','mixed')


def require(value):
    if not value:
        raise ValueError('invalid optical deformation input')


def finite(x):
    return type(x) in (float,int) and math.isfinite(x)


def classify(x):
    if x is None:
        return 'missing'
    require(finite(x))
    return 'would_pull' if x>.12 else 'overstretch_veto' if x<-.12 else 'in_band'


def point(a,b,f):
    require(finite(f) and 0.<=f<=1.)
    return (1.-f)*a+f*b if finite(a) and finite(b) else None


def estimate(item):
    require(set(item)=={'jaw','shaft','left','right','anchor','mad'})
    require(all(x is None or finite(x) for x in item.values()))
    a,r = item['jaw'],item['shaft']
    b = -r if r is not None else None
    x,y = item['left'],item['right']
    def minus(x,y):
        return x-y if x is not None and y is not None else None
    # x9 and x14 are displacements along one image-derived axis. Positive runs from left to right.
    uncut = (point(a,b,(1.-FRACTION)/2.),point(a,b,(1.+FRACTION)/2.))
    cut = (point(x,a,FRACTION),point(y,b,FRACTION))
    middle = tuple(point(c,d,.5) for c,d in zip(uncut,cut,strict=True))
    spans = {}
    for name,(x9,x14) in zip(MODELS,[(x,y),uncut,cut,middle],strict=True):
        change = dict(left=minus(a,x14),right=minus(x9,b),outer=minus(a,b))
        # Only the original left gauge has a loaded-to-parked optical reference.
        v = change['left']
        absolute = item['anchor']+v if finite(item['anchor']) and finite(v) else None
        state = classify(absolute)
        if not finite(item['mad']) or item['mad']<0.:
            state = 'missing'
        elif item['mad']>.15:
            state = 'dispersion'
        spans[name] = dict(change=change,left_mm=absolute,action=state)
    bounds = {}
    for side in SIDES:
        values = [spans[k]['change'][side] for k in MODELS]
        bounds[side] = [min(values),max(values)] if all(map(finite,values)) else None
    actions = {v['action'] for v in spans.values()}
    decision = next(iter(actions)) if len(actions)==1 and not actions&{'dispersion','missing'} else 'unresolved'
    return dict(models=spans,bounds=bounds,agreement=decision,authority=False)


if __name__=='__main__':
    print(json.dumps(estimate(json.load(sys.stdin)),allow_nan=False))
