"""Causal return evidence from synchronized optical shifts only. No action authority."""
from math import isfinite

from phase4_left_motion import direction
from phase4_shaft_transfer import number
from phase4_stationary_support import normal,LOCAL

UNKNOWN = 'unresolved'
METHODS = ('frozen','outline','outward','both')
TESTS = ('local','current','outward','both','frozen','intersection')
STATES = ('quiet','inward','outward',UNKNOWN)


def require(ok):
    if not ok:
        raise ValueError('invalid optical history')


def cue(sides):
    require(len(sides)==2 and all(x is None or number(x) for x in sides))
    return direction(None if None in sides else sum(sides))


def local_ok(m):
    require(set(m)==set(LOCAL))
    rows = set.intersection(*(set(m[k]['rows']) for k in LOCAL))
    return len(rows)>=3 and all(normal(m[k]) for k in LOCAL)


def prior_excursion(seq):
    # A turn requires an earlier and a later *observed* position on the same side.
    # Retain a missing prefix as unknown. Do not turn a dropped picture into rest.
    require(len(seq)>0)
    for s in seq:
        cue(s)
    movement = []
    for side in zip(*seq,strict=True):
        if None in side:
            movement.append(UNKNOWN)
            continue
        last = side[-1]
        outward = min(side)<-.12 and last-min(side)>.12
        inward = max(side)>.12 and max(side)-last>.12
        movement.append('both' if outward and inward else 'outward' if outward else
                        'inward' if inward else 'none')
    return movement


def observe(seq,local,frozen):
    """Assess the last exposure only. A history cue can abstain, never assert deformation."""
    require(frozen in STATES)
    flags = prior_excursion(seq)
    recent = seq[-1]
    label = cue(recent)
    support = local_ok(local)
    still = all(direction(x)=='quiet' for x in recent)
    out = any(v not in ('none','inward') for v in flags)
    either = any(v!='none' for v in flags)
    def eligible(x):
        return support and still and x=='quiet'
    def guard(flag):
        return UNKNOWN if label=='quiet' and flag else label
    states = dict(frozen=frozen,outline=label,outward=guard(out),both=guard(either))
    tests = dict(local=support,current=eligible(label),outward=eligible(states['outward']),
                 both=eligible(states['both']),frozen=eligible(frozen),
                 intersection=eligible(frozen) and eligible(states['outward']))
    return dict(sides=recent,flags=flags,labels=states,tests=tests,authority=False)


def edge(change,sides):
    """Compare apparent cut lip motion against ipsilateral tool motion in the same axes."""
    cue(sides)
    scatter = change['scatter_mm']
    if (len(change['levels'])<3 or scatter is None or len(scatter)!=3
        or not all(number(x) and 0<=x<=.15 for x in scatter)
        or not all(number(change[k]) for k in ('left_mm','right_mm','opening_mm'))):
        return dict(lips=[None,None],relative=[None,None],narrow_mm=None)
    lips = [change['left_mm'],-change['right_mm']]
    diff = [None if x is None else v-x for v,x in zip(lips,sides,strict=True)]
    require(all(v is None or isfinite(v) for v in diff))
    return dict(lips=lips,relative=diff,narrow_mm=-change['opening_mm'])
