"""Empirical residual intervals for instrument separation. No actuation or grip claim."""
import math

from phase4_left_motion import direction

PRIMARY = 'jaw_texture'
WIDE = ('wide_texture','wide_outline')
SOURCES = (PRIMARY,*WIDE)
METHODS = ('direct','interval','wide_motion','combined')
UNKNOWN = 'unresolved'


def endpoints(mm,radius):
    if radius is None or mm is None:
        return dict(state=UNKNOWN,bounds=None)
    if not all(type(v) in (int,float) and math.isfinite(v) for v in (mm,radius)) or radius<0.:
        raise ValueError('invalid estimate or empirical error radius')
    lo,hi = mm-radius,mm+radius
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError('invalid interval')
    result = direction(lo) if direction(lo)==direction(hi) else UNKNOWN
    return dict(state=result,bounds=[lo,hi])


def screen(measured,radii):
    if set(measured)!=set(SOURCES) or set(radii)!=set(SOURCES):
        raise ValueError('expected three optical measurements and error radii')
    ranges = {k:endpoints(measured[k],radii[k]) for k in SOURCES}
    a,b = [ranges[k]['state'] for k in WIDE]
    move = a if a==b and a in ('inward','outward') else UNKNOWN
    fixed = ranges[PRIMARY]['state']
    # Secondary evidence can identify large motion when the HD jaw is missing.
    # It can never declare quiet, resolve an uncertain HD interval, or override a veto.
    combined = move if measured[PRIMARY] is None else fixed
    if measured[PRIMARY] is not None and move!=UNKNOWN and fixed!=move:
        combined = UNKNOWN
    return dict(ranges=ranges,labels=dict(direct=direction(measured[PRIMARY]),interval=fixed,
                wide_motion=move,combined=combined),authority=False)
