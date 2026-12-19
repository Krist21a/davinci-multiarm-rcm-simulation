"""Stationary support hypothesis. No decision to pull, cut, release or clear a veto."""
import math

from phase4_left_motion import direction
import phase4_global_uncertainty as uncertainty

LOCAL = ('jaw_axis','fraction_transverse')
METHODS = ('local','width','joint')


def normal(m):
    rows = m['rows']
    if m['action']!='in_band':
        return False
    if (not 3<=len(rows)<=4 or rows!=sorted(set(rows)) or
            any(type(r) is not int or not 4<=r<=7 for r in rows)):
        return False
    e,mad = m['mm'],m['mad']
    return (all(type(v) in (int,float) and math.isfinite(v) for v in (e,mad))
            and 0.<=mad<=.15 and abs(e)<=.12)


def evidence(pair,local,radii):
    """Evaluate one instant. Never reuse an earlier current estimate or impute a missing side."""
    values = {}
    still = True
    for k in uncertainty.SOURCES:
        x,y = pair[k]['sides']
        if not all(v is None or type(v) in (float,int) and math.isfinite(v) for v in (x,y)):
            raise ValueError('invalid side')
        total = None if x is None or y is None else x+y
        if total!=pair[k]['mm'] or direction(total)!=pair[k]['state']:
            raise ValueError('inconsistent motion')
        values[k] = total
        still = still and direction(x)==direction(y)=='quiet'
    interval = uncertainty.screen(values,radii)
    width = interval['labels']['combined']=='quiet'
    common = sorted(set.intersection(*(set(local[k]['rows']) for k in LOCAL)))
    support = len(common)>=3 and all(normal(local[k]) for k in LOCAL)
    return dict(consistent=dict(local=support,width=width,joint=bool(support and width and still)),
                stationary=still,common=common,bounds=interval['ranges']['jaw_texture']['bounds'],authority=False)
