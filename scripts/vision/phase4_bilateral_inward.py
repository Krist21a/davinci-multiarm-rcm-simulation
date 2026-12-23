"""One-sided optical diagnostic at a fixed second park. Never infer a healthy grip."""
from math import isfinite

from phase4_tooth_request import calibration,bounds,direction,require

METHODS = ('combined','texture','agreement','reserve')


def inward(patches,channels):
    """No identity, disturbance, time, command history, pose or support labels."""
    result = dict(votes=dict.fromkeys(METHODS,False),minimum_mm=None,authority=False)
    if channels is None:
        return result
    gains,radii = calibration()
    total = bounds.screen(direction.measure(channels),radii)
    votes = result['votes']
    votes['combined'] = total['labels']['combined']=='inward'
    if not votes['combined'] or patches is None or patches['mm'] is None:
        return result
    require(not patches['authority'] and set(patches['patches'])=={'joint','teeth'})
    native = [patches['patches'][k]['mm'] for k in ('joint','teeth')]
    require(all(type(d) in (int,float) and isfinite(d) for d in native) and
            abs(native[0]-native[1])<=.05 and sum(native)*.5==patches['mm'])
    side = {}
    for k in direction.WIDE:
        pair = channels[k]['sides']
        side[k] = [None if a is None else a*g for a,g in zip(pair,gains[k],strict=True)]
    right = side['wide_texture'][1]
    votes['texture'] = right is not None and min(*native,right)>.12
    signals = native+side['wide_texture']+side['wide_outline']
    if None in signals:
        return result
    require(all(isfinite(x) for x in signals))
    least = result['minimum_mm'] = min(signals)
    votes['agreement'] = least>.12
    # Stress test the sign after removing one full slip allowance from each
    # displacement. This margin is not a calibrated error bound on the sheet.
    votes['reserve'] = least>.12+.15
    return result
