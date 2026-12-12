"""Paired retractor control in millimetres. No simulator dependency."""
import math


def decision(spec, mode, pull, strain):
    if mode not in ('fixed', 'feedback'):
        raise ValueError('unregistered mode')
    lo, hi = spec['pull_bounds_mm']
    if not (math.isfinite(strain) and .02 <= strain <= .25 and lo <= pull <= hi):
        raise ValueError('invalid control input')
    error = spec['target']-strain
    request = 0. if abs(error) <= spec['deadband'] else error*spec['gain_mm']
    step = spec['max_step_mm']
    limited = min(step, max(-step, request))
    proposed = min(hi, max(lo, pull+limited))
    applied = proposed if mode == 'feedback' else pull
    return dict(measured=strain, error=error, before_mm=pull, request_mm=request,
                rate_limited=abs(request) > step, saturated=not lo <= pull+limited <= hi,
                proposed_mm=proposed, after_mm=applied, delta_mm=applied-pull)
