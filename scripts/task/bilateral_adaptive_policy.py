"""Bounded setup corrections. No scenario, friction or controller-state inputs."""
import math

import numpy as np


def thickness_angle(cfg, angle, layer_m):
    if not (math.isfinite(angle) and angle >= cfg['minimum_angle_rad']
            and math.isfinite(layer_m) and layer_m > 0):
        raise ValueError('invalid aperture or layer')
    deficit = max(0., cfg['reference_layer_mm']-layer_m*1000)
    return round(max(cfg['minimum_angle_rad'], angle-deficit*cfg['thin_correction_rad_per_mm']), 9)


def deficient(values, required):
    if (set(values) != {'psm1', 'psm3'} or not math.isfinite(required) or required <= 0
            or not all(math.isfinite(v) for v in values.values())):
        raise ValueError('invalid observation')
    failed = [arm for arm, value in values.items() if value < required]
    if len(failed) > 1:
        raise ValueError('two deficient grips')
    return failed[0] if failed else None


def correction(cfg, kind, previous, attempts=0):
    if not math.isfinite(previous) or previous <= 0 or attempts < 0:
        raise ValueError('invalid correction input')
    if kind == 'depth' and attempts < cfg['depth_retries']:
        target = min(cfg['depth_limit_mm'], previous+cfg['depth_increment_mm'])
        if target > previous:
            return round(target, 9)
    if kind == 'probe' and attempts < cfg['probe_retries']:
        target = max(cfg['minimum_angle_rad'], previous-cfg['tighten_rad'])
        if target < previous:
            return round(target, 9)
    raise ValueError('setup correction unavailable')


def transport(before, after, ids, inward):
    if (len(ids) < 3 or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= 13*24
            or not np.isclose(np.linalg.norm(inward), 1., rtol=0, atol=1e-6)):
        raise ValueError('invalid probe support')
    delta = after.reshape(-1, 3)[list(ids)]-before.reshape(-1, 3)[list(ids)]
    if not np.isfinite(delta).all():
        raise ValueError('invalid probe positions')
    return float(np.median(delta@(-inward))*1000)
