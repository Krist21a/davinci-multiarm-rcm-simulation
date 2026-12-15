"""Fixed insertion, fixed stock edge. Infer range from the current bearing and verify noisy depth."""
import math
import numpy as np

import phase4_open_distance as original
from phase4_open_distance import datum, require

FOCAL = 960./math.tan(math.radians(18.))


def ray(ref, offsets):
    lateral, inward = offsets
    c,s = math.cos(ref.angle),math.sin(ref.angle)
    x = ref.x+c*lateral+s*inward
    y = ref.y+s*lateral-c*inward
    return np.array([(959.5-x)/FOCAL,(719.5-y)/FOCAL,1.])


def intersect(direction, pivot, radius):
    """With the optical centre inside the sphere, there is exactly one positive root."""
    require(direction.shape == pivot.shape == (3,) and direction[2] == 1.
            and np.isfinite((direction,pivot)).all() and np.linalg.norm(pivot) < radius)
    b = direction@pivot
    a = direction@direction
    distance = (b+math.sqrt(b*b+a*(radius*radius-pivot@pivot)))/a
    require(.10 < distance < .17)
    return distance*direction


def recover(ref, reading, calibration):
    require(set(calibration) == {'pivot_m','radius_m','centre_px'})
    origin = np.asarray(calibration['pivot_m'],dtype=float)
    radius = calibration['radius_m']
    offset = np.asarray(calibration['centre_px'],dtype=float)
    require(offset.shape == (2,) and np.linalg.norm(offset) < 8. and .18 < radius < .22
            and .05 < np.linalg.norm(origin) < .08)
    point = intersect(ray(ref,offset),origin,radius)
    disagreement = float(1000.*np.linalg.norm(point-reading['edge_m']))
    require(disagreement <= .25)
    vector = (point-reading['tip_m'])*1000.
    along = float(vector@reading['axes'][1])
    require(1. < along < 12.5)
    return dict(reading,edge_m=point.tolist(),vector_mm=vector.tolist(),along_mm=along,
                depth_check_mm=disagreement)


def observe(rgb, depth, valid, offsets, geometry):
    try:
        require(set(geometry) == {'edge','mount'})
        reading = original.observe(rgb,depth,valid,offsets,geometry['edge'])
        require(reading['observed'])
        return recover(datum(rgb,depth,valid,36),reading,geometry['mount'])
    except (ValueError,TypeError,KeyError,ArithmeticError,IndexError,np.linalg.LinAlgError):
        return dict(observed=False)
