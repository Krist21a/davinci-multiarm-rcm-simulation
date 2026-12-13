"""Retain v1 optics and recover only the visibly occluded, intact entry edge."""
import math

import numpy as np

import phase4_optical_tip as first
from phase4_optical_tip import datum, face, wall, require, Unreadable, lift


def exposed_sides(rgb, depth, valid):
    axis = datum(rgb, depth, valid, 36)
    u, d = np.meshgrid(np.arange(-55, 56), np.arange(155, -1, -1))
    x, y = axis.pixels(u, d)
    require(x.min() >= 0 and x.max() < 1920 and y.min() >= 0 and y.max() < 1440)
    patch = rgb[y, x]
    skin, rim = face(patch), wall(patch)
    r, g, b = patch.astype(np.int16).transpose(2, 0, 1)
    metal = (b > r+5) & (g > r-5) & (b > g+4) & (g > 42) & (g < 245)
    edge = 155-skin.argmax(0)
    width = (155-(skin | rim).argmax(0))-edge
    axis_u = u[0]-2
    centre = abs(axis_u) < 8
    level = float(np.median(edge[centre]))
    span = float(np.median(width[abs(u[0]) >= 38]))
    require(85 <= level <= 110 and 8 <= span <= 18 and np.ptp(edge[centre]) <= 3)
    require(np.all(skin[(d < level-3) & (d >= level-10) & (abs(axis_u) <= 24)]))
    shadow = metal & centre & (d >= level) & (d <= level+span)
    require(shadow.sum() >= 48 and np.ptp(edge[abs(axis_u) <= 24]) <= 6)
    samples, zs = [], []
    for sign in (-1, 1):
        flank = (sign*axis_u >= 10) & (sign*axis_u <= 27)
        columns = flank & (width >= 8) & (width <= 18) & (abs(edge-level) <= 4)
        require(columns.sum() >= 5)
        # Drop both silhouette boundaries before fitting the wall depth.
        strip = columns & rim & (d >= edge+2) & (d < edge+width-1)
        good = strip & valid[y, x] & np.isfinite(depth[y, x])
        require(good.sum() >= 24 and good.sum() >= .85*strip.sum())
        z = depth[y[good], x[good]]
        mid = float(np.median(z))
        require(.10 < mid < .16 and np.std(z) < .0012)
        samples.append(int(len(z)))
        zs.append(mid)
    require(abs(zs[0]-zs[1]) <= .00035)
    c, s = math.cos(axis.angle), math.sin(axis.angle)
    a = level+.5*span
    return dict(front_m=lift(axis.x+c*2+s*a, axis.y+s*2-c*a, np.mean(zs)),
                wall_samples=sum(samples), rim_px=span, edge_px=level, sides=samples)


def estimate(rgb, depth, valid, offsets):
    item = first.estimate(rgb, depth, valid, offsets)
    if item.get('jaw') == 'closed' and 'front_m' not in item:
        try:
            item.update(exposed_sides(rgb, depth, valid))
        except (Unreadable, np.linalg.LinAlgError):
            pass
    return item
