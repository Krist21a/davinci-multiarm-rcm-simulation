"""Uncalibrated, visible distal metal and sheet landmarks for the P1 screen."""
import math
import numpy as np

from phase4_plain_read import Unreadable, datum, require


def lift(x, y, z):
    focal = 960/math.tan(math.radians(18))
    return [float((960-x-.5)*z/focal), float((720-y-.5)*z/focal), float(z)]


def work(rgb, depth, valid):
    try:
        base = datum(rgb, depth, valid, 36)
        # Locate the metal component near the exposed midline, with a
        # generous search margin. No joint, TCP or task state is supplied.
        left, right, top, bottom = round(base.x)-65, round(base.x)+235, round(base.y)-320, round(base.y)+165
        require(0 < left < right < 1920 and 0 < top < bottom < 1440)
        r, g, b = rgb[top:bottom, left:right].astype(np.int16).transpose(2, 0, 1)
        metal = (b > r+5) & (g > r-5) & (b > g+4) & (g > 42) & (g < 245)
        y, x = np.where(metal)
        require(len(x) > 1500)
        edge = y.max()
        require(60 < edge < bottom-top-2)
        ids = y > edge-6
        xx, yy = x[ids]+left, y[ids]+top
        require(25 <= len(xx) <= 230 and 5 < np.ptp(xx) < 42 and valid[yy, xx].mean() > .9)
        z = depth[yy, xx][valid[yy, xx]]
        require(.10 < np.median(z) < .16 and np.std(z) < .0015)
        u, v = float(np.median(xx)), float(edge+top)
        return dict(visible=True, blade_px=[u, v], observed_m=lift(u, v, float(np.median(z))),
                    distal_width_px=int(np.ptp(xx)), pixels=len(xx), depth_std_mm=float(np.std(z)*1000),
                    fixed_edge_m=lift(base.x, base.y, base.depth), fixed_edge_px=[base.x, base.y])
    except (Unreadable, np.linalg.LinAlgError):
        return dict(visible=False)
