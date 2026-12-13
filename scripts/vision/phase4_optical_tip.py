"""Fixed-lens P1 sensor-only metal and exposed cut-front landmarks, camera metres."""
import math
import numpy as np

from phase4_plain_read import datum, face, wall, require, Unreadable
from phase4_plain_work import lift


def distal(rgb, depth, valid, base):
    # The open, curved near blade is narrow. The closed pair presents a
    # wider contour. A blade in between those shapes has no calibration.
    x0, y0 = round(base.x)-65, round(base.y)-320
    require(0 < x0 < 1620 and 0 < y0 < 955)
    r, g, b = rgb[y0:y0+485, x0:x0+300].astype(np.int16).transpose(2, 0, 1)
    y, x = np.where((b > r+5) & (g > r-5) & (b > g+4) & (g > 42) & (g < 245))
    require(len(x) > 1500)
    height = int(y.max())
    require(60 < height < 482)
    end = y > height-6
    u = float(np.median(x[end]))
    require(25 <= end.sum() <= 230 and 18 < u < 280)
    nearby = abs(x-u) < 38
    width = int(np.ptp(x[(y > height-15) & nearby]))
    if 10 <= width <= 21:
        state = 'open'
    elif 26 <= width <= 39:
        state = 'closed'
    else:
        raise Unreadable('unclassified blade')
    # Aggregate many noisy surface samples instead of back-projecting
    # a single extreme pixel. The fitted bias is specific to this patch.
    selected = (y > height-23) & nearby
    px, py = x0+x[selected], y0+y[selected]
    good = valid[py, px] & np.isfinite(depth[py, px])
    require(good.mean() > .9 and good.sum() >= 220)
    z = depth[py[good], px[good]]
    require(.10 < np.mean(z) < .16 and np.std(z) < .0015)
    point = lift(x0+u, y0+height, float(z.mean(dtype=float)))
    return dict(jaw=state, width=width, blade_m=point, samples=int(len(z)))


def current_front(rgb, depth, valid, axis):
    """Lift the unprinted wall where it meets the skin at the current slit."""
    u, d = np.meshgrid(np.arange(-55, 56), np.arange(155, -1, -1))
    x, y = axis.pixels(u, d)
    require(x.min() >= 0 and x.max() < 1920 and y.min() >= 0 and y.max() < 1440)
    pixels = rgb[y, x]
    skin, rim = face(pixels), wall(pixels)
    first = 155-skin.argmax(0)
    rim_size = (155-(skin | rim).argmax(0))-first
    span = np.median(rim_size[abs(u[0]) >= 38])
    centre = abs(u[0]-2) < 8
    edge = np.median(first[centre])
    require(8 <= span <= 18 and 14 <= edge <= 116 and np.std(first[centre]) < 3)
    # Use only material inside the actual observed wall. Even the narrow
    # unobscured portion must carry valid depth under a closed blade.
    patch = (d > edge-1) & (d < edge+span+2) & (abs(u-2) < 9) & rim
    good = patch & valid[y, x] & np.isfinite(depth[y, x])
    require(good.sum() >= 24 and good.sum() >= .85*patch.sum())
    z = depth[y[good], x[good]]
    require(.10 < np.mean(z) < .16 and np.std(z) < .0012)
    # Perspective offset from fixed-edge centre, measured in the two
    # fitting preparations. No progress counter is used for localization.
    c, s = math.cos(axis.angle), math.sin(axis.angle)
    cross, along = 2., edge+.5*span
    px = axis.x+c*cross+s*along
    py = axis.y+s*cross-c*along
    return dict(front_m=lift(px, py, float(z.mean(dtype=float))), wall_samples=int(len(z)),
                rim_px=float(span), edge_px=float(edge))


def observe(rgb, depth, valid):
    try:
        edge = datum(rgb, depth, valid, 36)
        result = distal(rgb, depth, valid, edge)
        result.update(far_m=lift(edge.x, edge.y, edge.depth), edge_rad=edge.angle)
        if result['jaw'] == 'closed':
            try:
                result.update(current_front(rgb, depth, valid, edge))
            except Unreadable:
                pass
        return result
    except (Unreadable, np.linalg.LinAlgError):
        return {}


def estimate(rgb, depth, valid, offsets):
    item = observe(rgb, depth, valid)
    if 'jaw' in item:
        bias = np.asarray(offsets[item['jaw']], dtype=float)
        require(bias.shape == (3,) and np.isfinite(bias).all() and np.linalg.norm(bias) < .007)
        item['tip_m'] = (np.array(item['blade_m'])+bias).tolist()
    return item
