"""P1 diagnostic only. Estimate a stock sheet's free wall from native RGB-D.

Coordinates refer to the primary ECM lens. Exposures have no frame numbers,
joint angles, band identifiers, commands, structural labels or mesh inputs.
A diagnostic classification never grants motion.
"""
from dataclasses import dataclass
import math

import numpy as np


class Unreadable(ValueError):
    pass


def require(ok):
    if not ok:
        raise Unreadable('unsupported exposure')


def face(rgb):
    r, g, b = rgb.transpose(2, 0, 1)
    return (r > 204) & (r < 235) & (g < 125) & (g > 94) & (b >= 110) & (b < 140)


def wall(rgb):
    r, g, b = rgb.transpose(2, 0, 1)
    return (r > 147) & (r < 169) & (g > 52) & (g < 72) & (b > 66) & (b < 84)


@dataclass(frozen=True)
class Datum:
    x: float
    y: float
    angle: float
    scale: float
    depth: float

    def pixels(self, u, near):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return (np.rint(self.x+c*u+s*near).astype(int),
                np.rint(self.y+s*u-c*near).astype(int))


def datum(rgb, depth, valid, angle):
    """Fit the exposed fixed edge and lift the visible corner in noisy depth."""
    h, w = depth.shape
    require((w, h, angle) in ((2560, 1920, 20), (1920, 1440, 36))
            and rgb.shape == (h, w, 3) and valid.shape == depth.shape
            and valid.dtype == bool and rgb.dtype == np.uint8)
    f = w*.5/math.tan(math.radians(angle*.5))
    if angle == 20:
        x0, x1, y0, y1 = w//6, 3*w//4, h//6, 4*h//5
    else:
        x0, x1, y0, y1 = w*4//10, w*8//10, h//6, h//2
    mask = face(rgb[y0:y1, x0:x1])
    ii = np.flatnonzero(mask.sum(0) > 1)
    require(len(ii) >= w//9)
    b = y1-1-np.argmax(mask[::-1, ii], axis=0)
    x = ii+x0
    keep = np.arange(len(ii)) < len(ii)//2
    for radius in (3., 1.1, 1.1):
        require(keep.sum() >= w//14)
        fit = np.polyfit(x[keep], b[keep], 1)
        keep = abs(np.polyval(fit, x)-b) < radius
    x, b = x[keep], b[keep]
    require(len(x) >= w//8 and .30 < fit[0] < .75 and x[0] > x0+2)
    a = np.arange(1, 8)[:, None]
    pix = depth[b-a, x]
    ok = valid[b-a, x] & np.isfinite(pix)
    require(ok.mean() > .85)
    ok &= abs(pix-np.median(pix[ok])) < .002
    require(ok.mean() > .75)
    design = np.stack(np.broadcast_arrays(np.ones_like(pix), x-x[0], -a), axis=-1)
    dz = np.linalg.lstsq(design[ok], pix[ok], rcond=None)[0]
    z = dz[0]+dz[1]*(x-x[0])
    require(np.all((z > .10) & (z < .17)))
    xyz = np.column_stack(((w/2-x-.5)/f, (h/2-np.polyval(fit, x)-.5)/f, np.ones(len(x))))*z[:, None]
    dist = np.linalg.norm(xyz-xyz[0], axis=-1)
    require(.013 <= dist[-1] <= .024)
    # Physical width between the two outer material edges is 23 mm.
    mid = float(np.interp(.0115, dist, x))
    zmid = float(np.interp(mid, x, z))
    return Datum(mid, float(np.polyval(fit, mid)), float(np.arctan(fit[0])), .001*f/zmid, zmid)


def profile(rgb, depth, valid):
    axis = datum(rgb, depth, valid, 20)
    u, d = np.arange(-125, 126), np.arange(360, -1, -1)
    x, y = axis.pixels(*np.meshgrid(u, d))
    require(x.min() >= 0 and x.max() < depth.shape[1] and y.min() >= 0 and y.max() < depth.shape[0])
    samples = rgb[y, x]
    upper, rim = face(samples), wall(samples)
    top, skin = d[(upper | rim).argmax(0)], d[upper.argmax(0)]
    centre, flanks = (u >= -22) & (u <= 10), abs(u) > 85
    require(np.mean(upper[-8:-2]) > .97 and np.mean(rim.any(0)[flanks]) > .95)
    middle = np.median(top[centre])
    support = centre & (abs(top-middle) < 8) & (top-skin >= 22) & (top-skin <= 42)
    require(support.sum() >= 27 and np.ptp(u[support]) >= 26)
    slope, intercept = np.polyfit(u[support], top[support], 1)
    scatter = float(np.std(top[support]-slope*u[support]))
    require(scatter < 1.3)
    # A terminal rim requires a credible interface with real foreground
    # material. Reject blank, occluded and depth-free patches.
    strip = (d[:, None] < skin[None, :]-2) & (d[:, None] > skin[None, :]-14) & support & upper
    z = depth[y[strip], x[strip]]
    ok = valid[y[strip], x[strip]] & np.isfinite(z)
    require(len(z) >= 245 and ok.mean() > .85)
    z = z[ok]
    require(.10 < np.median(z) < .17 and np.std(z) < .0015)
    return dict(x=axis.x, y=axis.y, angle=axis.angle, depth=axis.depth, scale=axis.scale,
                gap=float(np.median(top[flanks])-middle), slope=float(slope), scatter=scatter,
                above_far_px=float(np.median(skin[support])), support=int(support.sum()),
                wall_px=float(np.median(top[support]-skin[support])), rim_intercept=float(intercept))


def read(rgb, depth, valid, reference=None):
    try:
        p = profile(rgb, depth, valid)
        y, slope, gap = p['above_far_px'], p['slope'], p['gap']
        if abs(gap) <= 16 and 185 <= y <= 250:
            require(reference is None)
            return dict(verdict='UNCUT', prefix=0, evidence=p)
        require(reference is not None and reference['verdict'] == 'UNCUT')
        initial = reference['evidence']
        require(abs(initial['angle']-p['angle']) < .01 and abs(initial['depth']-p['depth']) < .001
                and math.hypot(initial['x']-p['x'], initial['y']-p['y']) < 8 and gap >= 32)
        # Fixed-lens P1 development windows. Inspect the near edge of the
        # surviving wall as well as its slope. Never round across a gap.
        if 52 <= y <= 78 and gap >= 125 and -.36 < slope < -.095:
            return dict(verdict='PARTIAL', prefix=8, evidence=p)
        if abs(slope) < .085:
            for n, lo, hi in ((3, 146, 167), (5, 111, 130), (7, 83, 99), (9, 56, 66)):
                if lo <= y <= hi and (n < 9 or gap >= 125):
                    return dict(verdict='FULL', prefix=n, evidence=p)
        return dict(verdict='UNKNOWN', prefix=None, evidence=p)
    except (Unreadable, KeyError, TypeError, np.linalg.LinAlgError):
        return dict(verdict='UNKNOWN', prefix=None)
