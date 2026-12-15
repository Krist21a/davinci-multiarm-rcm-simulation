"""Infer the stock mid-surface offset from both visible wall strips in one WORK view."""
import math

import numpy as np

import phase4_blade_profile as blade
from phase4_plain_read import datum, require, face, wall

bearing = blade.flanks.bearing


def thickness(rgb,depth,valid,ref):
    """Wall area per unit lateral length, scaled to the distance of the far edge."""
    y0,x0 = int(ref.y),int(ref.x)
    require(260<=y0<=depth.shape[0]-90 and 165<=x0<=depth.shape[1]-260 and .10<ref.depth<.17)
    y,x = np.ogrid[y0-260:y0+90,x0-165:x0+260]
    c,s = math.cos(ref.angle),math.sin(ref.angle)
    u = c*(x-ref.x)+s*(y-ref.y)
    d = s*(x-ref.x)-c*(y-ref.y)
    patch = rgb[y,x]
    rim = wall(patch) & (d>55) & (d<170) & (abs(u)>=60) & (abs(u)<130)
    # The visible wall must adjoin an actual skin edge. Exclude spurious
    # coloured background and check depth on native, non-resampled pixels.
    skin = face(patch)
    behind = skin[6:, :-3] & rim[:-6, 3:]
    hh,ww = np.nonzero(rim)
    z = depth[y[hh,0],x[0,ww]]
    good = valid[y[hh,0],x[0,ww]] & np.isfinite(z) & (z>.10) & (z<.17)
    side = u[hh,ww]
    widths,counts = [],[]
    for sign in (-1,1):
        sel = sign*side>0
        require(sel.sum()>=440 and good[sel].mean()>=.95
                and (behind & (sign*u[:-6,3:]>0)).sum()>=150)
        bins = ((abs(side[sel])-60.)/5.).astype(int)
        area = np.bincount(bins,minlength=14)
        usable = good[sel]
        number = np.bincount(bins[usable],minlength=14)
        total = np.bincount(bins[usable],weights=z[sel][usable],minlength=14)
        width = area*total/(5.*ref.depth*np.maximum(1,number))
        keep = (width>=9.) & (width<=17.) & (number>=.90*area)
        require(keep.sum()>=8)
        keep &= abs(width-np.median(width[keep]))<=.85
        require(keep.sum()>=8)
        widths.append(float(np.mean(width[keep])))
        counts.append(int(keep.sum()))
    require(abs(widths[0]-widths[1])<=.50)
    return float(np.mean(widths)),counts


def centre(ref,offsets,change):
    # The datum uses the first visible x column and the fitted y intercept.
    # At fixed x the shift of the intercept is normal separation / cos(angle).
    require(math.isfinite(change) and abs(change)<4. and .30<math.tan(ref.angle)<.75)
    lateral,inward = offsets
    return [lateral-.5*change*math.tan(ref.angle),inward+.5*change]


def observe(rgb,depth,valid,offsets,geometry):
    try:
        require(set(geometry)=={'blade','width_px'} and 9.<=geometry['width_px']<=17.)
        model = geometry['blade']
        prior = blade.observe(rgb,depth,valid,offsets,model)
        require(prior['observed'])
        ref = datum(rgb,depth,valid,36)
        current,counts = thickness(rgb,depth,valid,ref)
        original = model['flanks']['mount']
        shift = current-geometry['width_px']
        mount = dict(original,centre_px=centre(ref,original['centre_px'],shift))
        # Preserve the original rejection above, then recheck measured depth
        # on the corrected optical ray as well. Never reuse a previous shutter.
        z,_ = blade.flanks.surface(rgb,depth,valid,ref,prior['axes'][0])
        measured = .001*(z+model['flanks']['edge_shift_mm'])*bearing.ray(ref,mount['centre_px'])
        return bearing.recover(ref,dict(prior,edge_m=measured.tolist(),rim_px=current,rim_bins=counts,
                                       raw_check_mm=prior['depth_check_mm']),mount)
    except (ValueError,TypeError,ArithmeticError,IndexError,KeyError,np.linalg.LinAlgError):
        return dict(observed=False)
