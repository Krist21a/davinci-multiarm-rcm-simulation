"""Measure tip to fixed edge in one open WORK frame. No front, station or motion API."""
import math

import numpy as np

from phase4_plain_read import datum, face, require
from phase4_work_chart_v2 import tip, far_axis, unit, lift


def basis(u, angle):
    require(np.shape(u) == (3,) and abs(np.linalg.norm(u)-1.) <= 1.e-6
            and math.isfinite(angle) and .2 < angle < .4)
    ray = unit(np.array([0.,0.,1.])-u[2]*u)
    v = math.cos(angle)*ray-math.sin(angle)*np.cross(u,ray)
    return np.stack([u,v,np.cross(u,v)])


def edge(rgb, depth, valid, ref):
    """Find the exposed top edge independently of the moving tool and the central slit."""
    original = far_axis(rgb, depth, valid, ref)
    c,s = math.cos(ref.angle),math.sin(ref.angle)
    # Span for direction. Retain the original seven-row support requirement above.
    u,d = np.meshgrid(np.arange(-190,141), np.arange(1,12))
    x,y = ref.pixels(u,d)
    require(x.min() >= 0 and y.min() >= 0 and x.max() < 1920 and y.max() < 1440)
    keep = face(rgb[y,x]) & valid[y,x] & np.isfinite(depth[y,x])
    require(keep.mean() > .82 and np.ptp(u[keep]) >= 300)
    du = (x[keep]-ref.x)*c+(y[keep]-ref.y)*s
    dd = (x[keep]-ref.x)*s-(y[keep]-ref.y)*c
    H = np.column_stack([np.ones(len(du)),du,dd])
    observed = depth[y[keep],x[keep]]
    fit = np.linalg.lstsq(H,observed,rcond=None)[0]
    require(np.std(H@fit-observed) < .00085)

    # Use each native pixel at most once for depth. A plane fitted over the
    # whole patch can shift its intercept as the loaded surface bends.
    x0,y0 = int(ref.x),int(ref.y)
    require(245 <= x0 <= 1920-160 and 135 <= y0 <= 1440-135)
    iy,ix = np.ogrid[y0-135:y0+135, x0-245:x0+160]
    lateral = (ix-ref.x)*c+(iy-ref.y)*s
    inward = (ix-ref.x)*s-(iy-ref.y)*c
    window = (lateral >= -235) & (lateral <= 140) & (inward >= .1) & (inward <= 1.1)
    j,i = np.nonzero(window)
    px,py = ix[0,i],iy[j,0]
    support = face(rgb[py,px][None,:,:])[0] & valid[py,px] & np.isfinite(depth[py,px])
    side = lateral[j[support],i[support]]
    z = depth[py[support],px[support]].astype(float)*1000.
    counts = [int((side < 0).sum()),int((side >= 0).sum())]
    require(min(counts) >= 80 and np.ptp(side) >= 340)
    rows = np.column_stack([np.ones(len(side)),side])
    line = np.linalg.lstsq(rows,z,rcond=None)[0]
    central = float(line[0])*.001
    residual = z-rows@line
    require(.10 < central < .17 and abs(central-ref.depth) < .00025
            and np.std(residual) < .85
            and abs(residual[side < 0].mean()-residual[side >= 0].mean()) < .35)
    u = unit(np.subtract(lift(ref.x+c,ref.y+s,central+fit[1]),lift(ref.x-c,ref.y-s,central-fit[1])))
    require(np.linalg.norm(u-original) < .04)
    return u,np.asarray(lift(ref.x,ref.y,central)),counts


def observe(rgb, depth, valid, offsets, geometry):
    """Return only camera observations. Occlusion at the cut is not evidence of a full cut."""
    try:
        require(rgb.shape == (1440,1920,3) and depth.shape == valid.shape == rgb.shape[:2]
                and rgb.dtype == np.uint8 and depth.dtype == np.float32 and valid.dtype == bool)
        require(set(geometry) == {'angle_rad','edge_bias_mm'})
        bias = np.asarray(geometry['edge_bias_mm'],dtype=float)
        require(bias.shape == (3,) and np.isfinite(bias).all() and np.linalg.norm(bias) < .45)
        tool = tip.estimate(rgb,depth,valid,offsets)
        require(tool.get('jaw') == 'open' and 'tip_m' in tool)
        ref = datum(rgb,depth,valid,36)
        u,raw,counts = edge(rgb,depth,valid,ref)
        axes = basis(u,geometry['angle_rad'])
        far = raw+.001*(axes.T@bias)
        rel = (far-tool['tip_m'])*1000.
        along = float(axes[1]@rel)
        require(np.isfinite(rel).all() and 1. < along < 12.5)
        return dict(observed=True, jaw='open', tip_m=tool['tip_m'], edge_m=far.tolist(),
                    vector_mm=rel.tolist(), along_mm=along, axes=axes[:2].tolist(), support=counts)
    except (ValueError, KeyError, TypeError, ArithmeticError, IndexError, np.linalg.LinAlgError):
        return dict(observed=False)
