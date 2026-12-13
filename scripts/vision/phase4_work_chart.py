"""Camera-local stock landmarks. No world poses, frame IDs, actuator or progress input."""
import math
import numpy as np

import phase4_optical_tip_v2 as tip
from phase4_plain_read import datum,face,require,Unreadable
from phase4_plain_work import lift


def unit(v):
    n = np.linalg.norm(v)
    require(n>1e-9 and np.isfinite(n))
    return v/n


def far_axis(rgb,z,valid,a):
    # The far anchoring edge is exposed even when the nearer lip is
    # occluded by closed metal. Fit depth along its material surface.
    du,d = np.meshgrid(np.arange(-190,191),np.arange(1,8))
    x,y = a.pixels(du,d)
    require(x.min()>=0 and x.max()<1920 and y.min()>=0 and y.max()<1440)
    ok = face(rgb[y,x])&valid[y,x]&np.isfinite(z[y,x])
    require(ok.mean()>.82 and np.ptp(du[ok])>=360)
    H = np.stack([np.ones_like(du),du,d],-1)[ok]
    obs = z[y[ok],x[ok]]
    h = np.linalg.lstsq(H,obs,rcond=None)[0]
    require(.1<h[0]<.17 and abs(h[0]-a.depth)<.00025 and np.std(obs-H@h)<.00085)
    c,s = math.cos(a.angle),math.sin(a.angle)
    return unit(np.subtract(lift(a.x+c,a.y+s,h[0]+h[1]),lift(a.x-c,a.y-s,h[0]-h[1])))


def observe(rgb,z,valid,offsets):
    """Reconstruct a material chart from one closed exposure. No cut permit."""
    try:
        est = tip.estimate(rgb,z,valid,offsets)
        require(est.get('jaw')=='closed' and 'front_m' in est and 'tip_m' in est)
        a = datum(rgb,z,valid,36)
        u = far_axis(rgb,z,valid,a)
        front = np.array(est['front_m'])
        far = np.array(est['far_m'])
        normal = unit(np.cross(u,far-front))
        half = .0005*est['rim_px']/a.scale
        require(.00015<=half<=.00045)
        # The depth of the far surface lies approximately half a visible
        # rim away from its neutral plane. Intersect with the central axis.
        chord = far+half*normal-front
        v = unit(np.cross(normal,u)+half/np.linalg.norm(chord)*normal)
        remaining = float(1000*(v@chord))
        require(abs(chord@u)<.0004 and 2.5<remaining<12.5)
        return dict(observed=True,u=u.tolist(),v=v.tolist(),front_m=front.tolist(),
                    tip_m=est['tip_m'],remaining_mm=remaining,half_mm=half*1000)
    except (Unreadable,TypeError,KeyError,np.linalg.LinAlgError):
        return dict(observed=False)


def landmark(chart,review=None):
    """P1 geometric diagnostic. Quantized chord evidence alone cannot drive motion."""
    if not chart.get('observed'):
        return None
    length = chart['remaining_mm']
    cells = round(length/.865)
    prefix = 13-cells
    if prefix not in (0,3,5,7) or abs(length/.865-cells)>.45:
        return None
    if review is not None:
        if (review.get('prefix')!=prefix or review.get('verdict')!=('UNCUT' if prefix==0 else 'FULL')):
            return None
    pitch = length/cells
    step = 3 if prefix==0 else 2
    point = np.array(chart['front_m'])+.001*((step-.5)*pitch-.1)*np.array(chart['v'])
    return dict(prefix=prefix,pitch_mm=pitch,point_m=point.tolist(),
                displacement_m=(point-chart['tip_m']).tolist(),cross_checked=review is not None)
