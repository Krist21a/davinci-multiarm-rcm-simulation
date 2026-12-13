"""Use the physically exposed asymmetric span of the far edge."""
import math
import numpy as np

from phase4_work_chart import tip,datum,face,require,Unreadable,lift,landmark,unit


def far_axis(rgb,z,valid,a):
    # The right arm occludes part of the far edge. In the two calibration
    # slots the unoccluded interval was -243..130. Keep the original 381
    # columns, 7 samples, breadth, coverage and residual requirements.
    du,d = np.meshgrid(np.arange(-238,143),np.arange(1,8))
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
        chord = far+half*normal-front
        v = unit(np.cross(normal,u)+half/np.linalg.norm(chord)*normal)
        remaining = float(1000*(v@chord))
        require(abs(chord@u)<.0004 and 2.5<remaining<12.5)
        return dict(observed=True,u=u.tolist(),v=v.tolist(),front_m=front.tolist(),
                    tip_m=est['tip_m'],remaining_mm=remaining,half_mm=half*1000)
    except (Unreadable,TypeError,KeyError,np.linalg.LinAlgError):
        return dict(observed=False)
