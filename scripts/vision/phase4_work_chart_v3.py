"""Optical bias calibration by observed separation. No commanded pose or motion index."""
import numpy as np
import phase4_work_chart_v2 as prior


def coordinates(chart):
    u,v = np.array(chart['u']),np.array(chart['v'])
    basis = np.column_stack((u,v,np.cross(u,v)))
    if (not np.allclose(basis.T@basis,np.eye(3),rtol=0,atol=1e-6)
            or abs(np.linalg.det(basis)-1.)>1e-6):
        return None,None
    dist = 1000*float(np.subtract(chart['front_m'],chart['tip_m'])@v)
    state = 'near' if .4<=dist<=1.4 else 'remote' if 4<=dist<13 else None
    return state,basis


def calibrated(rgb,z,valid,offsets,fit):
    item = prior.observe(rgb,z,valid,offsets)
    if not item['observed']:
        return item
    state,B = coordinates(item)
    if state is None:
        return dict(observed=False)
    p,t = np.asarray(fit[state]['point_mm']),np.asarray(fit[state]['tip_mm'])
    if (p.shape!=(3,) or t.shape!=(3,) or not np.isfinite((p,t)).all()
            or max(np.linalg.norm(p),np.linalg.norm(t))>.15):
        return dict(observed=False)
    return dict(item,state=state,correction_m=(.001*B@p).tolist(),
                tip_m=(np.array(item['tip_m'])+.001*B@t).tolist())


def landmark(chart,review=None):
    mark = prior.landmark(chart,review)
    if mark is None:
        return None
    point = np.add(mark['point_m'],chart['correction_m'])
    return dict(mark,point_m=point.tolist(),displacement_m=(point-chart['tip_m']).tolist())
