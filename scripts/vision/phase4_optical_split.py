"""Shadow forecast for an already endorsed last pull. No actuator interface."""
import numpy as np

from phase4_global_uncertainty import SOURCES

# Same total pull, compared on the original 0.1 mm waypoint and its midpoint.
SPLITS = {'right':(.30,.20),'even':(.25,.25),'left':(.20,.30)}


def forecast(current,paired,global_mm):
    """Test a unit-gain local/whole optical response. No use of trial identity or outcome."""
    x = current['measurement']
    if not (paired is True and current['mode']=='transverse' and x['action']=='would_pull' and x['usable']):
        return None
    if x['pair']!=[1,14] or not 3<=len(x['rows'])<=4 or sorted(set(x['rows']))!=x['rows'] or (
            not set(x['rows'])<=set(range(4,8)) or any(global_mm[k] is None for k in SOURCES)):
        return None
    data = np.asarray([x['ref_mm'],x['cur_mm']],float)
    full = np.array([global_mm[k] for k in SOURCES],float)
    if data.shape!=(2,len(x['rows'])) or not np.isfinite(data).all() or not np.isfinite(full).all():
        return None
    z = data[0]-data[1]
    if (min(full)<=.12 or min(z)<=.12 or not np.all((data>=8.)&(data<=18.))
            or abs(np.median(z)-x['e_out_mm'])>1.e-9 or np.median(abs(z-np.median(z)))>.15):
        return None
    errors = {name:float(max(np.max(abs(z-l)),np.max(abs(full-(l+r))))) for name,(l,r) in SPLITS.items()}
    best = [k for k,v in errors.items() if v==min(errors.values())]
    return dict(errors=errors,local=z.tolist(),full=full.tolist(),
                choice=best[0] if len(best)==1 else None,authority=False)
