"""Detect a change in observed endpoints. No labels, actuator data or inferred tissue force."""
import numpy as np


def motion(a,b):
    """Use every supplied row. Report a minority excursion as well as the robust change."""
    a,b = np.asarray(a,float),np.asarray(b,float)
    if (a.shape!=b.shape or a.shape not in ((3,2,3),(4,2,3)) or not np.isfinite([a,b]).all()
            or np.any(a[:,:,2]<=0.) or np.any(b[:,:,2]<=0.)):
        return None
    travel = 1000.*np.linalg.norm(a-b,axis=2)
    centre = np.median(travel,axis=0)
    mad = np.median(abs(travel-centre),axis=0)
    return dict(distance_mm=travel.tolist(),median_mm=centre.tolist(),mad_mm=mad.tolist(),
                stable=bool(np.all(centre<=.12) and np.all(mad<=.15)),
                every=bool(np.all(travel<=.12)),authority=False)
