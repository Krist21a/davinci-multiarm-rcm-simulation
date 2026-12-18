"""Reject inconsistent material displacement. This function does not output a position."""
import numpy as np

from phase4_plain_read import require


def consistency(views,axis):
    """Test the difference between the two independent pairs. No earlier data in localization."""
    require(len(views)==4 and len(set(x['digest'] for x in views))==4
            and abs(np.linalg.norm(axis)-1.)<1.e-6 and all(x['prefix']==7 for x in views))
    result = {}
    for key in ('face','precision'):
        error = np.array([x[key+'_sigma_mm'] for x in views])
        observed = np.array([x[key] for x in views])
        require(error.shape==(4,) and (error>0.).all() and (error<.4).all()
                and observed.shape==(4,3) and np.isfinite(observed).all())
        # Each sample has independent depth noise. These are diagnostics, not probability bounds.
        w = (1./error.reshape(2,2)**2)
        levels = (1000.*(observed@axis)).reshape(2,2)
        centres = (levels*w).sum(1)/w.sum(1)
        sigma = float(np.sqrt((1./w.sum(1)).sum()))
        drift = float(centres[1]-centres[0])
        result[key] = dict(drift_mm=drift,sigma_mm=sigma,ratio=abs(drift)/sigma)
    return result
