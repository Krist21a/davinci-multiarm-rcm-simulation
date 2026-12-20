"""Spatial differences between observed widths. Estimate repeat variation without extra samples."""
import numpy as np
import phase4_chord_history as history
from phase4_chord_history import BASES,require


def margins(data):
    """Use the larger of the two within-pose changes per channel as a sensitivity allowance."""
    require(data.ndim==2 and data.shape[0]==6 and np.isfinite(data).all())
    spread = np.ptp(data,axis=0)
    noise = np.maximum(abs(data[1]-data[2]),abs(data[3]-data[4]))
    return dict(spread=spread.tolist(),repeat=noise.tolist(),stable=bool((spread<=.12).all()),
                bounded=bool(((spread+noise)<=.12).all()))


def evaluate(series):
    require(list(series)==[*BASES,'now'])
    old = history.screen(series)
    readings = np.asarray([s for k,s in series.items() if k!=history.BEFORE_CUT],float)
    left,right = np.triu_indices(readings.shape[1],1)
    direct = margins(readings)
    differential = margins(readings[:,left]-readings[:,right])
    check = old['accepted']
    return dict(original=check,direct=direct,differential=differential,
                contrast=check and differential['stable'],guarded=check and direct['bounded'],
                accepted=check and direct['bounded'] and differential['bounded'])
