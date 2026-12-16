"""Depth discontinuities for image features only. Always keep the raw measurement for geometry."""
import numpy as np


def edges(z):
    if (z.shape!=(512,512) or z.dtype!=np.float32 or not np.isfinite(z).all()
            or np.any(z<0.) or not np.any(z>0.)):
        raise ValueError('invalid optical depth')
    mask = np.zeros(z.shape,dtype=bool)
    x = np.abs(z[:,1:]-z[:,:-1])>.003
    y = np.abs(z[1:]-z[:-1])>.003
    mask[:,1:] |= x
    mask[:,:-1] |= x
    mask[1:] |= y
    mask[:-1] |= y
    return mask


def input_depth(z):
    noisy = z.copy()
    noisy[edges(z)] = 0.
    noisy.setflags(write=False)
    return noisy
