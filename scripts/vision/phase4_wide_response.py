"""Fixed, shift-invariant colour response. No depth or mask input."""
import numpy as np
from phase4_fixed_response import mapped,require


def integrate(rgb):
    """Separable 1:2:1 filter, rounding once. The image boundary is held constant."""
    require(rgb.shape==(960,1280,3) and rgb.dtype==np.uint8)
    data = rgb.astype(np.uint16)
    x = data*2
    x[:,1:] += data[:,:-1]
    x[:,:-1] += data[:,1:]
    x[:,0] += data[:,0]
    x[:,-1] += data[:,-1]
    y = x*2
    y[1:] += x[:-1]
    y[:-1] += x[1:]
    y[0] += x[0]
    y[-1] += x[-1]
    y += 8
    y >>= 4
    return mapped(y.astype(np.uint8))
