"""Bound isolated near-depth noise in an intact optical reference, never in a post-cut read."""
import sys
from unittest.mock import patch

import numpy as np
from scipy import ndimage

from phase4_reference_canonical_worker import Canonical,transport

SIGMA = .0005
SPAN = .002


def estimate(rgb,z,mask):
    """One non-iterative pass. Preserve invalid, more distant, boundary, bank and gap pixels."""
    if (z.ndim!=2 or min(z.shape)<3 or z.dtype!=np.float32 or mask.shape!=z.shape
            or rgb.shape!=(*z.shape,3) or rgb.dtype!=np.uint8 or not np.isfinite(z).all()
            or z.min()<0. or z.max()>=.30):
        raise ValueError('invalid reference tile')
    interior = ndimage.binary_erosion(np.isin(mask,(0,2,3)) & (z>0.),structure=np.ones((3,3),bool))
    yc,xc = np.nonzero(interior & (mask==0))
    y = yc[:,None]+np.array([0,-1,1,0,0])
    x = xc[:,None]+np.array([0,0,0,-1,1])
    samples = z[y,x].astype(float)
    colors = rgb[y,x]
    centre = samples[:,0]
    low = samples[:,1:].min(axis=1)
    allowed = ((colors==colors[:,:1]).all((1,2)) & (centre<low)
               & (samples.max(axis=1)-centre<=SPAN))
    # The closest corroborating surface is the upper bound, further limited to one noise sigma.
    result = z.copy()
    limit = np.minimum(low,centre+SIGMA)
    rounded = limit.astype(z.dtype)
    rounded = np.where(rounded>limit,np.nextafter(rounded,np.float32(0.)),rounded)
    result[yc[allowed],xc[allowed]] = rounded[allowed]
    return result


def corrected(decoded,rgb,z):
    _,_,_,before,now,mask,_,_ = decoded
    if (z.shape!=(512,512) or rgb.shape!=(512,512,3) or mask.shape!=(128,128)
            or not np.array_equal(before,now) or np.asarray(now).shape!=(2,)
            or not np.issubdtype(np.asarray(now).dtype,np.integer) or not np.all((now>=0)&(now<=384))):
        raise ValueError('invalid reference coordinates')
    x,y = map(int,now)
    region = np.s_[y:y+128,x:x+128]
    depth = z.copy()
    depth[region] = estimate(rgb[region],z[region],mask)
    return depth


class Surface(Canonical):
    def observe_read(self,obj,rgb,z,start):
        if not obj['reference'] or obj['K'][3]!=.30:
            return super().observe_read(obj,rgb,z,start)
        reader = self.optics.slit_reader
        original = reader.read_geometry

        def reference(decoded,depth,k,*,work,prior):
            if work or prior is not None:
                raise ValueError('not a fresh reference')
            estimates = corrected(decoded,rgb[transport.window.REGION],depth)
            return original(decoded,estimates,k,work=False,prior=None)

        # The neural input and saved token see untouched noisy RGB-D. Only class zero
        # can change. Plane fits and the aperture check use labels 2/3 and 1 respectively.
        with patch.object(reader,'read_geometry',reference):
            return super().observe_read(obj,rgb,z,start)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Surface):
        transport.main(sys.argv[1])
