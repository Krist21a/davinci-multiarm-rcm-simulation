"""Integrate simultaneous narrow RGB samples over calibrated wide pixels. No depth input."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import csr_matrix

WIDE = (960,1280)
NARROW = (1920,2560)
F0 = 640/math.tan(math.radians(35))
F1 = 1280/math.tan(math.radians(10))
RATIO = F1/F0
CENTRAL = (240,320)
WINDOW = np.s_[360:600,480:800]
WIDTHS = (.25,.50,1.,1.5,2.)


def check(value):
    if not value:
        raise ValueError('unmatched coaxial exposures')


def aligned(wide,stamp,detail):
    check(wide['K'][:2] == [1280,960] and abs(wide['K'][2]-F0) < 1.e-8 and wide['K'][3] == .3
          and detail['role'] == 'review' and detail['closed'] is True
          and abs(detail['focal']-F1) < 1.e-8 and detail['stamp'] == stamp
          and type(stamp) in (float,int) and math.isfinite(stamp) and stamp >= 0)
    for name,shape in (('R',(3,3)),('t',(3,))):
        a,b = np.asarray(wide[name]),np.asarray(detail['cam_'+name])
        check(a.shape == b.shape == shape and np.isfinite(a).all()
              and np.allclose(a,b,atol=1.e-10,rtol=0.))
        if name == 'R':
            check(abs(np.linalg.det(a)-1.) < 1.e-6 and np.allclose(a.T@a,np.eye(3),atol=1.e-6,rtol=0.))


def overlaps(sensor,count,width):
    """Pixel boundaries in narrow coordinates, with the principal point at sensor/2."""
    check(width in WIDTHS and count > 0 and sensor > 0)
    centres = sensor/2+(np.arange(count)+.5-count/2)*RATIO
    start,stop = centres-width*.5*RATIO,centres+width*.5*RATIO
    check(start[0] >= 0 and stop[-1] <= sensor)
    indices = np.floor(start).astype(int)[:,None]+np.arange(math.ceil(width*RATIO)+1)
    area = np.maximum(0.,np.minimum(indices+1,stop[:,None])-np.maximum(indices,start[:,None]))
    i,j = np.nonzero(area)
    weights = csr_matrix((area[i,j]/(width*RATIO),(i,indices[i,j])),shape=(count,sensor),dtype=np.float32)
    check(np.max(np.abs(weights.sum(axis=1)-1.)) < 1.e-6)
    return weights


@dataclass(frozen=True)
class Response:
    vertical: csr_matrix
    horizontal: csr_matrix

    @classmethod
    def build(cls,width):
        return cls(*(overlaps(n,c,width) for n,c in zip(NARROW,CENTRAL,strict=True)))

    def integrate(self,rgb,narrow):
        check(rgb.shape == (*WIDE,3) and narrow.shape == (*NARROW,3)
              and rgb.dtype == narrow.dtype == np.uint8)
        y = self.vertical@narrow.reshape(NARROW[0],-1)
        x = y.reshape(CENTRAL[0],NARROW[1],3).transpose(1,0,2).reshape(NARROW[1],-1)
        values = (self.horizontal@x).reshape(CENTRAL[1],CENTRAL[0],3).transpose(1,0,2)
        result = rgb.copy()
        result[WINDOW] = np.rint(values).clip(0,255).astype(np.uint8)
        return result
