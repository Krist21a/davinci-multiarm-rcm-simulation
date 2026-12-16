"""Rigid re-expression of existing 70-degree RGB-D rays for passive camera comparisons."""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np

F = 640./math.tan(math.radians(35))
CROP = np.s_[224:736,384:896]
ANGLES = [[0,0,0]]+[[s*r,0,0] for r in range(2,31,2) for s in (-1,1)]
ANGLES += [[0,x,y] for x,y in product(range(-2,3),repeat=2) if x or y]


def check(ok):
    if not ok:
        raise ValueError('invalid optical rays')


def rotation(setting):
    check(setting in ANGLES)
    roll,i,j = setting
    a = math.radians(roll)
    c,s = math.cos(a),math.sin(a)
    x = np.array([1.,0.,i/F])
    z = np.array([-i/F,-j/F,1.])
    x /= np.linalg.norm(x)
    z /= np.linalg.norm(z)
    return np.column_stack((x,np.cross(z,x),z))@np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


@dataclass(frozen=True)
class Rays:
    basis: np.ndarray
    index: np.ndarray
    factor: np.ndarray

    @classmethod
    def build(cls,setting):
        basis = rotation(setting)
        y,x = np.ogrid[-255.5:256:1,-255.5:256:1]
        u,v,w = [c-a*x/F-b*y/F for a,b,c in basis]
        check(w.min()>.99)
        ix = np.rint(639.5-F*u/w).astype(np.int32)
        iy = np.rint(479.5-F*v/w).astype(np.int32)
        check(ix.min()>=0 and ix.max()<1280 and iy.min()>=0 and iy.max()<960)
        cos = basis[2,2]+basis[0,2]*(639.5-ix)/F+basis[1,2]*(479.5-iy)/F
        check(cos.min()>.99 and cos.max()<1.01)
        return cls(basis,iy*1280+ix,cos.astype(np.float32))

    def crop(self,wide):
        rgb,z = wide
        check(rgb.shape==(960,1280,3) and rgb.dtype==np.uint8
              and z.shape==(960,1280) and z.dtype==np.float32)
        raw = z.ravel()[self.index]
        check(np.isfinite(raw).all() and raw.min()>=0. and raw.max()<=.30)
        depth = raw*self.factor
        depth[depth>=.30] = 0.
        return rgb.reshape(-1,3)[self.index],depth

    def sample(self,wide,narrow=None):
        # READ, like HOLD, sees only the central crop. Its packet also has native margins.
        rgb,z = (np.zeros_like(a) for a in wide)
        rgb[CROP],z[CROP] = self.crop(wide)
        return rgb,z
