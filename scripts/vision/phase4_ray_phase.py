"""Passive pinhole sampling study. No output from this instrument is a motion credential."""
from dataclasses import dataclass
import math

import numpy as np
import phase4_coaxial as optical

F = optical.F0
CROP = np.s_[224:736,384:896]
ROLLS = (0,4,10)
PHASES = (-1,0,1)
check = optical.check


def rotation(roll,i,j):
    """Original camera coordinates of a trial basis. The centre ray shifts by (i,j)/3 wide pixel."""
    check(roll in ROLLS and i in PHASES and j in PHASES)
    dx,dy = i/(3*F),j/(3*F)
    x = np.array([1.,0.,dx])
    z = np.array([-dx,-dy,1.])
    x /= np.linalg.norm(x)
    z /= np.linalg.norm(z)
    a = math.radians(roll)
    c,s = math.cos(a),math.sin(a)
    return np.column_stack((x,np.cross(z,x),z))@np.array([[c,-s,0],[s,c,0],[0,0,1.]])


def project(basis):
    v,u = np.ogrid[-255.5:256:1,-255.5:256:1]
    x,y,z = [c-a*u/F-b*v/F for a,b,c in basis]
    check(z.min()>.99)
    return -F*x/z,-F*y/z


@dataclass(frozen=True)
class Map:
    basis: np.ndarray
    fine: np.ndarray
    index: np.ndarray
    factor: np.ndarray

    @classmethod
    def build(cls,roll,i,j):
        basis = rotation(roll,i,j)
        u,v = project(basis)
        # Fixed, fully observed field. Aperture selection never depends on colour or range.
        fine = (np.abs(u)<160.) & (np.abs(v)<120.)
        index = np.empty(fine.shape,dtype=np.int32)
        factor = np.empty(fine.shape,dtype=np.float32)
        for select,(h,w),f in ((fine,optical.NARROW,optical.F1),(~fine,optical.WIDE,F)):
            x = np.rint((w-1)*.5+u[select]*f/F).astype(np.int32)
            y = np.rint((h-1)*.5+v[select]*f/F).astype(np.int32)
            check((x>=0).all() and (y>=0).all() and (x<w).all() and (y<h).all())
            index[select] = y*w+x
            # Measured axial depth along the original ray, expressed in the rotated basis.
            factor[select] = (basis[2,2]+basis[0,2]*((w-1)*.5-x)/f+basis[1,2]*((h-1)*.5-y)/f)
        check(np.isfinite(factor).all() and (factor>.99).all())
        return cls(basis,fine,index,factor)

    def sample(self,wide,narrow):
        """Return only the measured central crop used by the frozen worker. Unused margins stay empty."""
        rgb = np.zeros((*optical.WIDE,3),np.uint8)
        depth = np.zeros(optical.WIDE,np.float32)
        for take,src,shape in ((self.fine,narrow,optical.NARROW),(~self.fine,wide,optical.WIDE)):
            im,z = src[:2]
            check(im.shape==(*shape,3) and im.dtype==np.uint8 and z.shape==shape and z.dtype==np.float32
                  and im.flags.c_contiguous and z.flags.c_contiguous)
            idx = self.index[take]
            rgb[CROP][take] = im.reshape(-1,3)[idx]
            depth[CROP][take] = z.ravel()[idx]*self.factor[take]
        local = depth[CROP]
        check(np.isfinite(local).all() and local.min()>=0.)
        local[local>=.3] = 0.
        return rgb,depth
