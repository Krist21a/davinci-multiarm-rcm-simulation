"""A metric camera-local basis from the visible unmarked P1 edge and its adjacent surface."""
import math

import numpy as np

from phase4_plain_read import datum,face,require
from phase4_plain_work import lift
from phase4_work_chart import unit
from phase4_work_chart_v2 import far_axis


def basis(rgb,depth,valid):
    a = datum(rgb,depth,valid,36)
    # The loaded stock bends at the fixed rim. Measure the edge locally with the
    # original independent 0.25 mm depth agreement test. A broad plane estimates
    # the direction into the sheet, never an extrapolated edge intercept.
    lateral = far_axis(rgb,depth,valid,a)
    origin = np.asarray(lift(a.x,a.y,a.depth))
    # The strip is fixed in the measured edge's coordinates. No tool or robot pose.
    u,d = np.meshgrid(np.arange(-100,101),np.arange(3,61))
    x,y = a.pixels(u,d)
    z = depth[y,x]
    keep = face(rgb[y,x])&valid[y,x]&np.isfinite(z)&(z>.10)&(z<.17)
    require(keep.mean()>.80 and min(keep[:12].mean(),keep[-12:].mean())>.75)
    c,s = math.cos(a.angle),math.sin(a.angle)
    dx,dy = x-a.x,y-a.y
    plane = np.stack([np.ones_like(dx),c*dx+s*dy,s*dx-c*dy],-1)[keep]
    measured = z[keep].astype(float)
    coef,_,rank,_ = np.linalg.lstsq(plane,1./measured,rcond=None)
    predicted = plane@coef
    require(rank==3 and (predicted>0).all()
            and np.std(1./predicted-measured)<.00085)

    def point(horizontal,near):
        distance = 1./float(coef@[1.,horizontal,near])
        return np.asarray(lift(a.x+c*horizontal+s*near,a.y+s*horizontal-c*near,distance))
    normal = unit(np.cross(lateral,point(0.,0.)-point(0.,1.)))
    along = unit(np.cross(normal,lateral))
    axes = np.stack([lateral,along,normal])
    require(np.allclose(axes@axes.T,np.eye(3),atol=1.e-8,rtol=0.) and np.linalg.det(axes)>0.)
    return origin,axes


def diagonal(origin,axes,offset_mm):
    require(origin.shape==(3,) and axes.shape==(3,3) and offset_mm.shape==(3,)
            and np.isfinite(offset_mm).all() and np.isfinite(origin).all()
            and np.allclose(axes@axes.T,np.eye(3),rtol=0.,atol=1.e-8) and np.linalg.det(axes)>0.)
    return origin+.001*offset_mm@axes
