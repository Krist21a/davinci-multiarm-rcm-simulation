"""Single-owner raster samples for the two sides of a rotated optical transect.

Engineering geometry only. This module has no endpoint or motion interface.
"""
from dataclasses import dataclass
import math

import numpy as np

from phase4_plain_read import datum, face, wall, require
from phase4_span import point

CENTRE = -6.5
VARIANTS = ('normalized', 'projected')


@dataclass(frozen=True)
class Strip:
    x: np.ndarray
    y: np.ndarray
    u: np.ndarray
    d: np.ndarray
    column: np.ndarray

    def indices(self, width):
        return self.y*width+self.x


def strips(axis, shape):
    """Inverse-map native pixel centres, splitting the centre boundary to the right."""
    height,width = shape
    require(height>0 and width>0 and np.isfinite([axis.angle,axis.x,axis.y]).all())
    c,s = math.cos(axis.angle),math.sin(axis.angle)
    u0,u1 = CENTRE-16,CENTRE+16
    d0,d1 = -.5,360.5
    cu,cd = np.array([[u0,u0,u1,u1],[d0,d1,d0,d1]])
    cx,cy = axis.x+c*cu+s*cd,axis.y+s*cu-c*cd
    require(cx.min()>=-.5 and cy.min()>=-.5 and cx.max()<=width-.5 and cy.max()<=height-.5)
    # Use a conservative integer bounding box, then test the continuous
    # rectangle. Never fold clipped positions onto the edge of the camera.
    x0,y0 = max(0,math.floor(cx.min())),max(0,math.floor(cy.min()))
    x1,y1 = min(width,math.ceil(cx.max())+1),min(height,math.ceil(cy.max())+1)
    dy,dx = np.ogrid[y0:y1,x0:x1]
    du,dv = dx-axis.x,dy-axis.y
    u,d = c*du+s*dv,s*du-c*dv
    valid = (u>=u0)&(u<u1)&(d>=d0)&(d<d1)
    sy,sx = np.nonzero(valid)
    u,d = u[valid],d[valid]
    result = []
    for mask,start in ((u<CENTRE,u0),(u>=CENTRE,CENTRE)):
        column = np.floor(u[mask]-start).astype(np.intp)
        require(len(column)>0 and np.all((0<=column)&(column<16)))
        result.append(Strip(sx[mask]+x0,sy[mask]+y0,u[mask],d[mask],column))
    return tuple(result)


def extract(side,rgb,z,valid):
    """Find lip, rim and valid depth samples without consulting the other bank."""
    x,y,cols = side.x,side.y,side.column
    colors = rgb[y,x][None,...]
    skin = face(colors)[0]
    edge = skin|wall(colors)[0]
    ends,top = np.full(16,-np.inf),np.full(16,-np.inf)
    np.maximum.at(ends,cols[skin],side.d[skin])
    np.maximum.at(top,cols[edge],side.d[edge])
    require(np.all((ends>40)&(ends<260)))
    chosen = abs(ends-np.median(ends))<8
    require(chosen.sum()>=12)
    # Actual lateral coordinate of the leading pixel of each column.
    leading = skin&(side.d==ends[cols])
    counts = np.bincount(cols[leading],minlength=16)
    require(np.all(counts>0))
    transverse = np.bincount(cols[leading],weights=side.u[leading]-CENTRE,minlength=16)/counts
    slope,lip = np.polyfit(transverse[chosen],ends[chosen],1)
    residual = ends[chosen]-(lip+slope*transverse[chosen])
    require(abs(slope)<.6 and np.std(residual)<1.3)
    # Same two-pixel margin and four lip rows in nearest-centre bins.
    row = np.floor(side.d+.5)
    last = np.floor(ends[cols]+.5)
    inside = (row>=2)&(row<=last-2)&chosen[cols]
    good = inside&skin&valid[y,x]&np.isfinite(z[y,x])
    require(good.sum()>=.85*inside.sum() and (good&(row>=last-5)).sum()>=48)
    t = side.d[good]/ends[cols[good]]
    require(np.histogram(t,bins=np.linspace(0,1,9))[0].min()>=.06*inside.sum())
    depth = z[y[good],x[good]].astype(float)*1000
    require(np.all((100<depth)&(depth<170)))
    return dict(ids=side.indices(z.shape[1])[good],rim=int(np.count_nonzero(
                (top-ends>=22)&(top-ends<=42))),depth=depth,t=t,d=side.d[good],
                lateral=(side.u[good]-CENTRE)/8,lip_px=float(lip))


def bank(axis,region,variant):
    """Evaluate both banks at the same optical transect, with separate estimates."""
    require(variant in VARIANTS)
    lip = region['lip_px']
    h = (region['t'] if variant=='normalized' else region['d']/lip)-1.
    z = region['depth']
    design = np.column_stack((np.ones(len(h)),h,h*h,region['lateral']))
    fit,_,rank,_ = np.linalg.lstsq(design,z,rcond=None)
    sigma = float(np.std(z-design@fit))
    require(rank==4 and .25<=sigma<=.85 and abs(fit[1]/lip)<.12 and abs(fit[3]/8)<.09)
    c,s = math.cos(axis.angle),math.sin(axis.angle)
    x,y = axis.x+CENTRE*c,axis.y+CENTRE*s
    far = point(x,y,1000*axis.depth)
    near = point(x+s*lip,y-c*lip,fit[0])
    length = float(np.linalg.norm(far-near))
    require(1.<length<13.5)
    return dict(samples=len(z),length_mm=length,lip_px=lip,residual_mm=sigma,tip_depth_mm=float(fit[0]))


def regions(rgb,depth,valid):
    axis = datum(rgb,depth,valid,20)
    sides = strips(axis,depth.shape)
    measurements = [extract(side,rgb,depth,valid) for side in sides]
    require(sum(t['rim'] for t in measurements)>=26)
    return axis,measurements


def measure(axis,measurements,variant):
    require(len(measurements)==2)
    banks = [bank(axis,r,variant) for r in measurements]
    return dict(banks=banks,x=axis.x,y=axis.y,angle=axis.angle,z=axis.depth)


def progress(current,reference=None):
    """Return measurements only. Any inconsistent estimate raises Unreadable."""
    lengths = [b['length_mm'] for b in current['banks']]
    require(len(lengths)==2 and abs(lengths[0]-lengths[1])<=.45)
    if reference is None:
        require(all(10.5<t<12. for t in lengths))
        return None
    require(abs(current['z']-reference['z'])<.001 and abs(current['angle']-reference['angle'])<.01
            and math.hypot(current['x']-reference['x'],current['y']-reference['y'])<8.)
    prior = [b['length_mm'] for b in reference['banks']]
    require(len(prior)==2 and all(10.5<t<12. for t in prior) and abs(prior[0]-prior[1])<=.45)
    distances = [13.*(1.-c/b) for c,b in zip(lengths,prior,strict=True)]
    require(min(distances)>0 and abs(distances[0]-distances[1])<=.45)
    return distances
