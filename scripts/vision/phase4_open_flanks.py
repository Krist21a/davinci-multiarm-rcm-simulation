"""Estimate the fixed edge depth from the two visible shoulders of the sheet."""
import math

import numpy as np

import phase4_open_distance_v2 as bearing
from phase4_open_distance import datum, face, require


def shoulder(side, inward, z_mm):
    """Extrapolate a local plane to the outer boundary between raster rows."""
    require(len(side) >= 180 and np.ptp(side) >= 42. and np.ptp(inward) >= 3.)
    centre = float(np.mean(side))
    design = np.column_stack([np.ones(len(side)),side-centre,inward])
    fit,_,rank,_ = np.linalg.lstsq(design,z_mm,rcond=None)
    require(rank == 3 and np.std(design@fit-z_mm) < .85 and 100. < fit[0] < 170.)
    return centre,float(fit[0])


def surface(rgb, depth, valid, ref, axis):
    """Use native sensor pixels once each, away from the slit and the tool."""
    x0,y0 = int(ref.x),int(ref.y)
    require(245 <= x0 <= depth.shape[1]-160 and 135 <= y0 <= depth.shape[0]-135)
    y,x = np.ogrid[y0-135:y0+135,x0-245:x0+160]
    c,s = math.cos(ref.angle),math.sin(ref.angle)
    u = c*(x-ref.x)+s*(y-ref.y)
    d = s*(x-ref.x)-c*(y-ref.y)
    j,i = np.nonzero((u >= -235) & (u <= 140) & (abs(u) >= 75) & (d > 0) & (d < 4.5))
    yy,xx = y[j,0],x[0,i]
    good = valid[yy,xx] & np.isfinite(depth[yy,xx]) & face(rgb[yy,xx][None,:,:])[0]
    side = u[j,i][good]
    # datum fits the centres of the last skin pixels. The physical edge
    # is half a vertical pixel farther out, projected on the inward axis.
    inward = d[j,i][good]+.5*c
    z_mm = depth[yy[good],xx[good]].astype(float)*1000.
    halves = (side < 0,side > 0)
    (left,lo),(right,hi) = [shoulder(side[k],inward[k],z_mm[k]) for k in halves]
    slope = (hi-lo)/(right-left)
    require(abs(slope*ref.scale-axis[2]) <= .04)
    return lo-left*slope,[int(k.sum()) for k in halves]


def observe(rgb, depth, valid, offsets, geometry):
    try:
        require(set(geometry) == {'mount','edge','edge_shift_mm'})
        shift = geometry['edge_shift_mm']
        require(type(shift) is float and abs(shift) < .25)
        reading = bearing.original.observe(rgb,depth,valid,offsets,geometry['edge'])
        require(reading['observed'])
        ref = datum(rgb,depth,valid,36)
        z,counts = surface(rgb,depth,valid,ref,reading['axes'][0])
        z = (z+shift)*.001
        require(.10 < z < .17)
        mount = geometry['mount']
        measured = z*bearing.ray(ref,mount['centre_px'])
        return bearing.recover(ref,dict(reading,edge_m=measured.tolist(),flanks=counts),mount)
    except (ValueError,TypeError,KeyError,ArithmeticError,IndexError,np.linalg.LinAlgError):
        return dict(observed=False)
