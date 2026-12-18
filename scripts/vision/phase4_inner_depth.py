"""Measure a visible inner ray from two disjoint sets of native pixels on this exposure."""
import numpy as np

from phase4_plain_read import face
from s1b_planes_v4 import station_depth


def measure(packet,q,k,scale,centre):
    rgb,z,valid = packet
    if (z.ndim!=2 or rgb.shape!=z.shape+(3,) or valid.shape!=z.shape
            or q is None or np.shape(q)!=(2,) or not np.isfinite(q).all()):
        return None
    h,w = z.shape
    u,v = centre
    origin = (np.array([w,h])-1)*.5
    point = origin+(np.array(q)-k[2:])*scale
    radius = 2.*scale
    r = int(np.ceil(radius))+2
    if min(u,v)<r or u+r>=w or v+r>=h or np.max(abs(point-[u,v]))>scale:
        return None
    y,x = np.mgrid[v-r:v+r+1,u-r:u+r+1]
    on = face(rgb[y,x]) & valid[y,x].astype(bool) & np.isfinite(z[y,x]) & (z[y,x]>0.)
    dx,dy = x-point[0],y-point[1]
    disk = dx*dx+dy*dy<=radius**2
    if not on[r,r] or not np.all(on[disk]):
        return None
    # Exclude the original HD centre from both fits. Keep it as an independent veto.
    disk[r,r] = False
    depths = []
    for parity in (0,1):
        use = disk & ((x+y)%2==parity)
        if any((use & (a*dx>0) & (b*dy>0)).sum()<8 for a in (-1,1) for b in (-1,1)):
            return None
        depth = station_depth(np.column_stack((dx[use],dy[use])),z[y[use],x[use]])
        if depth is None or abs(depth-float(z[v,u]))>.003:
            return None
        depths.append(float(depth))
    if abs(depths[0]-depths[1])>.0005:
        return None
    xyz = np.r_[(k[2:]-q)/k[:2],1.]*np.mean(depths)
    return dict(xyz=xyz.tolist(),depths=depths,raw=float(z[v,u]),pixels=int(disk.sum()))
