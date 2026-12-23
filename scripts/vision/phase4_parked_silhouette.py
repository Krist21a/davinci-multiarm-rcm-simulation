"""Optical-only visibility diagnostic for a stationary closed blade. No motion interface."""
import numpy as np
from scipy import ndimage

import phase4_field_contour as eye
from phase4_field_contour import FOCAL,SIZE,require,ALLOWANCE_M,REACH_M

CENTER = (np.asarray(SIZE)-1.)/2.


def metal(frames,view,blade):
    """Preserve the whole connected component near the closed tip, including uncertain metal."""
    rgb,z,valid = frames
    u,v = np.asarray(blade['tip_px'],int)
    r,g,b = rgb.astype(np.int16).transpose(2,0,1)
    mask = valid&(b>r+5)&(b>g+2)&(z>.7*view['depth'])&(z<1.1*view['depth'])
    labels,_ = ndimage.label(mask,np.ones((3,3)))
    require(labels[v,u]!=0,'disconnected metal')
    y,x = np.nonzero(labels==labels[v,u])
    uv = np.stack((x,y),axis=1)
    d = z[y,x]
    xyz = np.column_stack(((CENTER-uv)*d[:,None]/FOCAL,d))
    tip = np.r_[(CENTER-[u,v])/FOCAL,1.]*blade['depth_m']
    keep = np.linalg.norm(xyz-tip,axis=1)<=REACH_M+ALLOWANCE_M
    require(keep.sum()>=6,'insufficient tip neighborhood')
    return uv[keep]


def gap(points,box):
    lo,hi = np.array(box)
    offsets = np.maximum(np.maximum(lo-points,points-hi),0.)
    return float(np.linalg.norm(offsets,axis=1).min())


def rectangle(box,other):
    lo,hi = np.asarray(box)
    a,b = np.asarray(other)
    return float(np.linalg.norm(np.maximum(np.maximum(lo-b,a-hi),0.)))


def observe(clear,current):
    """Compare the enclosing box and a depth-limited reference silhouette at measured tip scale."""
    reference,template = clear
    frames,view = current
    require(not template['objects'],'occluded reference')
    first = eye.contour(reference,template)
    blade = eye.contour(frames,view)
    def guard(b):
        d = b['depth_m']-REACH_M-ALLOWANCE_M
        return float(ALLOWANCE_M*(FOCAL+np.max(np.abs(b['tip_px']-CENTER)))/d)
    tip = np.array(blade['tip_px'])
    ratio = first['depth_m']/blade['depth_m']
    registered = (metal(reference,template,first)-first['tip_px'])*ratio+tip
    live = metal(frames,view,blade)
    points = np.vstack((registered,live,tip))
    padding = guard(blade)
    region = np.stack((points.min(0)-padding,points.max(0)+padding))
    eye.measured.check_pixels(region,(2,2))
    boxes = [[a,b] for a,b,z in view['objects']]
    old = [rectangle(blade['bounds'],b) for b in boxes]
    distances = [min(gap(points,b),rectangle(view['bank_bounds'],b)) for b in boxes]
    return dict(tip=tip.tolist(),allowance_px=padding,objects=boxes,scale=ratio,
        box_gap_px=old,silhouette_gap_px=distances,bank=view['bank_bounds'],
        box_clear=all(x>0. for x in old),silhouette_clear=all(x>padding for x in distances),
        authority=False),points
