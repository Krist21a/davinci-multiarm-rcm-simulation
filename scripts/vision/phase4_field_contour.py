"""Optical framing of a closed blade. No 3D pose certificate, cut or movement authority."""
import numpy as np
from scipy import ndimage

import s2c_markerless_view_v1 as policy
import phase4_view_feedback as measured
from phase4_view_feedback import FOCAL,SIZE,require

# The calibrated distance from closed tip to pivot is below 11 mm. Add a 2 mm
# observation allowance for framing only. The near camera must still locate the blade.
REACH_M = .011
ALLOWANCE_M = .002


def contour(frames,view):
    center = measured.check_view(view)
    rgb,z,valid = frames
    require(rgb.shape==(*SIZE[::-1],3) and z.shape==valid.shape==SIZE[::-1]
            and rgb.dtype==np.uint8 and valid.dtype==bool and np.array_equal(z>0.,valid)
            and np.isfinite(z).all(),'invalid optical arrays')
    u,v = center
    pitch = FOCAL/view['depth']*.001
    left,right = int(u-13*pitch),int(u+13*pitch)+1
    top,bottom = int(v-20*pitch),int(v)+1
    require(0<=left<right<=SIZE[0] and 0<=top<bottom<=SIZE[1],'cropped bank neighborhood')
    crop = np.s_[top:bottom,left:right]
    r,g,b = rgb[crop].astype(np.int16).transpose(2,0,1)
    d = z[crop]
    # Adjacent tool metal is blue-grey. The near occluder, pink bank and invalid rays
    # cannot contribute pixels. Keep connected silhouettes, including an opposing grasper.
    mask = valid[crop]&(b>r+5)&(b>g+2)&(d>.7*view['depth'])&(d<1.1*view['depth'])
    labels,_ = ndimage.label(mask,np.ones((3,3)))
    options = []
    for k in np.flatnonzero(np.bincount(labels.ravel())>=4.*pitch**2):
        if not k:
            continue
        y,x = np.nonzero(labels==k)
        x += left
        y += top
        nearest = np.hypot(x-u,y-v).argmin()
        tip = np.array([x[nearest],y[nearest]],float)
        if abs(tip[0]-u)>4.*pitch or not 0.<v-tip[1]<=8.*pitch or tip[1]-min(y)<4.*pitch:
            continue
        local = np.hypot(x-tip[0],y-tip[1])<=pitch
        if np.count_nonzero(local)<6:
            continue
        depth = float(np.median(z[y[local],x[local]]))
        options.append((tip,depth,len(x)))
    require(len(options)==1,'no unique distal metal contour')
    tip,depth,count = options[0]
    # Project the enclosing sphere at the closest possible depth. This intentionally
    # includes space around the visible contour, even when a foreground object hides the shaft.
    radius = REACH_M+ALLOWANCE_M
    require(depth>radius,'invalid blade neighborhood')
    half = float(radius*(FOCAL+np.max(np.abs(tip-(np.asarray(SIZE)-1.)/2.)))/(depth-radius))
    low,high = np.asarray(view['bank_bounds'])
    box = np.stack((np.minimum(low,tip-half),np.maximum(high,tip+half)))
    measured.check_pixels(box,(2,2))
    return dict(tip_px=tip.tolist(),depth_m=depth,pixels=count,radius_px=half,bounds=box.tolist())


def request(rig,reference,view,blade,q,R,t):
    """Suggest only an ECM direction using the observed box and measured foreground."""
    anchor = measured.check_view(reference)
    measured.check_view(view)
    q = measured.camera(q)
    bounds = measured.check_pixels(blade['bounds'],(2,2))
    require(np.all(bounds[0]<bounds[1]),'invalid coverage')
    result = policy.view_error(dict(view,bounds=bounds),anchor)
    if result is None:
        return dict(status='STATIONARY')
    mode,desired,point,z = result
    axes = policy._axes(q,rig)
    def jac(p,d):
        return policy.pixel_jacobian(FOCAL,SIZE,p,d,axes,rig['rcm_world'],R,t)
    J = jac(point,z)
    if mode=='parallax':
        J -= jac(blade['tip_px'],blade['depth_m'])
    require(np.isfinite(J).all() and np.linalg.cond(J)<=20.,'insufficient viewpoint leverage')
    delta = policy.project_disk(J,desired,q[:2]-policy.ENVELOPE_MID_DEG,
                                policy.ENVELOPE_HALF_DEG,policy.RATE_DISK_DEG)
    gain = float(np.linalg.norm(desired)-np.linalg.norm(desired-J@delta))
    require(gain>=1. and 0.<np.linalg.norm(delta)<=policy.MAX_STEP_DEG+1.e-9,'no useful camera correction')
    measured.camera(q+np.r_[delta,0.])
    return dict(status='REQUEST',mode=mode,delta_deg=delta.tolist(),desired_px=desired.tolist(),
                predicted_gain_px=gain)
