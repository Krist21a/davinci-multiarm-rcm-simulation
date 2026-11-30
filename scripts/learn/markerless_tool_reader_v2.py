"""420179 pose from native 2D CAD features, articulated shaft tangents, and permitted sensor inputs."""
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch
from torch import nn

import s1c_features_v1 as old
from s1c_support_v2 import KEEP
from tcp_occlusion_gate_v1_1 import gate, valid


class DetectorV2(old.ToolDetector):
    def __init__(self,n):
        super().__init__()
        self.head,self.vis = nn.Conv2d(16,n+1,1),nn.Linear(40,n)


def material(cad,selected):
    xyz,s = old.landmarks(cad)
    indices = np.array(KEEP[2:])-3
    return (np.vstack((xyz[indices],[p['xyz'] for p in selected])),
            np.r_[s[indices],[p['side'] for p in selected]])


def articulated(points,side,pin,angle):
    c,s = np.cos(side*angle/2),np.sin(side*angle/2)
    v = np.column_stack((c*points[:,0]-s*points[:,1],s*points[:,0]+c*points[:,1],points[:,2]))
    return v+(side!=0)[:,None]*pin


def shaft_uv(R,t,cad,k,yaw,pitch):
    # PSM2: URDF cylinder r=4.2 mm, distal end 9.6 mm before wrist pitch;
    # the labelled tangent cross-section is 3 mm farther back on that cylinder.
    P = R@Rotation.from_rotvec([0.,0.,-yaw]).as_matrix()@cad['T_PY'][:3,:3].T
    pivot = t-P@cad['T_PY'][:3,3]
    axis = P@np.array([-np.cos(pitch),np.sin(pitch),0.])
    centre = pivot+.0126*axis
    perp = -centre+axis*(centre@axis)
    L = np.linalg.norm(perp)
    if L<=.0042:
        return np.full((2,2),1e5)
    base = perp/L
    mid = centre+base*.0042**2/L
    delta = .0042*np.sqrt(1-(.0042/L)**2)*np.cross(axis,base)
    uv = project(np.stack((mid-delta,mid+delta)),k)
    return uv[np.argsort(uv[:,0],kind='stable')]


def project(x,k):
    z = np.maximum(x[:,2,None],1e-6)
    return np.where(x[:,2,None]>1e-6,k[2:]-k[:2]*x[:,:2]/z,1e5)


def pnp(points,uv,k,z0):
    """Metric-scale weak-perspective rotation seed, followed by calibrated nonlinear perspective-n-point."""
    n = (k[2:]-uv)/k[:2]
    centre = points.mean(0)
    X = points-centre
    if np.linalg.matrix_rank(X,tol=1e-7)<2:
        return None
    affine = np.linalg.lstsq(X,(n-n.mean(0))*z0,rcond=1e-7)[0].T
    u,_,vt = np.linalg.svd(affine,full_matrices=False)
    axes = u@vt
    R = np.vstack((axes,np.cross(*axes)))
    t = np.r_[n.mean(0)*z0,z0]-R@centre
    def residual(p):
        delta = Rotation.from_rotvec(p[:3]).as_matrix()@R
        return (project(points@delta.T+t+p[3:],k)-uv).ravel()
    ext = np.r_[[np.pi]*3,[.01,.01,.003]]
    fit = least_squares(residual,np.zeros(6),bounds=(-ext,ext),method='trf',loss='soft_l1',
                        x_scale=[.2,.2,.2,.002,.002,.002],max_nfev=55)
    if not fit.success or not np.isfinite(fit.x).all():
        return None
    return Rotation.from_rotvec(fit.x[:3]).as_matrix()@R,t+fit.x[3:]


def estimate(output,cad,selected,k,far,*,rgbd=None,prior=None):
    if (rgbd is None)==(prior is None):
        raise ValueError('supply exactly one permitted sensor stream')
    if rgbd is None:
        depth = None
    else:
        rgb,full_depth,intr = rgbd
        crop,expected_k = old.native_crop(intr)
        if not np.array_equal(k,expected_k) or intr[3]!=far:
            raise ValueError('mismatched native camera')
        depth = full_depth[crop]
    seg,heat,vis = [t[0].detach().float().cpu().numpy() for t in output]
    h,w = seg.shape
    mask = seg>0
    ij = heat.reshape(len(vis),-1).argmax(1)
    uv = np.column_stack((ij%w,ij//w))
    ok = (heat.max((1,2))>0)&(vis>0)
    def fail(reason,**extra):
        return dict(accepted=False,reason=reason,**extra)
    opt_shaft = ok[:2]
    if not mask.any() or sum(ok[2:])<4:
        return fail('insufficient_CAD_correspondences')
    if not opt_shaft.any():
        return fail('no_visible_shaft_tangent')
    points,side = material(cad,selected)
    pts,ss,image = points[ok[2:]],side[ok[2:]],uv[2:][ok[2:]]
    limit = float(cad['jaw_max'])
    if depth is not None:
        ds = depth[ndimage.binary_erosion(mask)&valid(depth,far)]
        if len(ds)<10:
            return fail('insufficient_interior_depth')
        z0 = float(np.median(ds))
        # Estimate jaw by choosing the best image-only PnP initial hypothesis.
        candidates = []
        for jaw in (0.,limit*.65):
            pos = articulated(pts,ss,cad['hinge_Y'],jaw)
            seed = pnp(pos,image,k,z0)
            if seed is not None:
                R,t = seed
                e = np.median(np.linalg.norm(project(pos@R.T+t,k)-image,axis=1))
                candidates.append((float(e),R,t,jaw))
        if not candidates:
            return fail('pnp_degenerate')
        _,R,t,jaw = min(candidates,key=lambda c:c[0])
    else:
        tcp,jaw = prior
        R = tcp[:3,:3]@cad['T_Y_tip'][:3,:3].T
        t = tcp[:3,3]-R@cad['tip_Y']
    # Wrist yaw and pitch are nuisance DOF; shaft tangents must not be welded to the yaw link.
    def geom(x):
        return Rotation.from_rotvec(x[:3]).as_matrix()@R,t+x[3:6]
    def residual(x):
        A,b = geom(x)
        p = articulated(pts,ss,cad['hinge_Y'],x[6])
        jaw_err = project(p@A.T+b,k)-image
        tan_err = (shaft_uv(A,b,cad,k,x[7],x[8])-uv[:2])[opt_shaft]
        return np.r_[jaw_err.ravel(),tan_err.ravel()]
    ext = np.array([.35]*3+[.005]*3+[limit,np.pi/2,np.pi/2])
    lo = -ext.copy()
    lo[6] = 0.
    fit = least_squares(residual,np.r_[np.zeros(6),np.clip(jaw,0,limit),0.,0.],
                        bounds=(lo,ext),method='trf',loss='soft_l1',
                        x_scale=np.r_[[.05]*3,[.002]*3,[.1]*3],max_nfev=100)
    rank = int(np.linalg.matrix_rank(fit.jac))
    if not fit.success or rank!=9:
        return fail('not_converged' if not fit.success else 'rank_deficient',rank=rank)
    A,b = geom(fit.x)
    angle = fit.x[6]
    tcp = A@cad['tip_Y']+b
    puv = project(tcp[None],k)[0]
    if not 0<tcp[2]<far or not ((puv>=0)&(puv<[w,h])).all():
        return fail('tcp_bounds')
    rz = old.jaws_depth(cad,A,b,angle,k)
    rendered = np.isfinite(rz)
    iou = float((mask&rendered).sum()/max(1,(mask|rendered).sum()))
    if depth is not None:
        tips = articulated(points,side,cad['hinge_Y'],angle)[[1,2]]@A.T+b
        verdict,reason = gate(rgb,full_depth,intr,tcp,tips,mask,rz,full_rank=True,iou=iou,surface_crop=crop)
        if verdict!='clear':
            return fail(reason,rank=rank,iou=iou)
    elif iou<.5:
        return fail('silhouette_iou',rank=rank,iou=iou)
    return dict(accepted=True,reason='ok',tcp_m=tcp.tolist(),tcp_R=(A@cad['T_Y_tip'][:3,:3]).tolist(),
                jaw_rad=float(angle),iou=iou,rank=rank,shaft_tangents=int(opt_shaft.sum()))
