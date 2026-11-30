"""Image-only detector and CAD reader for the 420179; replay labels are used only by supervision()."""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from markerless_stage1_data import SIZE, native_crop
from markerless_stage1_supervision import project
from slit_lip_track_net_v2 import block, up, gaussian_loss

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vision'))
import markerless_tool_pose as geo

NAMES = ('shaft_left','shaft_right','pitch_pin','jaw_pin','blade_plus_mid','blade_minus_mid',
         'blade_plus_tip','blade_plus_edge','blade_minus_tip','blade_minus_edge')
MIN_IOU = .5


def landmarks(cad):
    hinge = cad['hinge_Y']
    points,side = [hinge],[0]
    for s,key in ((1,'jaw_plus'),(-1,'jaw_minus')):
        v = cad[key+'_V']
        middle = v[np.abs(v[:,1]-.36*v[:,1].max())<.0006]
        points.append(middle[np.argmax(s*middle[:,0])])
        side.append(s)
    for s,key in ((1,'jaw_plus'),(-1,'jaw_minus')):
        v = cad[key+'_V']
        edge = v[np.abs(v[:,1]-.65*v[:,1].max())<.0006]
        points.extend((v[np.argmax(v[:,1])],edge[np.argmax(s*edge[:,0])]))
        side.extend([s,s])
    return np.array(points),np.array(side)


def raster(verts,faces,k):
    """Vectorized native pixel-centre, perspective-correct triangle z-buffer."""
    tri = verts[faces]
    tri = tri[(tri[:,:,2]>1e-5).all(1)]
    zbuf = np.full((SIZE,SIZE),np.inf)
    if not len(tri):
        return zbuf
    uv = project(tri.reshape(-1,3),k).reshape(-1,3,2)
    lo = np.clip(np.ceil(uv.min(1)),0,SIZE).astype(int)
    hi = np.clip(np.floor(uv.max(1))+1,0,SIZE).astype(int)
    width,height = np.maximum(hi-lo,0).T
    total = width*height
    idx = np.repeat(np.arange(len(tri)),total)
    if not len(idx):
        return zbuf
    offsets = np.arange(len(idx))-np.repeat(np.cumsum(total)-total,total)
    x,y = lo[idx,0]+offsets%width[idx],lo[idx,1]+offsets//width[idx]
    rel = np.column_stack((x,y))-uv[idx,0]
    b,c = (uv[:,j]-uv[:,0] for j in (1,2))
    cross = lambda a,b: a[:,0]*b[:,1]-a[:,1]*b[:,0]
    det = cross(b,c)[idx]
    with np.errstate(divide='ignore',invalid='ignore'):
        s,t = cross(rel,c[idx])/det,cross(b[idx],rel)/det
        a = 1-s-t
        good = (abs(det)>1e-9)&(s>=0)&(t>=0)&(a>=0)
        depth = 1/(a/tri[idx,0,2]+s/tri[idx,1,2]+t/tri[idx,2,2])
    np.minimum.at(zbuf,(y[good],x[good]),depth[good])
    return zbuf


def jaws_depth(cad,R,t,angle,k):
    z = np.full((SIZE,SIZE),np.inf)
    for sign,key in ((1,'jaw_plus'),(-1,'jaw_minus')):
        v = Rotation.from_rotvec([0,0,sign*angle/2]).apply(cad[key+'_V'])+cad['hinge_Y']
        z = np.minimum(z,raster(v@R.T+t,cad[key+'_F'],k))
    return z


def supervision(a,label,shaft,cad,prefix):
    """Only confirmed visible features of the cutter. Shaft borders are view-dependent."""
    crop,k = native_crop(a[prefix+'intrinsics'])
    z = a[prefix+'depth'][crop]
    Rc,tc = a[prefix+'cam_R'],a[prefix+'cam_t']
    yaw = a['label_yaw_M']
    R,t = Rc.T@yaw[:3,:3],(yaw[:3,3]-tc)@Rc
    angle = float(a['label_jaw_rad'])
    points,side = landmarks(cad)
    xyz = geo.jaw_points(points,side,cad['hinge_Y'],angle)@R.T+t
    pitch = label['label_pitch']
    pivot = (pitch[:,3]-tc)@Rc
    M = label['label_shaft']
    verts = (shaft@M[:,:3].T+M[:,3]-tc)@Rc
    # The verified scene shaft is cylindrical. Take tangent rays of a distal cross section.
    _,_,vt = np.linalg.svd(verts-verts.mean(0),full_matrices=False)
    axis = vt[0]
    if axis@(verts.mean(0)-pivot)<0:
        axis = -axis
    distal = verts[(verts-pivot)@axis<((verts-pivot)@axis).min()+.001]
    centre = distal.mean(0)+axis*.003
    rad = np.max(np.linalg.norm(np.cross(distal-centre,axis),axis=1))
    perp = -centre+axis*(centre@axis)
    L = np.linalg.norm(perp)
    if not L>rad>0:
        raise ValueError('shaft geometry does not define two tangent edges')
    base = perp/L
    lateral = np.cross(axis,base)
    p0 = centre+base*rad**2/L
    half = rad*np.sqrt(1-(rad/L)**2)*lateral
    tangent = np.stack((p0-half,p0+half))
    tangent = tangent[np.argsort(project(tangent,k)[:,0],kind='stable')]
    full = np.vstack((tangent,pivot,xyz))
    uv = project(full,k)
    ok = np.isfinite(uv).all(1)&(uv>=1).all(1)&(uv<SIZE-1).all(1)&(full[:,2]>0)
    x,y = np.where(ok[:,None],uv,0).round().astype(int).T
    zjaw = jaws_depth(cad,R,t,angle,k)
    visjaw = (z>0)&(np.abs(z-zjaw)<=.0005)
    # Pin axes lie inside their hardware; corroborate their projected region against
    # the true exterior surface, not the (unobservable) axis depth.
    Rp,tp = Rc.T@pitch[:,:3],pivot
    zp = raster(cad['pitch_mesh_V']@Rp.T+tp,cad['pitch_mesh_F'],k)
    valid_surface = (z>0)&(np.abs(z-zp)<=.0005)
    for i in range(len(ok)):
        if not ok[i]:
            continue
        if i<2 or i>=4:
            patch = z[y[i]-1:y[i]+2,x[i]-1:x[i]+2]
            ok[i] = bool(((patch>0)&(abs(patch-full[i,2])<=.0005)).any())
        else:
            support = valid_surface if i==2 else visjaw
            ok[i] = bool(support[y[i],x[i]])
    mask = np.full(z.shape,255,dtype=np.uint8)
    known = np.isfinite(z)&(z>0)&(z.astype(float)<=float(a[prefix+'intrinsics'][3]))
    mask[known&~ndimage.binary_dilation(np.isfinite(zjaw),iterations=1)] = 0
    mask[visjaw] = 1
    return np.where(ok[:,None],uv,0).astype(np.float32),ok,mask


class ToolDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.h,self.m,self.l = block(4,12),block(12,20,2),block(20,32,2)
        self.context = nn.Sequential(block(32,40,2),block(40,40,2),block(40,40))
        self.mid,self.high = block(92,24),block(36,16)
        self.head,self.vis = nn.Conv2d(16,1+len(NAMES),1),nn.Linear(40,len(NAMES))

    def forward(self,x):
        h = self.h(x)
        m = self.m(h)
        lo = self.l(m)
        f = self.context(lo)
        y = self.head(self.high(up(self.mid(up(up(f,lo),m)),h)))
        return y[:,0],y[:,1:],self.vis(f.amax((2,3)))


def objective(out,points,vis,label):
    mask,heat,v = out
    loss = gaussian_loss(heat,points,vis)+.25*F.binary_cross_entropy_with_logits(v.float(),vis.float())
    s = mask.float()
    pos,neg = label==1,label==0
    return loss+(F.softplus(-s)*pos).sum()/pos.sum().clamp_min(1)+(F.softplus(s)*neg).sum()/neg.sum().clamp_min(1)


def pose_from_detection(out,cad,k,far,*,depth=None,prior=None):
    """Exactly one input stream: decoded camera depth OR a corrupted, camera-frame TCP prior."""
    if (depth is None)==(prior is None):
        raise ValueError('supply decoded depth or corrupted FK, never both')
    seg,heat,vis = (v[0].detach().float().cpu() for v in out)
    mask = (seg>0).numpy()
    indices = heat.flatten(1).argmax(1).numpy()
    uv = np.column_stack((indices%SIZE,indices//SIZE))
    ok = (vis.numpy()[3:]>0)&(heat.flatten(1).amax(1).numpy()[3:]>0)
    if ok.sum()<4 or not mask.any():
        return dict(valid=False,reason='insufficient_visible_CAD_features')
    points,side = landmarks(cad)
    image = uv[3:][ok]
    pts,ss = points[ok],side[ok]
    intr = np.array([SIZE,SIZE,k[0],far])
    if prior is not None:
        tcp,jaw = prior
        R = tcp[:3,:3]@cad['T_Y_tip'][:3,:3].T
        t = tcp[:3,3]-R@cad['tip_Y']
    else:
        # Depth-only initialization: align observable correspondences, never use FK as a fallback.
        z = depth[image[:,1],image[:,0]]
        usable = np.isfinite(z)&(z>0)
        if usable.sum()<4:
            return dict(valid=False,reason='insufficient_depth_correspondences')
        xyz = np.column_stack(((k[2:]-image[usable])*z[usable,None]/k[:2],z[usable]))
        jaw = 0.
        local = geo.jaw_points(pts[usable],ss[usable],cad['hinge_Y'],jaw)
        u,s,vt = np.linalg.svd((local-local.mean(0)).T@(xyz-xyz.mean(0)))
        if s[1]<1e-12:
            return dict(valid=False,reason='degenerate_depth_initialization')
        R = vt.T@np.diag([1.,1.,np.linalg.det(vt.T@u.T)])@u.T
        t = xyz.mean(0)-R@local.mean(0)
    fit = geo.fit_features(image,pts,ss,cad['hinge_Y'],intr,R,t,jaw,jaw_limits=(0.,float(cad['jaw_max'])),
                           translation_radius_m=.005,rotation_radius_rad=np.deg2rad(20))
    z = jaws_depth(cad,fit.rotation,fit.translation_m,fit.jaw_rad,k)
    rendered = np.isfinite(z)
    overlap = mask&rendered
    iou = overlap.sum()/max(1,(mask|rendered).sum())
    rms = None
    if depth is not None:
        good = overlap&np.isfinite(depth)&(depth>0)
        rms = float(np.sqrt(np.mean((depth[good]-z[good])**2))) if good.any() else np.inf
    valid,reason = geo.assess_fit(fit,depth,intr,cad['tip_Y'],iou,min_iou=MIN_IOU,surface_rms_m=rms)
    result = dict(valid=bool(valid),reason=reason,silhouette_iou=float(iou),jacobian_rank=fit.jacobian_rank,
                  surface_rms_m=rms if rms is not None and np.isfinite(rms) else None)
    if valid:
        result.update(tcp_m=(fit.rotation@cad['tip_Y']+fit.translation_m).tolist(),
                      tcp_R=(fit.rotation@cad['T_Y_tip'][:3,:3]).tolist(),jaw_rad=fit.jaw_rad)
    return result
