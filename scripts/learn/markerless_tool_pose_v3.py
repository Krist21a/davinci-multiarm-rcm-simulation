"""Bounded seven-parameter, observed-surface or corrupted-FK MAP pose inference for 420179."""
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from markerless_tool_reader_v2 import DetectorV2, articulated, material, old, pnp, project
from stage1_errata_v1_2 import local_peaks
from tcp_occlusion_gate_v1_2 import gate, valid


class DetectorV3(DetectorV2):
    """One mask for the whole yaw+jaws assembly; heatmap channels are fixed by training selection."""


def geometry(cad,support):
    points,side = material(cad,support['retained_jaws'])
    yaw = cad['yaw_mesh_V'][support['yaw_vertices']]
    return np.vstack((points,yaw)),np.r_[side,np.zeros(len(yaw),int)]


def render(cad,R,t,theta,k):
    yaw = old.raster(cad['yaw_mesh_V']@R.T+t,cad['yaw_mesh_F'],k)
    return np.minimum(yaw,old.jaws_depth(cad,R,t,theta,k))


def estimate(output,cad,support,k,far,*,rgbd=None,prior=None):
    if (rgbd is None)==(prior is None):
        raise ValueError('supply decoded stereo or corrupted FK, never both')
    seg,heat,vis = [a[0].detach().float() for a in output]
    mask = seg.cpu().numpy()>0
    uv = local_peaks(heat)
    seen = ((heat.flatten(1).amax(1)>0)&(vis>0)).cpu().numpy()
    def fail(reason,**extra):
        return dict(accepted=False,reason=reason,**extra)
    if seen.sum()<4 or not mask.any():
        return fail('insufficient_visible_features')
    pts,side = geometry(cad,support)
    matched,ss,image = pts[seen],side[seen],uv[seen]
    if np.linalg.matrix_rank(image-image.mean(0),tol=1e-5)<2:
        return fail('degenerate_image_configuration')
    pin,limit = cad['hinge_Y'],float(cad['jaw_max'])
    stereo = rgbd is not None
    if stereo:
        rgb,depth,intr = rgbd
        crop,K = old.native_crop(intr)
        if not np.array_equal(k,K) or far!=intr[3]:
            raise ValueError('native intrinsics mismatch')
        z = depth[crop]
        inside = valid(z,far)&ndimage.binary_erosion(mask)
        if inside.sum()<10:
            return fail('insufficient_interior_depth')
        z0 = float(np.median(z[inside]))
        seeds = []
        for jaw in (0.,.65*limit):
            local = articulated(matched,ss,pin,jaw)
            rt = pnp(local,image,k,z0)
            if rt is not None:
                R,t = rt
                seeds.append((np.linalg.norm(project(local@R.T+t,k)-image,axis=1).mean(),R,t,jaw))
        if not seeds:
            return fail('pnp_degenerate')
        _,R,t,j0 = min(seeds,key=lambda p:p[0])
        translation,rotation = .005,np.deg2rad(20)
        low,high = 0.,limit
        overlap_candidate = valid(z,far)&mask
        measured = z[overlap_candidate].astype(float)
    else:
        tcp,j0 = prior
        R = tcp[:3,:3]@cad['T_Y_tip'][:3,:3].T
        t = tcp[:3,3]-R@cad['tip_Y']
        translation,rotation = .003,np.deg2rad(5)
        low,high = max(0.,j0-np.deg2rad(3)),min(limit,j0+np.deg2rad(3))
        if high<=low:
            return fail('jaw_prior_outside_physical_limits')
    def transform(x):
        return Rotation.from_rotvec(x[:3]).as_matrix()@R,t+x[3:6]
    def residual(x):
        A,b = transform(x)
        reproj = (project(articulated(matched,ss,pin,x[6])@A.T+b,k)-image).ravel()
        if not stereo:
            return np.r_[reproj,x[3:6]/.002,x[:3]/np.deg2rad(3.),(x[6]-j0)/np.deg2rad(2.)]
        # Fixed-length vector; non-overlap contributes no invented depth and is independently gated by IoU.
        rz = render(cad,A,b,x[6],k)[overlap_candidate]
        good = np.isfinite(rz)
        delta = np.zeros_like(measured)
        delta[good] = (rz[good]-measured[good])/.001
        return np.r_[reproj,delta]
    ext = np.r_[[rotation]*3,[translation]*3]
    result = least_squares(residual,np.r_[np.zeros(6),np.clip(j0,low,high)],
                           bounds=(np.r_[-ext,low],np.r_[ext,high]),method='trf',loss='soft_l1',
                           x_scale=[.05,.05,.05,.002,.002,.002,.1],max_nfev=80)
    if not result.success:
        return fail('not_converged')
    rank = int(np.linalg.matrix_rank(result.jac))
    if rank!=7:
        return fail('rank_deficient',rank=rank)
    A,b = transform(result.x)
    jaw = float(result.x[6])
    tcp = A@cad['tip_Y']+b
    pix = project(tcp[None],k)[0]
    if not np.isfinite(tcp).all() or not 0<tcp[2]<far or not ((pix>=0)&(pix<mask.shape[::-1])).all():
        return fail('tcp_bounds')
    rz = render(cad,A,b,jaw,k)
    rendered = np.isfinite(rz)
    iou = float((rendered&mask).sum()/max(1,(rendered|mask).sum()))
    if stereo:
        tips = articulated(pts[[1,2]],side[[1,2]],pin,jaw)@A.T+b
        reason = gate(rgb,depth,intr,tcp,tips,mask,rz,rank=rank,iou=iou,surface_crop=crop)
        if reason!='ok':
            return fail(reason,iou=iou)
    elif iou<.50:
        return fail('silhouette_iou',iou=iou)
    return dict(accepted=True,reason='ok',tcp_m=tcp.tolist(),tcp_R=(A@cad['T_Y_tip'][:3,:3]).tolist(),jaw_rad=jaw,
                iou=iou,rank=rank,feature_count=int(seen.sum()))
