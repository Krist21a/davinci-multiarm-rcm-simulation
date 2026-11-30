"""Jaw-only seven-DOF bounded reader. No scorer, clean depth, or label inputs."""
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from markerless_tool_reader_v2 import DetectorV2, articulated, material, old, pnp, project
from raster_v3_1 import Jaws
from stage1_errata_v1_2 import local_peaks
from tcp_occlusion_gate_v1_2 import gate, valid


class DetectorV3_1(DetectorV2):
    """Registered jaw-only foreground and visibility/heatmap channels."""


class Reader:
    def __init__(self,cad,support):
        self.cad,self.mesh = cad,Jaws(cad)
        self.points,self.sides = material(cad,support['retained']+support['selected'])
        if len(self.points)!=len(support['features']) or support['features'][1:3]!=['blade_plus_tip','blade_minus_tip']:
            raise ValueError('feature order does not match blade-tip veto')

    def estimate(self,output,k,far,*,rgbd=None,prior=None):
        if (rgbd is None)==(prior is None):
            raise ValueError('specify one sensor stream')
        seg,heat,vis = [a[0].detach().float() for a in output]
        mask = seg.cpu().numpy()>0
        uv = local_peaks(heat)
        seen = ((heat.flatten(1).amax(1)>0)&(vis>0)).cpu().numpy()
        def fail(reason,**fields):
            return dict(accepted=False,reason=reason,**fields)
        if seen.sum()<4 or not mask.any():
            return fail('insufficient_visible_features')
        pts,s,image = self.points[seen],self.sides[seen],uv[seen]
        if np.linalg.matrix_rank(image-image.mean(0),tol=1e-5)<2:
            return fail('degenerate_image_configuration')
        cad = self.cad
        pin,limit = cad['hinge_Y'],float(cad['jaw_max'])
        if rgbd is not None:
            rgb,depth,intr = rgbd
            crop,K = old.native_crop(intr)
            if not np.array_equal(k,K) or intr[3]!=far:
                raise ValueError('intrinsics mismatch')
            z = depth[crop]
            use = valid(z,far)&mask
            core = use&ndimage.binary_erosion(mask)
            if core.sum()<10:
                return fail('insufficient_interior_depth')
            z0 = float(np.median(z[core]))
            seeds = []
            for jaw in (0.,.65*limit):
                local = articulated(pts,s,pin,jaw)
                rt = pnp(local,image,k,z0)
                if rt is not None:
                    R,t = rt
                    seeds.append((np.mean(np.linalg.norm(project(local@R.T+t,k)-image,axis=1)),R,t,jaw))
            if not seeds:
                return fail('pnp_degenerate')
            _,R,t,j0 = min(seeds,key=lambda e:e[0])
            dr,dt,lo,hi = np.deg2rad(20),.005,0.,limit
            obs = z[use].astype(float)
        else:
            tcp,j0 = prior
            R = tcp[:3,:3]@cad['T_Y_tip'][:3,:3].T
            t = tcp[:3,3]-R@cad['tip_Y']
            dr,dt = np.deg2rad(5),.003
            lo,hi = max(0.,j0-np.deg2rad(3)),min(limit,j0+np.deg2rad(3))
            if hi<=lo:
                return fail('jaw_prior_outside_physical_limits')
        def transform(x):
            return Rotation.from_rotvec(x[:3]).as_matrix()@R,t+x[3:6]
        def residual(x):
            A,b = transform(x)
            pix = (project(articulated(pts,s,pin,x[6])@A.T+b,k)-image).ravel()
            if prior is not None:
                return np.r_[pix,x[3:6]/.002,x[:3]/np.deg2rad(3),(x[6]-j0)/np.deg2rad(2)]
            rz = self.mesh.render(A,b,x[6],k)[use]
            ok = np.isfinite(rz)
            diff = np.zeros_like(obs)
            diff[ok] = (rz[ok]-obs[ok])/.001
            return np.r_[pix,diff]
        ext = np.r_[[dr]*3,[dt]*3]
        fit = least_squares(residual,np.r_[np.zeros(6),np.clip(j0,lo,hi)],bounds=(np.r_[-ext,lo],np.r_[ext,hi]),
                            loss='soft_l1',method='trf',x_scale=[.05]*3+[.002]*3+[.1],max_nfev=80)
        if not fit.success:
            return fail('not_converged')
        rank = int(np.linalg.matrix_rank(fit.jac))
        if rank!=7:
            return fail('rank_deficient')
        A,b = transform(fit.x)
        jaw = float(fit.x[6])
        tcp = A@cad['tip_Y']+b
        pix = project(tcp[None],k)[0]
        if not np.isfinite(tcp).all() or not 0<tcp[2]<far or not ((pix>=0)&(pix<mask.shape[::-1])).all():
            return fail('tcp_bounds')
        rz = self.mesh.render(A,b,jaw,k)
        rendered = np.isfinite(rz)
        iou = float((mask&rendered).sum()/max(1,(mask|rendered).sum()))
        if rgbd is not None:
            tips = articulated(self.points[1:3],self.sides[1:3],pin,jaw)@A.T+b
            reason = gate(rgb,depth,intr,tcp,tips,mask,rz,rank=rank,iou=iou,surface_crop=crop)
            if reason!='ok':
                return fail(reason,iou=iou)
        elif iou<.5:
            return fail('silhouette_iou',iou=iou)
        return dict(accepted=True,reason='ok',tcp_m=tcp.tolist(),tcp_R=(A@cad['T_Y_tip'][:3,:3]).tolist(),
                    jaw_rad=jaw,iou=iou,rank=rank)
