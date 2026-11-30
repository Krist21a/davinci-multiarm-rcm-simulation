"""Sensor-only 7-DOF fit. Stereo has no FK path, monocular has no depth path."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from markerless_tool_pose_v3_2 import (Pose, ROT_CAP, SCALES, articulated, hits, iou, objective, old,
                                      planar_seeds, project, refine_seed, rotation_map, skew)
from raster_v3_1 import Jaws
from tcp_occlusion_gate_v1_3_1 import gate, valid


def prior_rows(x,j0):
    R,J = rotation_map(x[:3],True)
    w = Rotation.from_matrix(R).as_rotvec()
    W = skew(w)
    angle = np.linalg.norm(w)
    coeff = 1/12 if angle<1e-4 else (1-angle/(2*np.tan(angle/2)))/angle**2
    derivative = np.eye(7)
    derivative[:3,:3] = (np.eye(3)-.5*W+coeff*W@W)@J
    scales = np.r_[[np.deg2rad(2.02)]*3,[.001443]*3,np.deg2rad(1.155)]
    return np.r_[w,x[3:6],x[6]-j0]/scales,derivative/scales[:,None]


def map_objective(optical,sigma,j0):
    if not np.isfinite(sigma) or sigma<=0:
        raise ValueError('positive frozen pixel sigma required')
    def pair(x):
        r,J = optical(x)
        residual = r/sigma
        # Linear least squares on this transform is exactly soft_l1 for standardized
        # optical residuals, while the seven physical Gaussian priors stay quadratic.
        h = np.hypot(1.,residual)
        root = np.sqrt(2/(h+1))
        prior,P = prior_rows(x,j0)
        return np.r_[residual*root,prior],np.vstack((J*(root*(1+1/h)/2/sigma)[:,None],P))
    return pair


def fail(reason):
    return dict(accepted=False,reason=reason)


class Reader:
    def __init__(self,cad,features):
        self.cad,self.mesh = cad,Jaws(cad)
        self.points,self.sides = [],[]
        for item in features:
            key,idx = item['name'].split('_v')
            if key not in ('jaw_minus','jaw_plus'):
                raise ValueError('jaw geometry only')
            v = cad[key+'_V'][int(idx)]
            if not np.allclose(1000*(v+cad['hinge_Y']),item['xyz_closed_yaw_mm'],rtol=0,atol=1e-10):
                raise ValueError('CAD/feature mismatch')
            self.points.append(v)
            self.sides.append(1 if key=='jaw_plus' else -1)
        if len({i['name'] for i in features})!=32 or len(features)!=32:
            raise ValueError('32 distinct registered features required')
        self.points,self.sides = np.stack(self.points),np.array(self.sides)
        self.tips = np.stack([cad[k+'_V'][cad[k+'_V'][:,1].argmax()] for k in ('jaw_plus','jaw_minus')])

    def estimate(self,observation,k,far,*,rgbd=None,prior=None,sigma=None):
        if (rgbd is None)==(prior is None) or (sigma is not None)!=(prior is not None):
            raise ValueError('provide exactly one stream and sigma only for monocular')
        (visible,amodal),xy,seen = observation
        if seen.sum()<4 or not amodal.any():
            return fail('insufficient_visible_features')
        v,s,uv = self.points[seen],self.sides[seen],xy[seen]
        if not np.isfinite(uv).all() or np.linalg.matrix_rank(uv-uv.mean(0),tol=1e-5)<2:
            return fail('degenerate_image_configuration')
        pin,tip,limit = self.cad['hinge_Y'],self.cad['tip_Y'],float(self.cad['jaw_max'])
        if rgbd is not None:
            rgb,depth,intr = rgbd
            crop,K = old.native_crop(intr)
            if not np.array_equal(k,K) or intr[3]!=far:
                raise ValueError('intrinsics mismatch')
            z = depth[crop]
            use = valid(z,far)&visible
            if use.sum()<10:
                return fail('insufficient_visible_depth')
            z0 = float(np.median(z[use]))
            seeds = []
            for jaw in (0.,.35*limit,.70*limit):
                local = articulated(v,s,pin,jaw)
                for R,t in planar_seeds(local,uv,k,z0):
                    rt = refine_seed(local,uv,k,R,t)
                    if rt is None:
                        continue
                    A,b = rt
                    rz = self.mesh.render(A,b,jaw,k)
                    overlap = use&np.isfinite(rz)
                    if overlap.sum()>=10:
                        reproj = np.linalg.norm(project(local@A.T+b,k)-uv,axis=1).mean()
                        score = reproj/(k[0]/457.2)+2*(1-iou(amodal,rz))+np.median(abs(rz[overlap]-z[overlap]))/.0005
                        seeds.append((score,A,b,jaw,rz))
            if not seeds:
                return fail('pnp_no_supported_seed')
            _,R,t,j0,rz = min(seeds,key=lambda a:a[0])
            pose = Pose(R,R@tip+t,np.eye(3),pin,tip)
            extent,lo,hi = np.r_[[.7]*3,[.006]*3],0.,limit
        else:
            tcp,j0,basis = prior
            if not np.allclose(basis.T@basis,np.eye(3),atol=1e-6) or np.linalg.det(basis)<=0:
                raise ValueError('invalid extrinsic')
            R = tcp[:3,:3]@self.cad['T_Y_tip'][:3,:3].T
            pose = Pose(R,tcp[:3,3],basis,pin,tip,box=True)
            extent = np.r_[[ROT_CAP]*3,[.00255]*3]
            lo,hi = max(0.,j0-np.deg2rad(2.1)),min(limit,j0+np.deg2rad(2.1))
            if hi<=lo:
                return fail('jaw_prior_outside_physical_limits')
        eps = min(1e-3,.25*(hi-lo))
        x = np.r_[np.zeros(6),np.clip(j0,lo+eps,hi-eps)]
        for step in range(4 if rgbd is not None else 1):
            samples = None
            if rgbd is not None:
                A,b,_ = pose.transform(x)
                if step:
                    rz = self.mesh.render(A,b,x[6],k)
                # First correspondences belong to the rendered PnP seed, not the interior TRF start.
                samples = hits(self.mesh,A,b,x[6] if step else j0,k,rz,z,use&(z>=rz-.001))
                if samples is None:
                    return fail('icp_insufficient_or_unmatched_support')
            optical = objective(pose,v,s,uv,k,samples)
            paired = optical if rgbd is not None else map_objective(optical,sigma,j0)
            fit = least_squares(lambda q:paired(q)[0],x,jac=lambda q:paired(q)[1],method='trf',
                                bounds=(np.r_[-extent,lo],np.r_[extent,hi]),x_scale=SCALES,max_nfev=100,
                                loss='soft_l1' if rgbd is not None else 'linear')
            if not fit.success:
                return fail('not_converged')
            x = fit.x
        rank = int(np.linalg.matrix_rank(optical(x)[1]))
        if rank!=7:
            return fail('rank_deficient')
        A,b,tcp = pose.transform(x)
        pix = project(tcp[None],k)[0]
        if not np.isfinite(tcp).all() or not 0<tcp[2]<far or not ((pix>=0)&(pix<amodal.shape[::-1])).all():
            return fail('tcp_bounds')
        rz = self.mesh.render(A,b,x[6],k)
        score = iou(amodal,rz)
        if rgbd is not None:
            tips = articulated(self.tips,np.array([1,-1]),pin,x[6])@A.T+b
            reason = gate(rgb,depth,intr,tcp,tips,visible,amodal,rz,rank=rank,surface_crop=crop)
            if reason!='ok':
                return fail(reason)
        elif score<.5:
            return fail('silhouette_iou')
        return dict(accepted=True,reason='ok',tcp_m=tcp.tolist(),tcp_R=(A@self.cad['T_Y_tip'][:3,:3]).tolist(),
                    jaw_rad=float(x[6]),rank=rank,iou=score)
