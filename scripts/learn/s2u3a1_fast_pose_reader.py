import numpy as np
from scipy.optimize import least_squares
from markerless_tool_pose_v3_2 import (Pose, ROT_CAP, SCALES, articulated, hits, iou, objective, planar_seeds, project, pixels)
from markerless_tool_pose_v4_2 import map_objective,fail
from raster_v3_1 import kernel,FACTOR
from s2u3a_detector_world_b import Reader as FrozenReader,native_crop
from tcp_occlusion_gate_v1_3_1 import gate,valid

class OutsideROI(Exception): pass

def callbacks(pair):
    last=val=None
    def get(x):
        nonlocal last,val
        if last is None or not np.array_equal(last,x): last=x.copy();val=pair(x)
        return val
    # TRF mutates Jacobian/residual arrays for robust loss; never give it the cache storage.
    return lambda x:get(x)[0].copy(),lambda x:get(x)[1].copy()

def refine_seed(local,image,k,R,t):
    centre=local.mean(0);pose=Pose(R,R@centre+t,np.eye(3),np.zeros(3),centre);sign=np.zeros(len(local))
    def pair(y):
        uv,J=pixels(*pose.points(np.r_[y,0.],local,sign),k)
        return (uv-image).ravel(),J[:,:6]
    fun,jac=callbacks(pair);bounds=np.r_[[.65]*3,[.006]*3]
    fit=least_squares(fun,np.zeros(6),jac=jac,bounds=(-bounds,bounds),method='trf',loss='soft_l1',x_scale=SCALES[:6],max_nfev=55)
    if fit.success:
        A,b,_=pose.transform(np.r_[fit.x,0.]);return A,b

def roi_window(origin,tile,size):
    x,y=map(int,origin)
    if not (tile in (96,128) and size in (384,512) and 0<=x<=size-tile and 0<=y<=size-tile):raise ValueError('tile origin/size')
    return max(0,x-16),max(0,y-16),min(size,x+tile+16),min(size,y+tile+16)

def render_roi(mesh,R,t,theta,k,roi,size):
    x,y,r,b=roi;out=np.full((b-y,r-x),np.inf)
    for side,v,f in mesh.meshes:
        sn,cs=np.sin(side*theta/2),np.cos(side*theta/2)
        xyz=v@(R@np.array([[cs,-sn,0],[sn,cs,0],[0,0,1.]])).T+(R@mesh.pin+t)
        q=np.divide(1.,xyz[:,2],out=np.zeros(len(v)),where=xyz[:,2]>1.e-5)
        uv=k[2:]-xyz[:,:2]*q[:,None]*k[:2]
        if ((x>0 and uv[:,0].min()<x) or (y>0 and uv[:,1].min()<y) or (r<size and uv[:,0].max()>r-1) or (b<size and uv[:,1].max()>b-1)):raise OutsideROI()
        kernel()(np.ascontiguousarray(np.column_stack((uv-[x,y],q))),f,len(f),r-x,b-y,FACTOR,out)
    return out

class Reader(FrozenReader):
    def estimate_roi(self,observation,k,far,origin,tile,*,rgbd=None,prior=None,sigma=None):
        size=observation[0].shape[-1];roi=roi_window(origin,tile,size);fallback=False
        try: ans=self._estimate(observation,k,far,roi,rgbd=rgbd,prior=prior,sigma=sigma)
        except OutsideROI:
            fallback=True;ans=super().estimate(observation,k,far,rgbd=rgbd,prior=prior,sigma=sigma)
        return dict(ans,roi_fallback=fallback)

    def _estimate(self,observation,k,far,roi,*,rgbd=None,prior=None,sigma=None):
        if (rgbd is None)==(prior is None) or (sigma is not None)!=(prior is not None):
            raise ValueError('provide exactly one stream and sigma only for monocular')
        (visible,amodal),xy,seen = observation
        size=amodal.shape[0];x0,y0,x1,y1=roi;sl=np.s_[y0:y1,x0:x1];visible,amodal=visible[sl],amodal[sl];kr=k.copy();kr[2:]-=[x0,y0]
        render=lambda A,b,j:render_roi(self.mesh,A,b,j,k,roi,size)
        if seen.sum()<4 or not amodal.any():
            return fail('insufficient_visible_features')
        v,s,uv = self.points[seen],self.sides[seen],xy[seen]
        if not np.isfinite(uv).all() or np.linalg.matrix_rank(uv-uv.mean(0),tol=1e-5)<2:
            return fail('degenerate_image_configuration')
        pin,tip,limit = self.cad['hinge_Y'],self.cad['tip_Y'],float(self.cad['jaw_max'])
        if rgbd is not None:
            rgb,depth,intr = rgbd
            crop,K = native_crop(intr)
            if not np.array_equal(k,K) or intr[3]!=far:
                raise ValueError('intrinsics mismatch')
            z = depth[crop][sl]
            crop=np.s_[crop[0].start+y0:crop[0].start+y1,crop[1].start+x0:crop[1].start+x1]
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
                    rz = render(A,b,jaw)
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
                    rz = render(A,b,x[6])
                # First correspondences belong to the rendered PnP seed, not the interior TRF start.
                samples = hits(self.mesh,A,b,x[6] if step else j0,kr,rz,z,use&(z>=rz-.001))
                if samples is None:
                    return fail('icp_insufficient_or_unmatched_support')
            optical = objective(pose,v,s,uv,k,samples)
            paired = optical if rgbd is not None else map_objective(optical,sigma,j0)
            fun,jac=callbacks(paired)
            fit=least_squares(fun,x,jac=jac,method='trf',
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
        if not np.isfinite(tcp).all() or not 0<tcp[2]<far or not ((pix>=0)&(pix<size)).all():
            return fail('tcp_bounds')
        rz = render(A,b,x[6])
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
