"""Frozen-detector jaw pose: optical fixed-correspondence ICP or a TCP-centred backlash box."""
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from markerless_tool_pose_v3_1 import Reader as JawGeometry
from markerless_tool_reader_v2 import articulated, old, project
from raster_v3_1 import FACTOR
from stage1_errata_v1_2 import local_peaks
from tcp_occlusion_gate_v1_2 import gate, valid

ROT_CAP = np.deg2rad(3.6)
SCALES = np.array([.04]*3+[.002]*3+[.1])


def skew(v):
    v = np.asarray(v)
    a,b,c = v.T
    z = 0*a
    return np.stack((z,-c,b,c,z,-a,-b,a,z),axis=-1).reshape(v.shape[:-1]+(3,3))


def rotation_map(x,box):
    """Smooth cube-to-ball map: an angle limit is not three independent angle limits."""
    w = x
    derivative = np.eye(3)
    if box:
        u = x/ROT_CAP
        v,h = np.roll(u,-1),np.roll(u,-2)
        t = np.sqrt(1-(v*v+h*h)/2+v*v*h*h/3)
        w = x*t
        i = np.arange(3)
        derivative[i,i] = t
        derivative[i,(i+1)%3] = u*v*(-1+2*h*h/3)/(2*t)
        derivative[i,(i+2)%3] = u*h*(-1+2*v*v/3)/(2*t)
    theta = np.linalg.norm(w)
    W = skew(w)
    a,b = ((.5-theta**2/24,1/6-theta**2/120) if theta<1e-4 else
           ((1-np.cos(theta))/theta**2,(theta-np.sin(theta))/theta**3))
    return Rotation.from_rotvec(w).as_matrix(),(np.eye(3)+a*W+b*(W@W))@derivative


class Pose:
    def __init__(self,base,tcp,basis,pin,tip,box=False):
        self.base,self.tcp,self.basis,self.pin,self.tip = base,tcp,basis,pin,tip
        self.box = box

    def transform(self,x):
        dR,_ = rotation_map(x[:3],self.box)
        A = dR@self.base
        tcp = self.tcp+self.basis@x[3:6]
        return A,tcp-A@self.tip,tcp

    def points(self,x,v,side):
        dR,J = rotation_map(x[:3],self.box)
        A = dR@self.base
        a = articulated(v,side,self.pin,x[6])
        rel = (a-self.tip)@A.T
        xyz = rel+self.tcp+self.basis@x[3:6]
        da = a-(side!=0)[:,None]*self.pin
        da = np.column_stack((-da[:,1],da[:,0],da[:,2]*0))*side[:,None]/2
        jac = np.empty((len(v),3,7))
        jac[:,:,:3] = -skew(rel)@J
        jac[:,:,3:6] = self.basis
        jac[:,:,6] = da@A.T
        return xyz,jac


def pixels(xyz,jac,k):
    if np.any(xyz[:,2]<=1e-6):
        raise ValueError('nonpositive_camera_z')
    uv = xyz[:,:2]/xyz[:,2,None]
    dp = -k[:2,None]/xyz[:,2,None,None]*(jac[:,:2,:]-uv[:,:,None]*jac[:,2:3,:])
    return k[2:]-k[:2]*uv,dp.reshape(-1,7)


def planar_seeds(local,image,k,z0):
    """Recover both possible camera-depth rows of the weak-perspective plane basis."""
    X = local-local.mean(0)
    _,s,V = np.linalg.svd(X,full_matrices=False)
    if len(s)<2 or s[1]<1e-7:
        return []
    plane = V[:2].T
    B = np.column_stack((plane,np.cross(*plane.T)))
    rays = (k[2:]-image)/k[:2]
    L = np.linalg.lstsq(X@plane,(rays-rays.mean(0))*z0,rcond=None)[0].T
    U,d,Vt = np.linalg.svd(L)
    if d[0]<1e-8:
        return []
    ratio = min(1.,d[1]/d[0])
    upper = (U*[1.,ratio])@Vt
    zr = np.sqrt(max(0.,1-ratio**2))*Vt[1]
    out = []
    for sign in (1.,-1.):
        ax = np.vstack((upper,sign*zr))
        R = np.column_stack((ax,np.cross(*ax.T)))@B.T
        out.append((R,np.r_[rays.mean(0)*z0,z0]-R@local.mean(0)))
    return out


def refine_seed(local,image,k,R,t):
    centre = local.mean(0)
    pose = Pose(R,R@centre+t,np.eye(3),np.zeros(3),centre)
    s = np.zeros(len(local))
    def evaluate(y):
        uv,J = pixels(*pose.points(np.r_[y,0.],local,s),k)
        return (uv-image).ravel(),J[:,:6]
    bounds = np.r_[[.65]*3,[.006]*3]
    fit = least_squares(lambda y:evaluate(y)[0],np.zeros(6),jac=lambda y:evaluate(y)[1],
                        bounds=(-bounds,bounds),method='trf',loss='soft_l1',x_scale=SCALES[:6],max_nfev=55)
    if fit.success:
        A,b,_ = pose.transform(np.r_[fit.x,0.])
        return A,b


def iou(mask,render):
    sil = np.isfinite(render)
    return float((mask&sil).sum()/max(1,(mask|sil).sum()))


def hits(mesh,A,b,jaw,k,rz,z,use):
    """Recover perspective-correct material coordinates for sampled z-buffer winners."""
    ids = np.flatnonzero(use&np.isfinite(rz))
    if len(ids)<10:
        return None
    ids = ids[np.linspace(0,len(ids)-1,min(64,len(ids)),dtype=int)]
    y,x = np.unravel_index(ids,rz.shape)
    xy = np.column_stack((x,y))
    best = np.full(len(x),np.inf)
    local,side,geom_z = np.zeros((len(x),3)),np.zeros(len(x)),np.zeros(len(x))
    for s,v,f in mesh.meshes:
        sn,cs = np.sin(s*jaw/2),np.cos(s*jaw/2)
        rot = A@np.array([[cs,-sn,0],[sn,cs,0],[0,0,1.]])
        xyz = v@rot.T+(A@mesh.pin+b)
        q = np.divide(1.,xyz[:,2],out=np.zeros(len(v)),where=xyz[:,2]>1e-5)
        uv = (k[2:]-xyz[:,:2]*q[:,None]*k[:2])[f]
        lo,hi = uv.min(1),uv.max(1)
        pi,fi = np.nonzero((x[:,None]>=lo[:,0])&(x[:,None]<=hi[:,0])&(y[:,None]>=lo[:,1])&
                           (y[:,None]<=hi[:,1])&(q[f].min(1)>0))
        tri = uv[fi]
        u,w = tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
        dx,dy = (xy[pi]-tri[:,0]).T
        det = u[:,0]*w[:,1]-u[:,1]*w[:,0]
        safe = np.where(abs(det)>1e-9,det,1.)
        h,j = (dx*w[:,1]-dy*w[:,0])/safe,(u[:,0]*dy-u[:,1]*dx)/safe
        inside = (abs(det)>1e-9)&(h>=0)&(j>=0)&(h+j<=1)
        fi,pi,h,j,safe,u,w = (a[inside] for a in (fi,pi,h,j,safe,u,w))
        qs = q[f[fi]]
        qb,qc = qs[:,1]-qs[:,0],qs[:,2]-qs[:,0]
        slope = np.maximum(abs((qb*w[:,1]-qc*u[:,1])/safe),abs((qc*u[:,0]-qb*w[:,0])/safe))
        q0 = qs[:,0]+h*qb+j*qc
        qobs = q0-FACTOR*slope
        zz = np.divide(1.,qobs,out=np.full_like(qobs,np.inf),where=qobs>0)
        order = np.lexsort((fi,zz,pi))
        win = order[np.unique(pi[order],return_index=True)[1]]
        win = win[zz[win]<best[pi[win]]]
        which = pi[win]
        bary = np.column_stack((1-h[win]-j[win],h[win],j[win]))*qs[win]/q0[win,None]
        local[which] = (bary[:,:,None]*v[f[fi[win]]]).sum(1)
        best[which],side[which],geom_z[which] = zz[win],s,1/q0[win]
    if not np.allclose(best,rz[y,x],atol=1e-9,rtol=0):
        return None
    # A fragment's biased depth is not a point on the CAD triangle. Freeze the
    # per-hit polygon offset for this outer iteration, not a displaced local point.
    observed = z[y,x].astype(float)-(best-geom_z)
    return local,side,observed


def objective(pose,v,side,uv,k,samples=None,weak_z=False):
    n = len(v)
    if samples is not None:
        local,sign,obs = samples
        v,side = np.vstack((v,local)),np.r_[side,sign]
        denom = .0005*np.sqrt(len(obs)/max(1,n))
    def pair(x):
        xyz,J = pose.points(x,v,side)
        image,P = pixels(xyz[:n],J[:n],k)
        r = (image-uv).ravel()
        if samples is not None:
            return np.r_[r,(xyz[n:,2]-obs)/denom],np.vstack((P,J[n:,2]/denom))
        if weak_z:
            row = np.r_[np.zeros(3),pose.basis[2]/.005,0.]
            return np.r_[r,row@x],np.vstack((P,row))
        return r,P
    return pair


class Reader(JawGeometry):
    def estimate(self,output,k,far,*,rgbd=None,prior=None,flat_box=False):
        if (rgbd is None)==(prior is None) or (flat_box and prior is None):
            raise ValueError('exactly one permitted stream required')
        seg,heat,vis = [a[0].detach().float() for a in output]
        seen = ((heat.flatten(1).amax(1)>0)&(vis>0)).cpu().numpy()
        mask = seg.cpu().numpy()>0
        def fail(reason):
            return dict(accepted=False,reason=reason)
        if seen.sum()<4 or not mask.any():
            return fail('insufficient_visible_features')
        image = local_peaks(heat)[seen]
        if np.linalg.matrix_rank(image-image.mean(0),tol=1e-5)<2:
            return fail('degenerate_image_configuration')
        v,s = self.points[seen],self.sides[seen]
        pin,tip,limit = self.cad['hinge_Y'],self.cad['tip_Y'],float(self.cad['jaw_max'])
        meta = {}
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
            for j0 in (0.,.35*limit,.70*limit):
                local = articulated(v,s,pin,j0)
                for branch,(R,t) in enumerate(planar_seeds(local,image,k,z0)):
                    rt = refine_seed(local,image,k,R,t)
                    if rt is None:
                        continue
                    A,b = rt
                    rz = self.mesh.render(A,b,j0,k)
                    overlap = use&np.isfinite(rz)
                    if overlap.sum()<10:
                        continue
                    reproj = np.linalg.norm(project(local@A.T+b,k)-image,axis=1).mean()
                    score = reproj/(k[0]/457.2)+2*(1-iou(mask,rz))+np.median(abs(rz[overlap]-z[overlap]))/.0005
                    seeds.append((score,A,b,j0,branch,rz))
            if not seeds:
                return fail('pnp_no_supported_seed')
            _,R,t,j0,branch,rz = min(seeds,key=lambda c:c[0])
            meta = dict(supported_seeds=len(seeds),seed_branch=branch)
            pose = Pose(R,R@tip+t,np.eye(3),pin,tip)
            extent,lo,hi = np.r_[[.7]*3,[.006]*3],0.,limit
        else:
            prior_tcp,j0,world_to_camera = prior
            basis = np.asarray(world_to_camera)
            if not np.allclose(basis.T@basis,np.eye(3),atol=1e-6) or np.linalg.det(basis)<=0:
                raise ValueError('invalid sensor extrinsic')
            R = prior_tcp[:3,:3]@self.cad['T_Y_tip'][:3,:3].T
            pose = Pose(R,prior_tcp[:3,3],basis,pin,tip,box=True)
            extent = np.r_[[ROT_CAP]*3,[.00255]*3]
            lo,hi = max(0.,j0-np.deg2rad(2.1)),min(limit,j0+np.deg2rad(2.1))
            if hi<=lo:
                return fail('jaw_prior_outside_physical_limits')
        x = np.r_[np.zeros(6),np.clip(j0,lo,hi)]
        steps = 4 if rgbd is not None else 1
        for step in range(steps):
            samples = None
            if rgbd is not None:
                A,b,_ = pose.transform(x)
                if step:
                    rz = self.mesh.render(A,b,x[6],k)
                samples = hits(self.mesh,A,b,x[6],k,rz,z,use)
                if samples is None:
                    return fail('icp_insufficient_or_unmatched_support')
            fun = objective(pose,v,s,image,k,samples,weak_z=(prior is not None and not flat_box))
            fit = least_squares(lambda a:fun(a)[0],x,jac=lambda a:fun(a)[1],bounds=(np.r_[-extent,lo],np.r_[extent,hi]),
                                method='trf',loss='soft_l1',x_scale=SCALES,max_nfev=100)
            if not fit.success:
                return fail('not_converged')
            x = fit.x
        rank = int(np.linalg.matrix_rank(fit.jac))
        if rank!=7:
            return fail('rank_deficient')
        A,b,tcp = pose.transform(x)
        jaw = float(x[6])
        pix = project(tcp[None],k)[0]
        if not np.isfinite(tcp).all() or not 0<tcp[2]<far or not ((pix>=0)&(pix<mask.shape[::-1])).all():
            return fail('tcp_bounds')
        rz = self.mesh.render(A,b,jaw,k)
        overlap_iou = iou(mask,rz)
        if rgbd is not None:
            tips = articulated(self.points[1:3],self.sides[1:3],pin,jaw)@A.T+b
            reason = gate(rgb,depth,intr,tcp,tips,mask,rz,rank=rank,iou=overlap_iou,surface_crop=crop)
            if reason!='ok':
                return fail(reason)
        elif overlap_iou<.50:
            return fail('silhouette_iou')
        return dict(accepted=True,reason='ok',tcp_m=tcp.tolist(),tcp_R=(A@self.cad['T_Y_tip'][:3,:3]).tolist(),
                    jaw_rad=jaw,rank=rank,iou=overlap_iou,**meta)
