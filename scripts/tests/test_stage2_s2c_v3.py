import ctypes
import hashlib
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/learn'))
sys.path.insert(0,str(ROOT/'scripts/vision'))

import s2c_fast_pose_reader_v3 as pose
import s2c_online_perception_v3 as worker
import s2c_optical_assets_v1 as assets
import s2c_markerless_view_v2 as view


FACTOR=.5
DLL=Path(r'F:\davinci_m5_learn\s2c_pose_kernels_v3.dll')


def deployment():
    return assets.load_deployment()


def make_mesh(cad):
    return SimpleNamespace(pin=cad['hinge_Y'],meshes=[
        (1,cad['jaw_plus_V'],np.ascontiguousarray(cad['jaw_plus_F'],dtype=np.int32)),
        (-1,cad['jaw_minus_V'],np.ascontiguousarray(cad['jaw_minus_F'],dtype=np.int32))])


def raster_fn(dep):
    lib=ctypes.CDLL(str(dep['assets']['raster']))
    fn=lib.draw_jaw
    arr=np.ctypeslib.ndpointer
    fn.argtypes=[arr(np.float64,ndim=2,flags='C_CONTIGUOUS'),arr(np.int32,ndim=2,flags='C_CONTIGUOUS'),
                 ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,
                 arr(np.float64,ndim=2,flags='C_CONTIGUOUS')]
    fn.restype=None
    return fn


def render(mesh,A,b,jaw,k,dep):
    out=np.full((512,512),np.inf)
    fn=raster_fn(dep)
    for side,v,f in mesh.meshes:
        sn,cs=np.sin(side*jaw/2),np.cos(side*jaw/2)
        rot=A@np.array([[cs,-sn,0.],[sn,cs,0.],[0.,0.,1.]])
        xyz=v@rot.T+(A@mesh.pin+b)
        q=np.divide(1.,xyz[:,2],out=np.zeros(len(v)),where=xyz[:,2]>1e-5)
        uvz=np.ascontiguousarray(np.column_stack((k[2:]-xyz[:,:2]*q[:,None]*k[:2],q)))
        fn(uvz,f,len(f),512,512,FACTOR,out)
    return out


def articulated_vertices(v,side,A,pin,jaw,b):
    sn,cs=np.sin(side*jaw/2),np.cos(side*jaw/2)
    rot=A@np.array([[cs,-sn,0.],[sn,cs,0.],[0.,0.,1.]])
    return v@rot.T+(A@pin+b),rot


def reference_hits(mesh,A,b,jaw,k,rz,z,use):
    ids0=np.flatnonzero(use&np.isfinite(rz))
    if len(ids0)<10:
        return None
    ids=ids0[np.linspace(0,len(ids0)-1,min(64,len(ids0)),dtype=int)]
    yy,xx=np.unravel_index(ids,rz.shape)
    n=len(ids)
    best=np.full(n,np.inf);side=np.zeros(n);geom=np.zeros(n);local=np.zeros((n,3))
    for s,v,f in mesh.meshes:
        xyz,rot=articulated_vertices(v,s,A,mesh.pin,jaw,b)
        q=np.divide(1.,xyz[:,2],out=np.zeros(len(v)),where=xyz[:,2]>1e-5)
        uv=k[2:]-xyz[:,:2]*q[:,None]*k[:2]
        uvq=np.column_stack((uv,q))
        for fi in range(len(f)):
            ia,ib,ic=f[fi]
            if not (uvq[ia,2]>0 and uvq[ib,2]>0 and uvq[ic,2]>0):
                continue
            a,bv,c=uvq[ia],uvq[ib],uvq[ic]
            bx,by=bv[0]-a[0],bv[1]-a[1]
            cx,cy=c[0]-a[0],c[1]-a[1]
            det=bx*cy-by*cx
            if abs(det)<=1e-9:
                continue
            qb,qc=bv[2]-a[2],c[2]-a[2]
            slope=max(abs((qb*cy-qc*by)/det),abs((qc*bx-qb*cx)/det))
            for j,(x,y) in enumerate(zip(xx,yy)):
                dx,dy=x-a[0],y-a[1]
                u=(dx*cy-dy*cx)/det
                vv=(bx*dy-by*dx)/det
                if u<0 or vv<0 or u+vv>1:
                    continue
                q0=a[2]+u*qb+vv*qc
                qobs=q0-FACTOR*slope
                if qobs<=0:
                    continue
                zz=1/qobs
                if zz<best[j]:
                    best[j]=zz;side[j]=s;geom[j]=1/q0
                    wa=(1-u-vv)*a[2]/q0;wb=u*bv[2]/q0;wc=vv*c[2]/q0
                    local[j]=wa*v[ia]+wb*v[ib]+wc*v[ic]
    if not np.allclose(best,rz[yy,xx],rtol=0,atol=1e-9):
        return None
    return local,side,z[yy,xx].astype(float)-(best-geom)


def cad_fixture():
    dep=deployment();cad=dep['cad'];mesh=make_mesh(cad)
    f=640/math.tan(math.radians(35));k=np.array([f,f,255.5,255.5],float)
    A=Rotation.from_rotvec([.08,-.05,.04]).as_matrix()
    b=np.array([0.,-.0065,.1]);jaw=.4
    rz=render(mesh,A,b,jaw,k,dep)
    return dep,cad,mesh,A,b,jaw,k,rz


def scipy_seed(local,image,k,R,t):
    local=np.asarray(local,float);centre=local.mean(0);tcp=R@centre+t
    def calc(x):
        RR=Rotation.from_rotvec(x[:3]).as_matrix()@R
        xyz=(local-centre)@RR.T+tcp+x[3:]
        uv=np.column_stack((k[2]-k[0]*xyz[:,0]/xyz[:,2],k[3]-k[1]*xyz[:,1]/xyz[:,2]))
        return (uv-image).ravel()
    ans=least_squares(calc,np.zeros(6),jac='2-point',method='trf',loss='soft_l1',f_scale=1.,
                      bounds=(np.r_[[-.65]*3,[-.006]*3],np.r_[[.65]*3,[.006]*3]),
                      x_scale=np.array([.04,.04,.04,.002,.002,.002]),max_nfev=55)
    RR=Rotation.from_rotvec(ans.x[:3]).as_matrix()@R
    return RR,tcp+ans.x[3:]-RR@centre,ans


def robust_cost(local,image,k,A,b):
    xyz=local@A.T+b
    uv=np.column_stack((k[2]-k[0]*xyz[:,0]/xyz[:,2],k[3]-k[1]*xyz[:,1]/xyz[:,2]))
    d=uv-image
    cost=np.sqrt(1+d*d)-1
    r=np.linalg.norm(d,axis=1)
    return float(np.sum(cost)),float(np.median(r)),float(np.max(r))


class NativeLibraryTests(unittest.TestCase):
    def test_dll_pin_path_and_kernel_metric_names(self):
        self.assertTrue(DLL.is_absolute())
        digest=hashlib.sha256(DLL.read_bytes()).hexdigest()
        self.assertEqual(digest,pose.DLL_SHA256)
        self.assertEqual(digest,worker.POSE_DLL_SHA256)
        self.assertEqual(pose.DLL,DLL)
        self.assertTrue(callable(pose.hits))
        self.assertTrue(callable(pose.refine_seed))
        self.assertEqual(list(pose.kernel_stats()),['hits_calls','refine_calls','hits_ms','refine_ms','hits_total_ms','refine_total_ms'])

    def test_hits_real_synthetic_cad_matches_reference_and_uses_both_jaws(self):
        dep,cad,mesh,A,b,jaw,k,rz=cad_fixture()
        use=np.isfinite(rz)
        got=pose.hits(mesh,A,b,jaw,k,rz,rz.astype(float),use)
        ref=reference_hits(mesh,A,b,jaw,k,rz,rz.astype(float),use)
        self.assertIsNotNone(got)
        self.assertIsNotNone(ref)
        local,side,obs=got;rlocal,rside,robs=ref
        self.assertGreater(np.isfinite(rz).sum(),1000)
        self.assertEqual(len(local),64)
        self.assertGreater(np.sum(side==1),0)
        self.assertGreater(np.sum(side==-1),0)
        np.testing.assert_array_equal(side,rside)
        self.assertLessEqual(np.abs(local-rlocal).max(),1e-12)
        self.assertLessEqual(np.abs(obs-robs).max(),1e-12)
        yy,xx=np.unravel_index(np.flatnonzero(use)[np.linspace(0,len(np.flatnonzero(use))-1,64,dtype=int)],rz.shape)
        self.assertGreater(np.abs(obs-rz[yy,xx]).max(),0.)

    def test_hit_pixel_count_order_and_refusals(self):
        rng=np.random.default_rng(4)
        use=rng.random((17,19))<.5
        use[:3,:]=False
        tri_v=np.array([[-1.,-1.,.1],[1.,-1.,.1],[-1.,1.,.1]])
        tri_f=np.array([[0,1,2]],dtype=np.int32)
        mesh=SimpleNamespace(pin=np.zeros(3),meshes=[(1,tri_v,tri_f)])
        k=np.array([100.,100.,8.5,8.5])
        rz=np.full((17,19),.1);z=rz.copy()
        captured={}
        original=pose._native_hits
        def spy(uvq,vertices,faces,nf,xx,yy,n,sign,factor,best,side,geom,local):
            captured['x']=xx.copy();captured['y']=yy.copy()
            best[:]=rz[yy,xx];side[:]=sign;geom[:]=best;local[:]=0.
        pose._native_hits=spy
        try:
            pose.hits(mesh,np.eye(3),np.zeros(3),0.,k,rz,z,use)
        finally:
            pose._native_hits=original
        ids0=np.flatnonzero(use)
        expected_ids=ids0[np.linspace(0,len(ids0)-1,min(64,len(ids0)),dtype=int)]
        ey,ex=np.unravel_index(expected_ids,use.shape)
        np.testing.assert_array_equal(captured['x'],ex)
        np.testing.assert_array_equal(captured['y'],ey)
        self.assertEqual(len(captured['x']),min(64,len(ids0)))
        sparse=np.zeros_like(use);sparse[5,5]=True;sparse[6,6]=True
        self.assertIsNone(pose.hits(mesh,np.eye(3),np.zeros(3),0.,k,rz,z,sparse))
        dep,cad,realmesh,A,b,jaw,kk,rrz=cad_fixture()
        fulluse=np.isfinite(rrz)
        self.assertIsNone(pose.hits(realmesh,A,b,jaw,kk,rrz+1e-6,rrz.astype(float),fulluse))

    def test_native_tie_keeps_smallest_face_then_first_jaw(self):
        arr=np.ctypeslib.ndpointer
        lib=ctypes.CDLL(str(DLL));fn=lib.hits_roi_c
        fp=arr(np.float64,flags='C_CONTIGUOUS');ii=arr(np.int32,flags='C_CONTIGUOUS')
        fn.argtypes=[fp,fp,ii,ctypes.c_int,ii,ii,ctypes.c_int,ctypes.c_int,ctypes.c_double,fp,fp,fp,fp]
        fn.restype=None
        uvq=np.array([[0.,0.,10.],[5.,0.,10.],[0.,5.,10.],[0.,0.,10.],[5.,0.,10.],[0.,5.,10.]])
        vertices=np.array([[0.,0.,0.],[0.,0.,0.],[0.,0.,0.],[1.,2.,3.],[1.,2.,3.],[1.,2.,3.]])
        faces=np.array([[0,1,2],[3,4,5]],dtype=np.int32)
        xx=np.array([1],dtype=np.int32);yy=np.array([1],dtype=np.int32)
        best=np.full(1,np.inf);side=np.zeros(1);geom=np.zeros(1);local=np.zeros((1,3))
        for sign in (1,-1):
            fn(np.ascontiguousarray(uvq),np.ascontiguousarray(vertices),np.ascontiguousarray(faces),2,
               xx,yy,1,sign,.5,best,side,geom,local)
        self.assertEqual(side[0],1)
        np.testing.assert_array_equal(local[0],np.zeros(3))

    def test_refine_matches_scipy_seed_with_rotation_noise_and_outlier(self):
        rng=np.random.default_rng(3)
        local=rng.normal(scale=.006,size=(14,3));local[:,2]*=.2
        k=np.array([900.,900.,255.5,255.5])
        Rtrue=Rotation.from_rotvec([.07,-.04,.03]).as_matrix()
        centre=local.mean(0);tcp=np.array([.01,-.008,.12]);btrue=tcp-Rtrue@centre
        xyz=local@Rtrue.T+btrue
        image=np.column_stack((k[2]-k[0]*xyz[:,0]/xyz[:,2],k[3]-k[1]*xyz[:,1]/xyz[:,2]))
        image[0]+=np.array([3.,-2.])
        image[1:]+=rng.normal(scale=.002,size=image[1:].shape)
        Rstart=Rotation.from_rotvec([.04,-.025,.01]).as_matrix()
        tstart=tcp+np.array([.002,-.001,.001])
        got=pose.refine_seed(local,image,k,Rstart,tstart)
        self.assertIsNotNone(got)
        A,b=got;As,bs,ans=scipy_seed(local,image,k,Rstart,tstart)
        self.assertTrue(ans.success)
        ccost,cmed,cmax=robust_cost(local,image,k,A,b)
        scost,smed,smax=robust_cost(local,image,k,As,bs)
        self.assertLessEqual(ccost,scost+1e-5)
        self.assertLess(np.abs(A-As).max(),2e-5)
        self.assertLess(np.abs(b-bs).max(),2e-7)
        self.assertGreater(np.abs(A-Rstart).max(),1e-4)
        self.assertLess(cmed,1.)
        self.assertGreater(cmax,cmed)

    def test_refine_inactive_active_bounds_and_fail_closed_refusals(self):
        rng=np.random.default_rng(8)
        local=rng.normal(scale=.005,size=(12,3));local[:,2]*=.15
        k=np.array([850.,850.,255.5,255.5])
        R=Rotation.from_rotvec([.03,-.02,.01]).as_matrix()
        centre=local.mean(0);tcp=np.array([.01,-.008,.12]);b=tcp-R@centre
        xyz=local@R.T+b
        image=np.column_stack((k[2]-k[0]*xyz[:,0]/xyz[:,2],k[3]-k[1]*xyz[:,1]/xyz[:,2]))
        exact=pose.refine_seed(local,image,k,R,b)
        self.assertIsNotNone(exact)
        A0,b0=exact
        self.assertLess(np.abs(A0-R).max(),2e-5)
        self.assertLess(np.abs(b0-b).max(),2e-7)
        far_t=tcp+np.array([.01,0.,0.])
        active=pose.refine_seed(local,image,k,R,far_t)
        self.assertIsNotNone(active)
        Aa,ba=active
        tcpa=Aa@centre+ba
        self.assertAlmostEqual(tcpa[0]-far_t[0],-.006,delta=1e-5)
        behind=pose.refine_seed(local,image,k,R,np.array([.01,-.008,-.2]))
        self.assertIsNone(behind)
        bad=np.array(image,copy=True);bad[0,0]=np.nan
        with self.assertRaises(ValueError):
            pose.refine_seed(local,bad,k,R,tcp)
        with self.assertRaises(ValueError):
            pose.refine_seed(local[:3],image[:3],k,R,tcp)
        with self.assertRaises(ValueError):
            pose.refine_seed(local,image[:-1],k,R,tcp)
        with self.assertRaises(ValueError):
            pose.refine_seed(np.zeros((37,3)),np.zeros((37,2)),k,R,tcp)

    def test_hit_validation_and_totals_include_early_returns(self):
        mesh=SimpleNamespace(pin=np.zeros(3),meshes=[(1,np.zeros((3,3)),np.array([[0,1,2]],dtype=np.int32))])
        k=np.array([100.,100.,8.5,8.5]);rz=np.full((8,8),.1);z=rz.copy();use=np.ones((8,8),dtype=bool)
        with self.assertRaises(ValueError):
            pose.hits(mesh,np.eye(3),np.zeros(3),0.,k,rz,z,use[:-1])
        badmesh=SimpleNamespace(pin=np.zeros(3),meshes=[(1,np.zeros((3,3)),np.array([[0,1,3]],dtype=np.int32))])
        with self.assertRaises(ValueError):
            pose.hits(badmesh,np.eye(3),np.zeros(3),0.,k,rz,z,use)
        stats=pose.kernel_stats()
        with pose.kernel_scope(stats):
            sparse=np.zeros((8,8),dtype=bool);sparse[1,1]=True
            self.assertIsNone(pose.hits(mesh,np.eye(3),np.zeros(3),0.,k,rz,z,sparse))
            with self.assertRaises(ValueError):
                pose.hits(mesh,np.eye(3),np.zeros(3),0.,k,rz,z,use[:-1])
            with self.assertRaises(ValueError):
                pose.refine_seed(np.zeros((3,3)),np.zeros((3,2)),k,np.eye(3),np.array([0.,0.,.1]))
        self.assertEqual(stats['hits_calls'],2)
        self.assertEqual(stats['refine_calls'],1)
        self.assertGreaterEqual(stats['hits_total_ms'],stats['hits_ms'])
        self.assertGreaterEqual(stats['refine_total_ms'],stats['refine_ms'])

    def test_install_boundary_allows_pinned_dll_and_denies_writes_and_holdouts(self):
        script=r'''
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/learn'))
import s2c_online_perception_v3 as v3
out={}
d=v3.install_boundary()
out['kernel']=str(v3.checked_pose_kernel())
try:
    open(out['kernel'],'ab').close();out['write']='allowed'
except PermissionError:out['write']='denied'
try:
    open(r'F:/davinci_m5_learn/H1_holdout.npz','rb').close();out['holdout']='allowed'
except PermissionError:out['holdout']='denied'
except FileNotFoundError:out['holdout']='not_denied'
print(json.dumps(out))
'''
        run=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,text=True,capture_output=True,timeout=30)
        self.assertEqual(run.returncode,0,run.stderr+run.stdout)
        ans=json.loads(run.stdout.strip().splitlines()[-1])
        self.assertEqual(ans['kernel'],str(DLL))
        self.assertEqual(ans['write'],'denied')
        self.assertEqual(ans['holdout'],'denied')


class SteeringTests(unittest.TestCase):
    def rig(self):
        return dict(transverse_x=[1.,0.,0.],transverse_y=[0.,1.,0.],axis_home=[0.,0.,1.],rcm_world=[0.,0.,-.08],
                    limits=dict(yaw_deg=4.5,pitch_deg=4.5))

    def test_actual_frozen_jacobian_clearance_and_legal_parallax(self):
        obs=dict(center=[640.,480.],bounds=[[630.,470.],[650.,490.]],bank_bounds=[[620.,460.],[660.,500.]],
                 depth=.1,objects=[[[652.,477.],[656.,481.],.02]],shape=[1280,960],
                 tool_uv=[[630.,470.],[650.,470.],[630.,490.],[650.,490.]])
        q=np.array([1.25,1.5,.08])
        self.assertEqual(view.clearance(obs,None),-2.)
        request,out=view.steer(obs,None,np.array([640.,480.]),q,np.eye(3),np.zeros(3),1100.,self.rig())
        self.assertEqual(request['mode'],'parallax')
        self.assertEqual(request['clearance_px'],-2.)
        step=np.asarray(request['delta_deg'])
        self.assertGreater(np.linalg.norm(step),0.)
        self.assertLessEqual(np.linalg.norm(step),1.25+1e-9)
        actual=q[:2]+step
        self.assertTrue(np.all(np.abs(actual-view.ENVELOPE_MID_DEG)<=view.ENVELOPE_HALF_DEG+1e-9))
        self.assertEqual(out.shape,(4,2))


if '.venv-learn' in Path(sys.executable).parts:
    class LearningIntegrationTests(unittest.TestCase):
        def test_reader_final_gates_worker_joint_stream_and_response_kernel_metrics(self):
            script=r'''
import json,math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()/'scripts/learn'))
import s2c_online_perception_v3 as v3
w=v3.OpticalWorker()
dep=w.deployment;optics=w.optics
import s2c_fast_pose_reader_v2 as fv2
import s2c_fast_pose_reader_v3 as fv3
fast=optics.fast
reader=w.reader
assert isinstance(reader,fv3.Reader)
assert issubclass(fv3.Reader,fv2.Reader)
assert reader._estimate.__globals__['hits'] is fv3.hits
assert reader._estimate.__globals__['refine_seed'] is fv3.refine_seed
assert reader._estimate.__globals__['least_squares'] is fast.least_squares
f=640/math.tan(math.radians(35));k=np.array([f,f,255.5,255.5],np.float32);intr=np.array([1280.,960.,f,5.])
A=np.eye(3);jaw=.4;b=np.array([0.,-.0065,.1])
local=fast.articulated(reader.points,reader.sides,dep['cad']['hinge_Y'],jaw);xyz=local@A.T+b
uv=fast.project(xyz,k);rz=reader.mesh.render(A,b,jaw,k)
visible=amodal=np.isfinite(rz);mask=np.stack((visible,amodal));seen=(np.isfinite(uv).all(1)&(uv>=0).all(1)&(uv<512).all(1));obs=(mask,uv,seen)
original=fast.hits(reader.mesh,A,b,jaw,k,rz,rz,visible)
native=fv3.hits(reader.mesh,A,b,jaw,k,rz,rz,visible)
assert original is not None and native is not None
assert all(np.max(np.abs(a-b))<=1e-12 for a,b in zip(original,native,strict=True))
from scipy.spatial.transform import Rotation
Rtrue=Rotation.from_rotvec([.03,-.02,.015]).as_matrix();centre=local.mean(0);tcptrue=np.array([.005,-.004,.105]);btrue=tcptrue-Rtrue@centre
xyztrue=local@Rtrue.T+btrue;image=fast.project(xyztrue,k)
Rstart=Rotation.from_rotvec([.012,-.008,.006]).as_matrix();tstart=tcptrue+np.array([.0015,-.001,.0008])
frozen_seed=fast.refine_seed(local,image,k,Rstart,tstart)
native_seed=fv3.refine_seed(local,image,k,Rstart,tstart)
assert frozen_seed is not None and native_seed is not None
seed_dA=float(np.max(np.abs(native_seed[0]-frozen_seed[0])));seed_db=float(np.max(np.abs(native_seed[1]-frozen_seed[1])))
assert seed_dA<2e-5 and seed_db<2e-7
rgb=np.zeros((960,1280,3),np.uint8);depth=np.full((960,1280),.2,np.float32)
zcrop=depth[224:736,384:896].copy();zcrop[visible]=rz[visible].astype(np.float32);depth[224:736,384:896]=zcrop
scope_stats=fv3.kernel_stats()
with fv3.kernel_scope(scope_stats):
    accepted=reader.estimate_roi(obs,k,5.,(208,208),128,rgbd=(rgb,depth,intr))
reader2=fv2.Reader(dep['cad'],dep['features'],512)
accepted2=reader2.estimate_roi(obs,k,5.,(208,208),128,rgbd=(rgb,depth,intr))
blank=np.full((960,1280),.2,np.float32)
refusal=reader.estimate_roi(obs,k,5.,(208,208),128,rgbd=(rgb,blank,intr))
import torch
x=torch.zeros((1,4,512,512),device='cuda',dtype=torch.float32).permute(0,2,3,1).reshape(4,512,512)
# _joint_work expects channels-last and performs the single GPU upload itself.
x=np.zeros((4,512,512),dtype=np.float32)
slit_runtime={}
orig_slit_forward=w.slit.forward
def checked_slit_forward(ref,cur,kk):
    slit_runtime.update(dtypes=[str(ref.dtype),str(cur.dtype),str(kk.dtype)],autocast=bool(torch.is_autocast_enabled()),
                        tf32=bool(torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32))
    return orig_slit_forward(ref,cur,kk)
w.slit.forward=checked_slit_forward
orig_event=torch.cuda.Event
counts={'record':0,'sync':0}
class E:
    def record(self,stream=None):counts['record']+=1
    def synchronize(self):counts['sync']+=1
    def elapsed_time(self,other):return .01
torch.cuda.Event=lambda **kw:E()
try:
    joint=w._joint_work(x,k,None)
finally:
    torch.cuda.Event=orig_event
    w.slit.forward=orig_slit_forward
w.refs['WORK']={'tick':0,'value':{'token':None}}
obj=dict(state='WORK',reference=False,epoch=0,tick=1,K=[1280.,960.,1280/2/math.tan(math.radians(35)),10.],R=np.eye(3).tolist(),t=[0.,0.,0.],prior_mm=None)
rgbfull=np.zeros((960,1280,3),np.uint8);zfull=np.zeros((960,1280),np.float32)
ans=w.observe_work(obj,rgbfull,zfull,0.)
keys=list(ans['kernel_ms'])
warm=dict(refs=(w.refs['HOLD']=={} and w.refs['READ'] is None),pending=w.pending is None,kernel=fast.kernel is optics.raster.kernel)
out=dict(accepted=accepted['accepted'],reason=accepted['reason'],fallback=accepted['roi_fallback'],rank=accepted['rank'],scope_stats=scope_stats,
         tcpdiff=float(np.max(np.abs(np.array(accepted['tcp_m'])-np.array(accepted2['tcp_m'])))),
         refusal=refusal['accepted'],refusal_reason=refusal['reason'],counts=counts,joint_len=len(joint),slit_runtime=slit_runtime,
         seed_dA=seed_dA,seed_db=seed_db,
         joint_ms=(joint[3],joint[4]),kernel_keys=keys,kernel_values=ans['kernel_ms'],warm=warm,
         action=ans['action'],cuda_detail=list(ans['cuda_detail_ms']))
print(json.dumps(out,sort_keys=True))
assert accepted['accepted'] and accepted['reason']=='ok' and not accepted['roi_fallback'] and accepted['rank']==7
assert accepted2['accepted']
assert out['tcpdiff']<2e-5
assert not refusal['accepted'] and refusal['reason']=='silhouette_iou'
assert counts=={'record':3,'sync':1} and len(joint)==5
assert keys==['hits_calls','refine_calls','hits_ms','refine_ms','hits_total_ms','refine_total_ms']
assert scope_stats['hits_calls']==4 and scope_stats['refine_calls']==6
assert scope_stats['hits_total_ms']>=scope_stats['hits_ms'] and scope_stats['refine_total_ms']>=scope_stats['refine_ms']
assert slit_runtime['dtypes']==['torch.float32','torch.float32','torch.float32'] and not slit_runtime['autocast'] and not slit_runtime['tf32']
assert all(type(ans['kernel_ms'][v]) in (int,float) for v in keys)
assert list(ans['cuda_detail_ms'])==['detector','slit']
assert warm['pending'] and warm['kernel']
w.close()
'''
            run=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,text=True,capture_output=True,timeout=240)
            self.assertEqual(run.returncode,0,run.stderr+run.stdout)
            self.assertEqual(run.stderr,'')
            out=json.loads(run.stdout.strip().splitlines()[-1])
            self.assertTrue(out['accepted'])
            self.assertFalse(out['refusal'])
            self.assertEqual(out['counts'],{'record':3,'sync':1})
            self.assertEqual(out['kernel_keys'],['hits_calls','refine_calls','hits_ms','refine_ms','hits_total_ms','refine_total_ms'])
            self.assertGreaterEqual(out['scope_stats']['hits_total_ms'],out['scope_stats']['hits_ms'])
            self.assertGreaterEqual(out['scope_stats']['refine_total_ms'],out['scope_stats']['refine_ms'])

        def test_read_source_remains_fp32_and_work_has_single_synchronize(self):
            import inspect
            import s2c_online_perception_v1 as v1
            import s2c_online_perception_v3 as v3
            read_src=inspect.getsource(v1.OpticalWorker._slit_forward)
            ctor_src=inspect.getsource(v1.OpticalWorker.__init__)
            joint_src=inspect.getsource(v3.OpticalWorker._joint_work)
            self.assertIn('strict_slit_math()',ctor_src)
            self.assertNotIn('torch.autocast',read_src)
            self.assertNotIn('torch.bfloat16',read_src)
            self.assertIn('torch.cuda.current_stream',joint_src)
            self.assertEqual(joint_src.count('.synchronize()'),1)
            self.assertIn('torch.bfloat16',joint_src)
            self.assertIn("torch.autocast('cuda',enabled=False)",joint_src)


if __name__=='__main__':
    unittest.main()
