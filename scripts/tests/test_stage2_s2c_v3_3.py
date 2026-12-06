import ctypes
import hashlib
import inspect
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/learn'))
sys.path.insert(0,str(ROOT/'scripts/vision'))

import s2c_fast_pose_reader_v3_3 as pose
import s2c_online_perception_v1 as worker_v1
import s2c_online_perception_v3_3 as worker
import s2c_optical_assets_v1 as assets


FACTOR=.5
DLL=Path(r'F:\davinci_m5_learn\s2c_pose_kernels_v3_3.dll')
DLL_SHA256='9d0bc3a2f6bfe014e5b5f77b69bbad49172605385af08aa1348d0a351a1accd0'
OLD_DLL_SHA256='c18f29a57c6c9cfdd908b4e107ddfd769fe81b25920ff3d625e0384c898d2919'
METRIC_KEYS=['hits_calls','refine_calls','hits_ms','refine_ms','hits_total_ms','refine_total_ms','refine_fallback_calls']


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


def cad_fixture():
    dep=deployment();cad=dep['cad'];mesh=make_mesh(cad)
    f=640/math.tan(math.radians(35));k=np.array([f,f,255.5,255.5],float)
    A=np.eye(3);b=np.array([0.,-.0065,.1]);jaw=.4
    rz=render(mesh,A,b,jaw,k,dep)
    return dep,cad,mesh,A,b,jaw,k,rz


def valid_refine_inputs():
    rng=np.random.default_rng(4)
    local=rng.normal(scale=.004,size=(8,3))
    local[:,2]*=.2
    k=np.array([800.,800.,255.5,255.5])
    R=np.eye(3)
    centre=local.mean(0)
    centre_cam=np.array([.01,-.005,.12])
    t=centre_cam-R@centre
    xyz=local@R.T+t
    image=np.column_stack((k[2]-k[0]*xyz[:,0]/xyz[:,2],k[3]-k[1]*xyz[:,1]/xyz[:,2]))
    return local,image,k,R,t


def symmetric_seed_fixture(far=False,interior=False):
    rng=np.random.default_rng(0)
    half=rng.normal(size=(6,3))*np.array([.005,.004,.0025])
    half[:,0]+=np.sign(half[:,0])*.002
    half[:,1]+=np.sign(half[:,1])*.0015
    half[:,2]+=np.sign(half[:,2])*.001
    local=np.vstack((half,-half))
    local+=np.array([.002,-.001,.0005])
    centre=local.mean(0)
    k=np.array([5000.,5000.,255.5,255.5])
    Rtrue=np.eye(3)
    centre_cam=np.array([.01,-.008,.5])
    ttrue=centre_cam-Rtrue@centre
    xyz=local@Rtrue.T+ttrue
    image=np.column_stack((k[2]-k[0]*xyz[:,0]/xyz[:,2],k[3]-k[1]*xyz[:,1]/xyz[:,2]))
    if interior:
        Rstart=Rotation.from_rotvec([.006,-.004,.003]).as_matrix()
        tstart=ttrue+np.array([.002,-.001,.0005])
    elif far:
        Rstart=Rtrue.copy()
        tstart=ttrue+np.array([.0061,0.,0.])
    else:
        Rstart=Rtrue.copy()
        tstart=ttrue.copy()
    return local,image,k,Rtrue,ttrue,centre,Rstart,tstart


def native_seed(local,image,k,R,t):
    A=np.zeros((3,3));b=np.zeros(3)
    status=pose._native_refine(np.ascontiguousarray(local,dtype=np.float64),
                               np.ascontiguousarray(image,dtype=np.float64),len(local),
                               np.ascontiguousarray(k,dtype=np.float64),
                               np.ascontiguousarray(R,dtype=np.float64),
                               np.ascontiguousarray(t,dtype=np.float64),A,b)
    return status,A.copy(),b.copy()


def projected(local,k,A,b):
    xyz=local@A.T+b
    return np.column_stack((k[2]-k[0]*xyz[:,0]/xyz[:,2],k[3]-k[1]*xyz[:,1]/xyz[:,2]))


def robust_cost(local,image,k,A,b):
    d=projected(local,k,A,b)-image
    return float(np.sum(np.sqrt(1+d*d)-1))


class NativeV33Tests(unittest.TestCase):
    def test_cpp_is_exactly_the_specified_byte_transformation(self):
        old=(ROOT/'scripts/learn/s2c_pose_kernels_v3.cpp').read_bytes()
        new=(ROOT/'scripts/learn/s2c_pose_kernels_v3_3.cpp').read_bytes()
        self.assertEqual(old.count(b'std::pow(1.+r*r,-1.5)'),1)
        self.assertEqual(old.count(b'iter < 55'),1)
        self.assertEqual(old.count(b'evaluations < 55'),2)
        expected=old.replace(b'std::pow(1.+r*r,-1.5)',b'1./std::sqrt(1.+r*r)',1)
        expected=expected.replace(b'iter < 55',b'iter < 120',1)
        expected=expected.replace(b'evaluations < 55',b'evaluations < 120',2)
        self.assertEqual(new,expected)
        self.assertTrue(new.endswith(b'\n'))
        self.assertNotIn(b'\r',new)
        self.assertIn(b'boundary_stationary',new)
        self.assertIn(b'trial[i] = LO[i]',new)
        self.assertIn(b'trial[i] = HI[i]',new)

    def test_dll_pin_metrics_and_python_v32_parity(self):
        self.assertTrue(DLL.is_absolute())
        digest=hashlib.sha256(DLL.read_bytes()).hexdigest()
        self.assertEqual(digest,DLL_SHA256)
        self.assertEqual(digest,pose.DLL_SHA256)
        self.assertEqual(digest,worker.POSE_DLL_SHA256)
        self.assertEqual(pose.DLL,DLL)
        self.assertEqual(worker.POSE_DLL,DLL)
        self.assertEqual(list(pose.kernel_stats()),METRIC_KEYS)
        reader32=(ROOT/'scripts/learn/s2c_fast_pose_reader_v3_2.py').read_text(encoding='ascii')
        reader33=(ROOT/'scripts/learn/s2c_fast_pose_reader_v3_3.py').read_text(encoding='ascii')
        normalized=reader33.replace('v3.3 optical pose reader','v3.2 optical pose reader')
        normalized=normalized.replace('s2c_pose_kernels_v3_3.dll','s2c_pose_kernels_v3_2.dll')
        normalized=normalized.replace(DLL_SHA256,OLD_DLL_SHA256)
        self.assertEqual(normalized,reader32)
        worker32=(ROOT/'scripts/learn/s2c_online_perception_v3_2.py').read_text(encoding='ascii')
        worker33=(ROOT/'scripts/learn/s2c_online_perception_v3_3.py').read_text(encoding='ascii')
        normalized=worker33.replace('V3.3 isolated','V3.2 isolated')
        normalized=normalized.replace('s2c_pose_kernels_v3_3.dll','s2c_pose_kernels_v3_2.dll')
        normalized=normalized.replace(DLL_SHA256,OLD_DLL_SHA256)
        normalized=normalized.replace('s2c_fast_pose_reader_v3_3','s2c_fast_pose_reader_v3_2')
        self.assertEqual(normalized,worker32)

    def test_hits_real_synthetic_cad_matches_unchanged_v3(self):
        import s2c_fast_pose_reader_v3 as frozen_native
        dep,cad,mesh,A,b,jaw,k,rz=cad_fixture()
        z=rz.astype(float);use=np.isfinite(rz)
        got=pose.hits(mesh,A,b,jaw,k,rz,z,use)
        old=frozen_native.hits(mesh,A,b,jaw,k,rz,z,use)
        self.assertIsNotNone(got)
        self.assertIsNotNone(old)
        for new_arr,old_arr in zip(got,old,strict=True):
            self.assertLessEqual(float(np.max(np.abs(new_arr-old_arr))),1e-12)
        self.assertTrue(np.any(got[1]<0))
        self.assertTrue(np.any(got[1]>0))

    def test_refine_status_fallback_contract_and_counter_sums(self):
        local,image,k,R,t=valid_refine_inputs()
        statuses=iter((-1,0,1))
        native_args=[]
        def fake_native(local_a,image_a,n,k_a,R_a,t_a,out_A,out_b):
            native_args.append((local_a,image_a,n,k_a,R_a,t_a,out_A,out_b))
            status=next(statuses)
            if status==1:
                out_A[:]=np.eye(3)
                out_b[:]=np.array([.01,-.005,.12])
            return status
        module=ModuleType('s2u3a1_fast_pose_reader')
        fallback_calls=[]
        def frozen_seed(*args):
            fallback_calls.append(args)
            return None
        module.refine_seed=frozen_seed
        original_native=pose._native_refine
        missing=object()
        original_module=sys.modules.get('s2u3a1_fast_pose_reader',missing)
        stats=pose.kernel_stats()
        try:
            pose._native_refine=fake_native
            sys.modules['s2u3a1_fast_pose_reader']=module
            with pose.kernel_scope(stats):
                self.assertIsNone(pose.refine_seed(local,image,k,R,t))
                self.assertEqual(len(fallback_calls),0)
                self.assertIsNone(pose.refine_seed(local,image,k,R,t))
                self.assertEqual(len(fallback_calls),1)
                self.assertIs(fallback_calls[0][0],native_args[1][0])
                self.assertIs(fallback_calls[0][1],native_args[1][1])
                self.assertIs(fallback_calls[0][2],native_args[1][3])
                self.assertIs(fallback_calls[0][3],native_args[1][4])
                self.assertIs(fallback_calls[0][4],native_args[1][5])
                got=pose.refine_seed(local,image,k,R,t)
                self.assertIsNotNone(got)
                self.assertEqual(len(fallback_calls),1)
                np.testing.assert_array_equal(got[0],np.eye(3))
        finally:
            pose._native_refine=original_native
            if original_module is missing:
                sys.modules.pop('s2u3a1_fast_pose_reader',None)
            else:
                sys.modules['s2u3a1_fast_pose_reader']=original_module
        self.assertEqual(stats['refine_calls'],3)
        self.assertEqual(stats['refine_fallback_calls'],1)
        self.assertGreaterEqual(stats['refine_total_ms'],stats['refine_ms'])
        self.assertEqual(stats['hits_calls'],0)

    def test_native_interior_and_projected_active_bound_seed(self):
        local,image,k,Rtrue,ttrue,centre,Rstart,tstart=symmetric_seed_fixture(interior=True)
        self.assertEqual(len(np.unique(local,axis=0)),12)
        self.assertEqual(np.linalg.matrix_rank(local-centre),3)
        self.assertEqual(np.linalg.matrix_rank(image-image.mean(0),tol=1e-5),2)
        status,A,b=native_seed(local,image,k,Rstart,tstart)
        self.assertEqual(status,1)
        xtrans=A@centre+b-(Rstart@centre+tstart)
        np.testing.assert_allclose(xtrans,[-.002,.001,-.0005],atol=5e-6)
        self.assertLess(np.max(np.abs(A-Rtrue)),1e-8)
        self.assertLessEqual(np.max(np.abs(xtrans)),.006+1e-12)
        local,image,k,Rtrue,ttrue,centre,Rstart,tstart=symmetric_seed_fixture(far=True)
        status,A,b=native_seed(local,image,k,Rstart,tstart)
        self.assertEqual(status,1)
        xtrans=A@centre+b-(Rstart@centre+tstart)
        self.assertTrue(np.isfinite(xtrans).all())
        self.assertLessEqual(np.max(np.abs(xtrans)),.006+1e-12)
        self.assertAlmostEqual(xtrans[0],-.006,delta=1e-11)
        self.assertLess(np.min(np.abs(np.abs(xtrans)-.006)),1e-10)
        rel=A@Rstart.T
        self.assertLessEqual(np.linalg.norm(Rotation.from_matrix(rel).as_rotvec()),.65+1e-12)
        initial=robust_cost(local,image,k,Rstart,ttrue+np.array([.0061,0.,0.]))
        final=robust_cost(local,image,k,A,b)
        self.assertLess(final,initial)
        self.assertGreater(initial-final,1.)

    def test_audit_pin_read_only_and_fp32_source_contract(self):
        script=r'''
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/learn'))
import s2c_online_perception_v3_3 as v33
out={}
v33.install_boundary()
out['kernel']=str(v33.checked_pose_kernel())
try:
    open(out['kernel'],'ab').close();out['write']='allowed'
except PermissionError:out['write']='denied'
print(json.dumps(out))
'''
        run=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,text=True,capture_output=True,timeout=30)
        self.assertEqual(run.returncode,0,run.stderr+run.stdout)
        ans=json.loads(run.stdout.strip().splitlines()[-1])
        self.assertEqual(ans['kernel'],str(DLL))
        self.assertEqual(ans['write'],'denied')
        read_src=inspect.getsource(worker_v1.OpticalWorker._slit_forward)
        ctor_src=inspect.getsource(worker_v1.OpticalWorker.__init__)
        joint_src=inspect.getsource(worker.OpticalWorker._joint_work)
        self.assertIn('strict_slit_math()',ctor_src)
        self.assertNotIn('torch.autocast',read_src)
        self.assertNotIn('torch.bfloat16',read_src)
        self.assertIn('torch.cuda.current_stream',joint_src)
        self.assertEqual(joint_src.count('.synchronize()'),1)
        self.assertIn('torch.bfloat16',joint_src)
        self.assertIn("torch.autocast('cuda',enabled=False)",joint_src)

    def test_runner_binding_source_without_launch(self):
        src=(ROOT/'scripts/task/run_stage2_s2c_closed_loop_v3_3.py').read_text(encoding='ascii')
        self.assertIn('import s2c_protocol_v3_3 as c',src)
        self.assertIn('s2c_online_perception_v3_3.py',src)
        self.assertIn('episode=c.monitored(c.bind(base.episode,c=c,Pipe=Pipe))',src)
        self.assertIn('main=c.bind(base.main,c=c,episode=episode)',src)
        self.assertIn('class Pipe(base.Pipe):',src)
        old=(ROOT/'scripts/task/run_stage2_s2c_closed_loop_v3_2.py').read_text(encoding='ascii')
        normalized=src.replace('s2c_protocol_v3_3','s2c_protocol_v3_2').replace('s2c_online_perception_v3_3.py','s2c_online_perception_v3_2.py')
        self.assertEqual(normalized,old)


if '.venv-learn' in Path(sys.executable).parts:
    class LearningIntegrationTests(unittest.TestCase):
        def test_audited_fallback_import_final_optimizer_globals_and_runtime_fp32(self):
            script=r'''
import json,math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()/'scripts/learn'))
import s2c_online_perception_v3_3 as v33
v33.install_boundary()
w=v33.OpticalWorker()
try:
    pose=w.pose_v3
    fast=w.optics.fast
    reader=w.reader
    assert isinstance(reader,pose.Reader)
    est=reader._estimate
    assert est.__globals__['hits'] is pose.hits
    assert est.__globals__['refine_seed'] is pose.refine_seed
    assert est.__globals__['least_squares'] is fast.least_squares
    assert est.__globals__['objective'] is fast.objective
    assert est.__globals__['iou'] is fast.iou
    assert est.__globals__['render_roi'] is fast.render_roi
    try:
        open(str(pose.DLL),'ab').close();write='allowed'
    except PermissionError:
        write='denied'
    assert write=='denied'
    # Exercise the lazy status-0 fallback path under the installed audit with healthy synthetic geometry.
    rng=np.random.default_rng(0)
    half=rng.normal(size=(6,3))*np.array([.005,.004,.0025])
    half[:,0]+=np.sign(half[:,0])*.002;half[:,1]+=np.sign(half[:,1])*.0015;half[:,2]+=np.sign(half[:,2])*.001
    local=np.vstack((half,-half))+np.array([.002,-.001,.0005]);centre=local.mean(0)
    k=np.array([5000.,5000.,255.5,255.5]);R=np.eye(3);centre_cam=np.array([.01,-.008,.5]);t=centre_cam-centre
    xyz=local@R.T+t;image=np.column_stack((k[2]-k[0]*xyz[:,0]/xyz[:,2],k[3]-k[1]*xyz[:,1]/xyz[:,2]))
    original_native=pose._native_refine
    def abstain(*args):return 0
    fallback_stats=pose.kernel_stats()
    try:
        pose._native_refine=abstain
        with pose.kernel_scope(fallback_stats):
            fallback=pose.refine_seed(local,image,k,R,t)
    finally:
        pose._native_refine=original_native
    assert fallback is not None and fallback_stats['refine_fallback_calls']==1
    import torch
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
        joint=w._joint_work(x,k.astype(np.float32),None)
    finally:
        torch.cuda.Event=orig_event
        w.slit.forward=orig_slit_forward
    assert counts=={'record':3,'sync':1} and len(joint)==5
    assert slit_runtime['dtypes']==['torch.float32','torch.float32','torch.float32'] and not slit_runtime['autocast'] and not slit_runtime['tf32']
    out=dict(write=write,fallback_calls=fallback_stats['refine_fallback_calls'],counts=counts,
             kernel_keys=list(pose.kernel_stats()),slit_runtime=slit_runtime)
    print(json.dumps(out,sort_keys=True))
finally:
    w.close()
'''
            run=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,text=True,capture_output=True,timeout=240)
            self.assertEqual(run.returncode,0,run.stderr+run.stdout)
            self.assertEqual(run.stderr,'')
            out=json.loads(run.stdout.strip().splitlines()[-1])
            self.assertEqual(out['write'],'denied')
            self.assertEqual(out['fallback_calls'],1)
            self.assertEqual(out['counts'],{'record':3,'sync':1})
            self.assertEqual(out['kernel_keys'],METRIC_KEYS)


if __name__=='__main__':
    unittest.main()
