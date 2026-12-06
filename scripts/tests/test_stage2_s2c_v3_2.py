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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/learn'))
sys.path.insert(0,str(ROOT/'scripts/vision'))

import s2c_fast_pose_reader_v3_2 as pose
import s2c_online_perception_v1 as worker_v1
import s2c_online_perception_v3_2 as worker
import s2c_optical_assets_v1 as assets


FACTOR=.5
DLL=Path(r'F:\davinci_m5_learn\s2c_pose_kernels_v3_2.dll')
DLL_SHA256='c18f29a57c6c9cfdd908b4e107ddfd769fe81b25920ff3d625e0384c898d2919'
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


def hit_block(text):
    start=text.index('extern "C" __declspec(dllexport) void hits_roi_c')
    end=text.index('extern "C" __declspec(dllexport) int refine_seed_c')
    return text[start:end]


def valid_refine_inputs():
    rng=np.random.default_rng(4)
    local=rng.normal(scale=.004,size=(8,3))
    local[:,2]*=.2
    k=np.array([800.,800.,255.5,255.5])
    R=np.eye(3)
    t=np.array([.01,-.005,.12])
    centre=local.mean(0);b=t-R@centre
    xyz=local@R.T+b
    image=np.column_stack((k[2]-k[0]*xyz[:,0]/xyz[:,2],k[3]-k[1]*xyz[:,1]/xyz[:,2]))
    return local,image,k,R,t


class NativeV32Tests(unittest.TestCase):
    def test_dll_pin_path_and_kernel_metric_names(self):
        self.assertTrue(DLL.is_absolute())
        digest=hashlib.sha256(DLL.read_bytes()).hexdigest()
        self.assertEqual(digest,DLL_SHA256)
        self.assertEqual(digest,pose.DLL_SHA256)
        self.assertEqual(digest,worker.POSE_DLL_SHA256)
        self.assertEqual(pose.DLL,DLL)
        self.assertEqual(worker.POSE_DLL,DLL)
        self.assertTrue(callable(pose.hits))
        self.assertTrue(callable(pose.refine_seed))
        self.assertEqual(list(pose.kernel_stats()),METRIC_KEYS)

    def test_cpp_hit_body_exact_and_seed_solver_contract(self):
        old=(ROOT/'scripts/learn/s2c_pose_kernels_v3.cpp').read_text(encoding='ascii')
        new=(ROOT/'scripts/learn/s2c_pose_kernels_v3_2.cpp').read_text(encoding='ascii')
        self.assertEqual(hit_block(new),hit_block(old))
        self.assertIn('constexpr int max_eval=120;',new)
        self.assertIn('const double hw = 1./std::sqrt(1.+r*r);',new)
        self.assertIn('if (ginfinity <= 1e-9) {',new)
        self.assertIn('if (!(LO[i] < trial[i] && trial[i] < HI[i])) return 0;',new)
        self.assertNotIn('boundary_stationary',new)
        self.assertNotIn('std::pow(1.+r*r,-1.5)',new)
        self.assertNotIn('trial[i] = LO[i]',new)
        self.assertNotIn('trial[i] = HI[i]',new)
        self.assertNotIn('attempt < 12 && evaluations < 55',new)
        self.assertNotIn('iter < 55',new)
        reader_src=(ROOT/'scripts/learn/s2c_fast_pose_reader_v3_2.py').read_text(encoding='ascii')
        self.assertIn('frozen_detector.bind(fast.Reader._estimate,hits=hits,refine_seed=refine_seed)',reader_src)

    def test_hits_real_synthetic_cad_matches_unchanged_v3(self):
        import s2c_fast_pose_reader_v3 as frozen_native
        dep,cad,mesh,A,b,jaw,k,rz=cad_fixture()
        z=rz.astype(float);use=np.isfinite(rz)
        got=pose.hits(mesh,A,b,jaw,k,rz,z,use)
        old=frozen_native.hits(mesh,A,b,jaw,k,rz,z,use)
        self.assertIsNotNone(got)
        self.assertIsNotNone(old)
        self.assertEqual(len(got),3)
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
        self.assertGreaterEqual(stats['refine_total_ms'],0.)
        self.assertEqual(stats['hits_calls'],0)

    def test_audit_pin_read_only_and_fp32_source_contract(self):
        script=r'''
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/learn'))
import s2c_online_perception_v3_2 as v32
out={}
v32.install_boundary()
out['kernel']=str(v32.checked_pose_kernel())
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
        src=(ROOT/'scripts/task/run_stage2_s2c_closed_loop_v3_2.py').read_text(encoding='ascii')
        self.assertIn('import s2c_protocol_v3_2 as c',src)
        self.assertIn('s2c_online_perception_v3_2.py',src)
        self.assertIn('episode=c.monitored(c.bind(base.episode,c=c,Pipe=Pipe))',src)
        self.assertIn('main=c.bind(base.main,c=c,episode=episode)',src)
        self.assertIn('class Pipe(base.Pipe):',src)


if '.venv-learn' in Path(sys.executable).parts:
    class LearningIntegrationTests(unittest.TestCase):
        def test_audited_real_fallback_native_contract_and_runtime_fp32(self):
            script=r'''
import json,math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()/'scripts/learn'))
import s2c_online_perception_v3_2 as v32
v32.install_boundary()
w=v32.OpticalWorker()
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
    from scipy.spatial.transform import Rotation
    f=640/math.tan(math.radians(35));k=np.array([f,f,255.5,255.5],np.float64)
    jaw=.4;local=fast.articulated(reader.points,reader.sides,w.deployment['cad']['hinge_Y'],jaw)
    Rtrue=Rotation.from_rotvec([.03,-.02,.01]).as_matrix();centre=local.mean(0)
    tcptrue=np.array([.01,-.008,.12]);btrue=tcptrue-Rtrue@centre
    xyztrue=local@Rtrue.T+btrue;image=fast.project(xyztrue,k)
    Rstart=Rotation.from_rotvec([.012,-.008,.006]).as_matrix();tstart=tcptrue+np.array([.0015,-.001,.0008])
    interior_stats=pose.kernel_stats()
    with pose.kernel_scope(interior_stats):
        native=pose.refine_seed(local,image,k,Rstart,tstart)
    frozen=fast.refine_seed(local,image,k,Rstart,tstart)
    assert native is not None and frozen is not None
    assert interior_stats['refine_calls']==1 and interior_stats['refine_fallback_calls']==0
    seed_dA=float(np.max(np.abs(native[0]-frozen[0])));seed_db=float(np.max(np.abs(native[1]-frozen[1])))
    assert seed_dA<2e-5 and seed_db<2e-7
    far_t=tcptrue+np.array([.006,0.,0.])
    bound_stats=pose.kernel_stats()
    with pose.kernel_scope(bound_stats):
        fallback=pose.refine_seed(local,image,k,Rtrue,far_t)
    frozen_fallback=fast.refine_seed(local,image,k,Rtrue,far_t)
    assert fallback is not None and frozen_fallback is not None
    assert bound_stats['refine_calls']==1 and bound_stats['refine_fallback_calls']==1
    exact_fallback=bool(np.array_equal(fallback[0],frozen_fallback[0]) and np.array_equal(fallback[1],frozen_fallback[1]))
    assert exact_fallback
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
    out=dict(write=write,seed_dA=seed_dA,seed_db=seed_db,exact_fallback=exact_fallback,
             interior_fallback=interior_stats['refine_fallback_calls'],bound_fallback=bound_stats['refine_fallback_calls'],
             counts=counts,kernel_keys=list(pose.kernel_stats()),slit_runtime=slit_runtime)
    print(json.dumps(out,sort_keys=True))
finally:
    w.close()
'''
            run=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,text=True,capture_output=True,timeout=240)
            self.assertEqual(run.returncode,0,run.stderr+run.stdout)
            self.assertEqual(run.stderr,'')
            out=json.loads(run.stdout.strip().splitlines()[-1])
            self.assertEqual(out['write'],'denied')
            self.assertTrue(out['exact_fallback'])
            self.assertEqual(out['interior_fallback'],0)
            self.assertEqual(out['bound_fallback'],1)
            self.assertEqual(out['counts'],{'record':3,'sync':1})
            self.assertEqual(out['kernel_keys'],METRIC_KEYS)


if __name__=='__main__':
    unittest.main()
