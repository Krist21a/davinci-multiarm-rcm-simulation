"""Directed pure-optics and isolation tests for the S2-C worker/view modules."""
import ast
import json
import math
import os
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/vision'))
sys.path.insert(0,str(ROOT/'scripts/learn'))
sys.path.insert(0,str(ROOT/'scripts/task'))

import s2c_markerless_view_v1 as view
import s2c_online_perception_v1 as worker


def rig():
    return dict(transverse_x=[1.,0.,0.],transverse_y=[0.,1.,0.],axis_home=[0.,0.,1.],rcm_world=[0.,0.,0.],
                limits=dict(yaw_deg=4.5,pitch_deg=4.5))


def obs(objects=(),tool=True):
    pts = [[630.,470.],[650.,470.],[630.,490.],[650.,490.]] if tool else None
    return dict(center=[640.,480.],bounds=[[630.,470.],[650.,490.]],bank_bounds=[[620.,460.],[660.,500.]],
                depth=.1,objects=list(objects),shape=[1280,960],tool_uv=pts)


def q():
    return np.array([1.25,1.5,.080])


def packet():
    depth = np.full((960,1280),.1,np.float32)
    mask = np.zeros((128,128),np.uint8)
    mask[30:60,30:50] = 2
    mask[30:60,70:90] = 3
    depth[224+35:224+38,384+95:384+98] = .08
    return depth,mask,(384,224)


class ExtractTests(unittest.TestCase):
    def test_extract_native_objects_and_json_types(self):
        depth,mask,origin = packet()
        out = view.extract(depth,mask,origin,[[700.,500.],[710.,500.],[700.,510.],[710.,510.]])
        self.assertIsNotNone(out)
        self.assertEqual(out['shape'],[1280,960])
        self.assertEqual(len(out['tool_uv']),4)
        self.assertEqual(len(out['objects']),1)
        a,b,z = out['objects'][0]
        self.assertEqual(a,[479.,259.])
        self.assertEqual(b,[481.,261.])
        self.assertAlmostEqual(z,.08)
        json.dumps(out,allow_nan=False)
    def test_extract_requires_both_banks_and_ignores_tool_class(self):
        depth,mask,origin = packet()
        one = mask.copy();one[one==3] = 0
        self.assertIsNone(view.extract(depth,one,origin,None))
        depth2,mask2,origin = packet()
        mask2[35:38,95:98] = 4
        out = view.extract(depth2,mask2,origin,None)
        self.assertIsNotNone(out)
        self.assertEqual(out['objects'],[])
    def test_native_roi_finds_obstacle_outside_slit_tile_and_detector_mask_excludes_it(self):
        depth,mask,origin = packet()
        depth[259:262,479:482] = .1
        depth[259:262,520:523] = .08
        tool = [[500.,250.],[510.,250.],[500.,260.],[510.,260.]]
        out = view.extract(depth,mask,origin,tool)
        self.assertIsNotNone(out)
        hit = [x for x in out['objects'] if x[0]==[520.,259.] and x[1]==[522.,261.]]
        self.assertEqual(len(hit),1)
        self.assertAlmostEqual(hit[0][2],.08,places=6)
        visible = np.zeros((512,512),bool)
        visible[35:38,136:139] = True
        masked = view.extract(depth,mask,origin,tool,detector=(visible,(384,224)))
        self.assertFalse(any(x[0]==[520.,259.] and x[1]==[522.,261.] for x in masked['objects']))
    def test_clearance_is_measured_or_none(self):
        base = obs()
        self.assertIsNone(view.clearance(base,None))
        with_obj = obs([[[645.,475.],[655.,485.],.08]])
        value = view.clearance(with_obj,None)
        self.assertIsInstance(value,float)
        self.assertLess(value,0.)
        separated = obs([[[700.,475.],[710.,485.],.08]])
        self.assertAlmostEqual(view.clearance(separated,None),40.)
        no_tool = obs([[[700.,475.],[710.,485.],.08]],tool=False)
        self.assertIsNone(view.clearance(no_tool,None))
        recalled = np.array([[-10.,-10.],[10.,-10.],[-10.,10.],[10.,10.]])
        self.assertIsInstance(view.clearance(no_tool,recalled),float)


class SteerTests(unittest.TestCase):
    def test_tracking_boundary_and_offsets(self):
        request,offsets = view.steer(obs(),None,np.array([670.,480.]),q(),np.eye(3),np.zeros(3),1100.,rig())
        self.assertEqual(request['mode'],'tracking')
        self.assertLessEqual(np.linalg.norm(request['delta_deg']),1.25+1e-9)
        self.assertEqual(request['desired'],[30.,0.])
        self.assertEqual(offsets.shape,(4,2))
    def test_asymmetric_envelope_refusal(self):
        bad = q().copy();bad[0] = -2.01
        with self.assertRaisesRegex(ValueError,'angular envelope'):
            view.steer(obs(),None,np.array([670.,480.]),bad,np.eye(3),np.zeros(3),1100.,rig())
    def test_failed_jacobian_refusal(self):
        with patch.object(view,'pixel_jacobian',return_value=np.full((2,2),np.nan)):
            with self.assertRaisesRegex(ValueError,'unobservable'):
                view.steer(obs(),None,np.array([670.,480.]),q(),np.eye(3),np.zeros(3),1100.,rig())
    def test_parallax_direction_from_recalled_offsets_without_permit(self):
        def fake_jac(focal,shape,uv,z,axes,pivot,R,t):
            return np.eye(2)*(2.1 if z<.09 else .1)
        old = np.array([[-10.,-10.],[10.,-10.],[-10.,10.],[10.,10.]])
        scene = obs([[[640.,481.],[640.,481.],.02]],tool=False)
        with patch.object(view,'pixel_jacobian',fake_jac):
            request,out = view.steer(scene,old,np.array([640.,480.]),q(),np.eye(3),np.zeros(3),1100.,rig())
        self.assertEqual(request['mode'],'parallax')
        self.assertLessEqual(np.linalg.norm(request['delta_deg']),1.25+1e-9)
        np.testing.assert_array_equal(out,old)
        self.assertIsNone(scene['tool_uv'])
    def test_no_tool_and_no_recall_is_fail_closed(self):
        with self.assertRaisesRegex(ValueError,'no current or recalled'):
            view.steer(obs(tool=False),None,np.array([640.,480.]),q(),np.eye(3),np.zeros(3),1100.,rig())
    def test_ill_conditioned_parallax_refusal(self):
        scene = obs([[[640.,481.],[640.,481.],.02]])
        with patch.object(view,'pixel_jacobian',return_value=np.eye(2)*1e-8):
            with self.assertRaisesRegex(ValueError,'parallax|unobservable'):
                view.steer(scene,None,np.array([640.,480.]),q(),np.eye(3),np.zeros(3),1100.,rig())


class DispatchAndWorkerTests(unittest.TestCase):
    def test_parallel_postprocessing_order_and_bitwise_serial_equivalence(self):
        depth,mask,origin = packet()
        source = np.arange(64,dtype=np.float64).reshape(8,8)*.001
        def tool_fn(barrier=None):
            if barrier is not None:barrier.wait(timeout=5)
            projection = source*np.arange(1.,9.)
            return projection.copy()
        def chart_fn(barrier=None):
            if barrier is not None:barrier.wait(timeout=5)
            return view.extract(depth,mask,origin,None)
        serial_tool = tool_fn();serial_chart = chart_fn()
        barrier = threading.Barrier(2)
        with worker.ThreadPoolExecutor(max_workers=2) as pool:
            parallel_tool,parallel_chart = worker.parallel_work(pool,lambda:tool_fn(barrier),lambda:chart_fn(barrier))
        np.testing.assert_array_equal(serial_tool,parallel_tool)
        self.assertEqual(serial_chart,parallel_chart)
        self.assertEqual(str(serial_chart),str(parallel_chart))
    def test_timeout_preserves_raw_action_and_rejected_reference_never_commits(self):
        w = object.__new__(worker.OpticalWorker)
        times = iter([0,201_000_000])
        w.clock = lambda:201_000_000
        obj = dict(state='WORK',epoch=0,tick=1)
        ans = w.finish(obj,'work',None,0,0.,raw_action='work')
        self.assertEqual(ans['action'],'timeout')
        self.assertEqual(ans['raw_action'],'work')
        w.refs = {'WORK':None,'HOLD':[],'READ':None}
        w.pending = dict(state='WORK',tick=1,eligible=False,value=object())
        ack = w.commit(json.dumps({'commit':True,'tick':1,'state':'WORK'}))
        self.assertEqual(ack,{'committed':False})
        self.assertIsNone(w.refs['WORK'])
    def test_rejected_reference_is_retryable_but_committed_work_reference_is_locked(self):
        w = object.__new__(worker.OpticalWorker)
        w.refs = {'WORK':None,'HOLD':[],'READ':None}
        self.assertTrue(w.reference_allowed('WORK',3))
        w.refs['WORK'] = dict(tick=3,value={})
        self.assertFalse(w.reference_allowed('WORK',4))
    def test_repeated_tick_is_stale_before_inference(self):
        w = object.__new__(worker.OpticalWorker)
        w.last_tick = 7
        w.last_epoch = 0
        w.clock = lambda:0
        ans = w.decide(dict(state='WORK',epoch=0,tick=7),None,None)
        self.assertEqual(ans['action'],'stale')
        self.assertEqual(ans['reason'],'stale')
    def test_regressing_epoch_is_stale_even_with_newer_tick(self):
        w = object.__new__(worker.OpticalWorker)
        w.last_tick = 7
        w.last_epoch = 2
        w.clock = lambda:0
        ans = w.decide(dict(state='WORK',epoch=1,tick=8),None,None)
        self.assertEqual(ans['action'],'stale')
        self.assertEqual(w.last_tick,7)
    def test_work_without_committed_reference_is_stale_before_forward(self):
        w = object.__new__(worker.OpticalWorker)
        w.refs = {'WORK':None,'HOLD':[],'READ':None}
        w.pending = None
        w.np = np
        w.clock = lambda:0
        w.packet = lambda rgb,z,K:(None,None,None,None)
        obj = dict(state='WORK',reference=False,epoch=0,tick=1,K=[1280,960,1.,5.])
        ans = worker.OpticalWorker.observe_work(w,obj,None,None,0)
        self.assertEqual(ans['action'],'stale')
    def test_discarded_reference_reopens_and_read_reference_requires_uncut(self):
        w = object.__new__(worker.OpticalWorker)
        w.refs = {'WORK':None,'HOLD':[],'READ':None}
        w.pending = dict(state='READ',tick=1,eligible=False,value=object())
        ack = w.commit(json.dumps({'commit':False,'tick':1,'state':'READ'}))
        self.assertEqual(ack,{'committed':False})
        self.assertTrue(w.reference_allowed('READ',2))

        class Slit:
            def decode(self,p):return iter(['decoded'])
            def read_geometry(self,decoded,z,k,work=False,prior=None):return dict(mm=None,uncut=False)
        class Scale:
            def observation(self,review,secondary):return dict(mm=None)
            def issue(self,obs,head,q):return dict(status=self.status,reason=None,interval=None,u=None)
        for status,want in (('UNKNOWN',False),('UNCUT',True)):
            scale = Scale();scale.status = status
            w.np = np
            w.clock = lambda:0
            w.refs = {'WORK':None,'HOLD':[],'READ':None}
            w.pending = None
            w.deployment = dict(head={},q_single=1.)
            w.packet = lambda rgb,z,K:(None,None,None,None)
            w._slit_forward_only = lambda rc,zc,k,obj,state:(None,None,1.,object())
            w.optics = types.SimpleNamespace(slit_reader=Slit(),scale=scale)
            obj = dict(state='READ',reference=True,epoch=0,tick=2,K=[1280,960,1.,5.])
            ans = worker.OpticalWorker.observe_read(w,obj,None,None,0)
            self.assertEqual(ans['action'],status)
            self.assertIsNotNone(w.pending)
            self.assertEqual(w.pending['eligible'],want)
    def test_request_schema_is_exact(self):
        f = 1280/2/math.tan(math.radians(35))
        req = dict(state='WORK',reference=False,epoch=0,tick=1,K=[1280,960,f,10.],R=np.eye(3).tolist(),t=[0.,0.,0.])
        self.assertTrue(worker.validate_request(req))
        for key in tuple(req):
            bad = dict(req);del bad[key]
            self.assertFalse(worker.validate_request(bad))
        bad = dict(req,role='scorer')
        self.assertFalse(worker.validate_request(bad))



if '.venv-learn' in Path(sys.executable).parts:
    class LearningSubprocessOpticsTests(unittest.TestCase):
        def test_real_postprocessor_parallel_bitwise_raster_and_chart(self):
            import subprocess
            script = r'''
import json,math,sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields,is_dataclass
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()/'scripts/learn'))
sys.path.insert(0,str(Path.cwd()/'scripts/vision'))
import s2c_optical_assets_v1 as assets
import s2c_online_perception_v1 as worker

def geometry_fixture():
    mask=np.zeros((96,96),np.uint8)
    mask[38:45,5:70]=2
    mask[48:55,5:70]=3
    mask[45:48,22:61]=1
    z=np.full((96,96),.2)
    z[np.isin(mask,(2,3))]=.1
    k=np.array([457.2,457.2,47.5,47.5])
    xy=np.zeros((15,2));xy[0]=[60.,42.];xy[1]=[60.,50.];xy[2]=[60.,46.]
    xs=np.array([12.,22.,32.,42.,52.,62.])
    for i,x in enumerate(xs):
        xy[3+2*i]=[x,42.];xy[4+2*i]=[x,50.]
    vis=np.ones(15,bool);vis[3:5]=False
    heat=[.8,.8,.8,.1,.1,.1]
    origin=np.array([0,0])
    flow=np.zeros((2,96,96))
    return (xy,vis,heat,origin,origin.copy(),mask,flow,flow.copy()),z,k

def plain(x):
    if x is None or type(x) in (bool,int,str):
        return x
    if type(x) is float:
        return x.hex()
    if isinstance(x,np.ndarray):
        return ['ndarray',x.shape,str(x.dtype),x.tobytes().hex()]
    if is_dataclass(x):
        return ['dataclass',type(x).__name__,[(f.name,plain(getattr(x,f.name))) for f in fields(x)]]
    if isinstance(x,dict):
        return {str(k):plain(x[k]) for k in sorted(x,key=str)}
    if isinstance(x,(list,tuple)):
        return [plain(v) for v in x]
    raise TypeError(type(x).__name__)

deployment=assets.load_deployment()
optics=assets.import_optics(deployment)
fast=optics.fast
reader=fast.Reader(deployment['cad'],deployment['features'],512)
f=640/math.tan(math.radians(35))
k=np.array([f,f,255.5,255.5],np.float32)
intr=np.array([1280.,960.,f,5.])
A=np.eye(3);jaw=.4;b=np.array([0.,-.0065,.1])
local=fast.articulated(reader.points,reader.sides,deployment['cad']['hinge_Y'],jaw)
xyz=local@A.T+b
uv=fast.project(xyz,k)
rz=reader.mesh.render(A,b,jaw,k)
visible=amodal=np.isfinite(rz)
mask=np.stack((visible,amodal))
rgb=np.zeros((960,1280,3),np.uint8)
depth=np.full((960,1280),.2,np.float32)
zcrop=depth[224:736,384:896].copy();zcrop[visible]=rz[visible].astype(np.float32);depth[224:736,384:896]=zcrop
seen=(np.isfinite(uv).all(1)&(uv>=0).all(1)&(uv<512).all(1))
obs=(mask,uv,seen)
decoded,zs,ks=geometry_fixture()
for arr in (mask,uv,seen,rgb,depth,zs,ks):
    arr.setflags(write=False)
for arr in decoded:
    if isinstance(arr,np.ndarray):arr.setflags(write=False)

def tool_fn():
    return reader.estimate_roi(obs,k,5.,(208,208),128,rgbd=(rgb,depth,intr))
def chart_fn():
    return optics.slit_reader.read_geometry(decoded,zs,ks,work=True,prior=None)
serial_tool=tool_fn();serial_chart=chart_fn()
with ThreadPoolExecutor(max_workers=2) as pool:
    parallel_tool,parallel_chart=worker.parallel_work(pool,tool_fn,chart_fn)
roi=fast.roi_window((208,208),128,512)
rzroi=fast.render_roi(reader.mesh,A,b,jaw,k,roi,512)
raster_count=int(np.isfinite(rzroi).sum())
summary=dict(kernel_bound=fast.kernel is optics.raster.kernel,
             raster_count=raster_count,
             tool_equal=plain(serial_tool)==plain(parallel_tool),
             chart_equal=plain(serial_chart)==plain(parallel_chart),
             tool_accepted=bool(serial_tool.get('accepted')),
             tool_reason=serial_tool.get('reason'),
             roi_fallback=bool(serial_tool.get('roi_fallback')),
             chart_mm=serial_chart.get('mm'),
             chart_route=serial_chart.get('chart_route'),
             chart_present=serial_chart.get('chart') is not None,
             optical_present=serial_chart.get('optical') is not None)
print(json.dumps(summary,sort_keys=True))
assert summary['kernel_bound'] and summary['raster_count']>1000
assert summary['tool_equal'] and summary['chart_equal']
assert summary['tool_accepted'] and summary['tool_reason']=='ok' and not summary['roi_fallback']
assert summary['chart_present'] and summary['optical_present'] and summary['chart_mm'] is not None
'''
            run = subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,text=True,capture_output=True,timeout=180)
            self.assertEqual(run.returncode,0,run.stderr+run.stdout)
            self.assertEqual(run.stderr,'')
            summary = json.loads(run.stdout.strip().splitlines()[-1])
            self.assertTrue(summary['kernel_bound'])
            self.assertGreater(summary['raster_count'],1000)
            self.assertTrue(summary['tool_equal'])
            self.assertTrue(summary['chart_equal'])
            self.assertTrue(summary['tool_accepted'])
            self.assertFalse(summary['roi_fallback'])
            self.assertTrue(summary['chart_present'])
            self.assertTrue(summary['optical_present'])
            self.assertIsNotNone(summary['chart_mm'])

class RunnerAndBoundaryTests(unittest.TestCase):
    def test_runner_has_no_unqualified_require_and_helper_is_named_ensure(self):
        path = ROOT/'scripts/task/run_stage2_s2c_closed_loop_v1.py'
        tree = ast.parse(path.read_text(encoding='ascii'),str(path))
        self.assertFalse(any(isinstance(n,ast.Name) and n.id=='require' and isinstance(n.ctx,(ast.Load,ast.Store)) for n in ast.walk(tree)))
        helpers = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_ensure']
        self.assertEqual(len(helpers),1)
        self.assertEqual([a.arg for a in helpers[0].args.args],['ok','msg'])
        class MotionVeto(Exception):pass
        def require(one_argument):
            raise AssertionError('unqualified require hijacked')
        namespace = dict(drv=types.SimpleNamespace(MotionVeto=MotionVeto),require=require)
        exec(compile(ast.Module(body=[helpers[0]],type_ignores=[]),str(path),'exec'),namespace)
        namespace['_ensure'](True,'ok')
        with self.assertRaises(MotionVeto):
            namespace['_ensure'](False,'refuse')
    def test_h1_h2_boundary_denials(self):
        import s2c_protocol as protocol
        boundary = protocol.Boundary('live')
        for name in ('H1_holdout','H2_confirm'):
            path = str(Path('F:/davinci_m5_learn')/name/'episode.npz')
            with self.assertRaises(PermissionError):
                boundary('open',(path,'rb',os.O_RDONLY))
            with self.assertRaises(PermissionError):
                boundary('os.listdir',(str(Path('F:/davinci_m5_learn')/name),))
    def test_worker_source_has_no_simulator_scoring_or_dataset_import(self):
        tree = ast.parse((ROOT/'scripts/learn/s2c_online_perception_v1.py').read_text(encoding='ascii'))
        denied = ('sim_world','truth','scor','dataset','eval_stage2','markerless_stage1_supervision')
        names = []
        for n in ast.walk(tree):
            if isinstance(n,ast.Import):names += [a.name for a in n.names]
            elif isinstance(n,ast.ImportFrom) and n.module:names.append(n.module)
        self.assertFalse(any(any(d in name for d in denied) for name in names),names)
    def test_view_module_is_pure_optics(self):
        tree = ast.parse((ROOT/'scripts/vision/s2c_markerless_view_v1.py').read_text(encoding='ascii'))
        names = []
        for n in ast.walk(tree):
            if isinstance(n,ast.Import):names += [a.name for a in n.names]
            elif isinstance(n,ast.ImportFrom) and n.module:names.append(n.module)
        self.assertEqual(set(names),{'math','numpy','scipy','scipy.optimize'})


if __name__=='__main__':
    unittest.main()
