"""Versioned CPU/GPU preflight and separate, contingent authorization of the simulation."""
import os
from pathlib import Path
import subprocess
import sys
from types import FunctionType

import s2c_protocol_v2 as v2
from s2c_protocol_v2 import A1,ASSETS,B1,D,DEPLOY,EXT,HEAD,HERE,PORT,ROOT,SAFE,checked,data,key,matrix,put,read,sha,v1

PARENT=v2.OUT/'delivery_manifest.json'
PARENT_SHA='fc21d5fce7b85f57052fa775830febe8897c3154d92a95998af7ffa3afbf1353'
OUT=D.with_name('s2c_closed_loop_v3')
PROTO=ROOT/'config/learn/markerless_stage2_s2c_v3.json'
STORE=EXT/'markerless_stage2_s2c_v3'
REG,COV,LEARN=[SAFE/(s+'_markerless_stage2_s2c_v3.json') for s in ('regressions','fsm_unit_coverage','learning_tests')]
PLAN=OUT/'preflight_plan_v3.json'
START=OUT/'preflight_started_v3.json'
PRE=OUT/'preflight_offline_v3.json'
READY=OUT/'ready_predictions_v3.json'
TIME=OUT/'timing_frames_v3.json'
PAIR=OUT/'equivalence_frames_v3.json'
NATIVE=OUT/'native_binding_v3.json'
DLL=EXT/'s2c_pose_kernels_v3.dll'
CPP=HERE/'s2c_pose_kernels_v3.cpp'
TEST=ROOT/'scripts/tests/test_stage2_s2c_v3.py'
TASK=ROOT/'scripts/task/run_stage2_s2c_closed_loop_v3.py'
SOURCES=[Path(__file__),CPP,TEST,TASK,*[HERE/('s2c_'+k+'_v3.py') for k in
    ('fast_pose_reader','online_perception','preflight','preflight_worker','score')]]
GATES=('timing','accept_and_reason','tcp_delta','tcp_accuracy','roi_fallback','foreground','ready_staging','synthetic_numerics_and_parallax','main_regression','learning_regression')


def bind(fn,**vars_):
    f=FunctionType(fn.__code__,dict(fn.__globals__,**vars_),fn.__name__,fn.__defaults__,fn.__closure__)
    f.__kwdefaults__=fn.__kwdefaults__;return f


class Boundary(v2.Boundary):
    _base=bind(v2.Boundary.__call__,OUT=OUT,STORE=STORE,PROTO=PROTO,REG=REG,COV=COV,LEARN=LEARN,
        PLAN=PLAN,START=START,PRE=PRE,READY=READY,RECORDS=TIME)
    def __init__(self,mode):
        super().__init__(mode);self.allowed.add(DLL)
    def __call__(self,event,args):
        if event=='open' and isinstance(args[0],(str,os.PathLike)) and args[2]&os.O_EXCL:
            p=Path(os.path.abspath(args[0]))
            if self.mode=='offline' and p in (PAIR,NATIVE):return
        self._base(event,args)


def start(mode):
    assert sys.flags.dont_write_bytecode and __debug__
    g=Boundary(mode);sys.addaudithook(g);return g


def historical():
    h=v2.historical();m=read(checked(PARENT,PARENT_SHA))
    for n,d in m['sha256'].items():checked(ROOT/n,d)
    assert m['status']=='OFFLINE_PREFLIGHT_HARD_STOP' and m['live_attempts']==0 and not v2.PROTO.exists() and not v2.STORE.exists()
    return dict(h,v2_delivery=sha(PARENT),v2_artifacts=len(m['sha256']),preexisting_docs={key(p):sha(p) for p in
        (ROOT/'README.md',ROOT/'docs/M5_TEMPORAL_EVIDENCE_zh.md')})


def plan():
    start('plan');h=historical()
    assert not any(p.exists() for p in (OUT,STORE,PROTO,REG,COV,LEARN))
    OUT.mkdir()
    put(PLAN,dict(stage='S2-C v3 offline preflight ONLY',history=h,precision=dict(detector='frozen bf16',work_slit='FP32 strict',read='FP32 strict',bf16_slit_candidate=False),
        live_seeds=[j['seed'] for j in matrix()],offline_data='Only D2_cal: 80 complete episodes, 1405 distinct HD stream_rgbd manifest seed/sigma. Ten sealed v1 ready sensors, labels opened after optical predictions closed. No holdout, confirmation or training.',
        timing='New dedicated process, 5 synthetic warms, full 1405 consecutive WORK calls, natural manifest order. Pre-decode one episode of native packets outside timing. From before shared memory write to parsed JSON reply, no discarded samples. Reference tensors paired by family and episode, never action permits. Open WORK uses only already sealed same-cut optical READ prior matched by input hash. No legacy solver or extra inference on timing worker. Report wall, worker, cuda(det/slit), CPU residual=worker-cuda, per-phase >200 counts. Full pipeline measured all and wall p95<=150 ms. No second shot or precision switch.',
        paired='Separate process and second full D2_cal pass. One detector inference per frame, identical feature arrays for old frozen pad16 and v3 pad64. Zero accepted/reason disagreements; target zero full-field fallback (absolute ceiling 14). Common accepted nonempty. Euclidean TCP displacement mm p50<=.0001/p95<=.001/max<=.02. Offline-only camera-frame truth: norm error p50/p95 and signed depth median deltas <=.0001mm, identical >2mm outlier sets.',
        optics='Re-audit 0/844 false foreground and 32/32 actual sphere detections on new timing outputs using frozen v2 projector. Nonzero legal synthetic parallax <10px. Independently score all 10 new HOLD-ready reconstructions <=2.5mm/6deg/6deg.',
        kernels='Synthetic C++ vs NumPy hits tolerance 1e-12; synthetic seed geometry/bounds/refusal. Keep final 4 SciPy TRF steps, rank, raster and final vetoes frozen. Report per-frame kernel call totals including counts to distinguish early exits; sub-ms is an optimization target, not a substitute for the full latency/equivalence gate.',
        procedure='Both required measurement passes form one preflight; score once with both completed, no tuning or reruns. On a failed preliminary regression or integrity/IPC fault stop without dispatch. Live config/registration may exist only after all gates pass.',
        gates=list(GATES)))


def native():
    from ast import Assign,Name,Constant,parse
    p=HERE/'s2c_fast_pose_reader_v3.py'
    pins=[s.value.value for s in parse(p.read_text(encoding='ascii')).body if isinstance(s,Assign) and
          any(isinstance(t,Name) and t.id=='DLL_SHA256' for t in s.targets) and isinstance(s.value,Constant)]
    assert len(pins)==1;checked(DLL,pins[0])
    return dict(dll=DLL.as_posix(),dll_sha256=pins[0],source=key(CPP),source_sha256=sha(CPP))


def verify(pre):
    s=read(checked(START,pre['started_sha256']));checked(PLAN,s['plan'])
    assert historical()==read(PLAN)['history']
    for n,h in s['sources'].items():checked(ROOT/n,h)
    for p in (REG,COV,LEARN):checked(p,s['regressions'][key(p)])
    assert native()==read(checked(NATIVE,s['native_binding']))['binding']
    for n,h in pre['evidence'].items():checked(ROOT/n,h)
    assert set(pre['gates'])==set(GATES) and pre['passed']==all(v is True for v in pre['gates'].values())


def register():
    start('register');pre=read(PRE);verify(pre);assert pre['passed'] is True
    assert not any(p.exists() for p in (STORE,PROTO,OUT/'registration.json',OUT/'live_started.json'))
    old=read(v1.PROTO)
    put(PROTO,dict(old,stage='S2-C v3',jobs=matrix(),preflight_sha256=sha(PRE),previous_delivery=PARENT_SHA,
        native=native(),precision=read(PLAN)['precision'],attempts=1))
    put(OUT/'registration.json',dict(protocol=sha(PROTO),preflight=sha(PRE),parent=PARENT_SHA,deployment=sha(DEPLOY),native=native()))
    STORE.mkdir()


def require_live():
    if not (PRE.is_file() and PROTO.is_file() and (OUT/'registration.json').is_file()):raise PermissionError('no live authorization')
    reg=read(OUT/'registration.json');pre=read(checked(PRE,reg['preflight']));verify(pre);assert pre['passed'] is True
    j=read(checked(PROTO,reg['protocol']))
    assert reg['native']==native()==j['native'] and reg['deployment']==sha(DEPLOY) and j['jobs']==matrix() and j['preflight_sha256']==sha(PRE)


if __name__=='__main__':{'plan':plan,'register':register}[sys.argv[1]]()
