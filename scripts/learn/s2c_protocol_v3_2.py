"""S2-C v3.2 write-once evidence and independent offline/live authorization."""
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import s2c_protocol_v3_1 as prior
from s2c_protocol_v3_1 import A1,ASSETS,B1,D,DEPLOY,EXT,HEAD,HERE,PORT,ROOT,SAFE,bind,checked,data,key,matrix,put,read,sha,v1,v2

PARENT=prior.OUT/'delivery_manifest.json'
PARENT_SHA='b57bff7369a2b8789a0dfc0bde9a1f9ff164d9297660f37ee7b688158bd29d43'
OUT=D.with_name('s2c_closed_loop_v3_2')
STORE=EXT/'markerless_stage2_s2c_v3_2'
PROTO=ROOT/'config/learn/markerless_stage2_s2c_v3_2.json'
REG,COV,LEARN=[SAFE/(s+'_markerless_stage2_s2c_v3_2.json') for s in ('regressions','fsm_unit_coverage','learning_tests')]
PLAN=OUT/'preflight_plan_v3_2.json'
START=OUT/'preflight_started_v3_2.json'
PRE=OUT/'preflight_offline_v3_2.json'
READY=OUT/'ready_predictions_v3_2.json'
TIME=OUT/'timing_frames_v3_2.json'
PAIR=OUT/'equivalence_frames_v3_2.json'
EDGE=OUT/'four_boundary_frames_v3_2.json'
CASES=((21,13),(52,16),(74,5),(75,6))
SMOKE=OUT/'zero_data_smoke_v3_2.json'
NATIVE=OUT/'native_binding_v3_2.json'
DLL=EXT/'s2c_pose_kernels_v3_2.dll'
CPP=HERE/'s2c_pose_kernels_v3_2.cpp'
TASK=ROOT/'scripts/task/run_stage2_s2c_closed_loop_v3_2.py'
TEST=ROOT/'scripts/tests/test_stage2_s2c_v3_2.py'
SOURCES=[Path(__file__),CPP,TASK,TEST,*[HERE/('s2c_'+k+'_v3_2.py') for k in
    ('preflight','preflight_worker','smoke','score','online_perception','fast_pose_reader')],*prior.SOURCES]
GATES=(*prior.GATES,'four_frame_seeds')


class Boundary(v2.Boundary):
    _base=bind(v2.Boundary.__call__,OUT=OUT,STORE=STORE,PROTO=PROTO,REG=REG,COV=COV,LEARN=LEARN,
        PLAN=PLAN,START=START,PRE=PRE,READY=READY,RECORDS=TIME)
    def __init__(self,mode):
        super().__init__('plan' if mode=='smoke' else mode)
        self.mode=mode;self.allowed.add(DLL)
        if mode!='smoke':self.allowed.add(prior.DLL)
    def __call__(self,event,args):
        if event in ('open','os.listdir','os.scandir','os.mkdir') and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.path.abspath(os.fsdecode(args[0])))
            if self.mode=='smoke':
                if event=='os.mkdir' and p==OUT or event=='open' and args[2]&os.O_EXCL and p==SMOKE:return
                if p.is_relative_to(ROOT/'validation') and p!=DEPLOY:raise PermissionError('zero-data smoke: no study evidence')
            if event=='open' and args[2]&os.O_EXCL and (self.mode=='offline' and p in (PAIR,EDGE) or self.mode=='plan' and p==NATIVE):
                return
        self._base(event,args)


def start(mode):
    assert __debug__ and sys.flags.dont_write_bytecode
    g=Boundary(mode);sys.addaudithook(g);return g


def native():
    src=HERE/'s2c_fast_pose_reader_v3_2.py'
    pins=[s.value.value for s in ast.parse(src.read_text(encoding='ascii')).body if isinstance(s,ast.Assign) and
          any(isinstance(t,ast.Name) and t.id=='DLL_SHA256' for t in s.targets) and isinstance(s.value,ast.Constant)]
    assert len(pins)==1;checked(DLL,pins[0])
    return dict(dll=DLL.as_posix(),dll_sha256=pins[0],source=key(CPP),source_sha256=sha(CPP))


def historical():
    m=read(checked(PARENT,PARENT_SHA));h=prior.historical()
    assert m['historical']==h and m['native']==prior.native() and m['head']==HEAD
    for n,d in m['sha256'].items():checked(ROOT/n,d)
    assert m['status']=='OFFLINE_PREFLIGHT_HARD_STOP' and not prior.PROTO.exists() and not prior.STORE.exists()
    return dict(h,v3_1_delivery=PARENT_SHA,v3_1_artifacts=len(m['sha256']))


def record_smoke(s):
    prior.check_smoke(s)
    assert not any(p.exists() for p in (OUT,PROTO,STORE,REG,COV,LEARN))
    for row in s['channels']:
        if row['mode'] in ('live','timing'):
            work=next(r['response'] for r in row['responses'] if r['state']=='WORK' and r['kind']=='observation')
            assert work['kernel_ms']['refine_fallback_calls']==work['kernel_ms']['refine_calls']==0
    OUT.mkdir()
    put(SMOKE,dict(s,sources={key(p):sha(p) for p in SOURCES},native=native(),deployment_sha256=sha(DEPLOY)))


require_smoke=bind(prior.require_smoke,SMOKE=SMOKE,SOURCES=SOURCES,native=native)


def plan():
    start('plan');require_smoke();h=historical()
    assert set(OUT.iterdir())=={SMOKE} and not any(p.exists() for p in (STORE,PROTO,REG,COV,LEARN))
    cc=shutil.which('g++');put(NATIVE,dict(binding=native(),original_dll=prior.native(),compiler=subprocess.check_output([cc,'--version'],text=True).splitlines()[0],
        build_flags=['-O3','-std=c++17','-shared','-static-libstdc++','-static-libgcc']))
    put(PLAN,dict(read(prior.PLAN),stage='S2-C v3.2 offline preflight ONLY',history=h,parent_delivery=PARENT_SHA,
        original_plan_sha256=sha(prior.PLAN),smoke_sha256=sha(SMOKE),native=native(),gates=list(GATES),
        change='Native seed: 1/sqrt(1+r*r) IRLS curvature, unchanged gradient and objective, <=120 evaluations, only strict interior convergence. Only status 0 invokes the original frozen scipy refine_seed. No routing by frame, appearance, or episode.',
        preliminary=dict(frames=list(CASES),purpose='Before the full loops, test each actual seed on identical arguments against frozen TRF. Require nonempty seed samples in each, zero lost frozen solutions and exactly the frozen result on every fallback. Record downstream decisions for diagnosis; full acceptance/reason/geometry gates use the independent 1405 frame pass. No tuning, no retries.'),
        fallback='Native seed fallback count and fraction over all actual seed callbacks in the timing pass, including refs/refusals/timeouts; distinct from full-field fallback which must equal zero.',
        procedure='Source/hash freeze after zero-data ready/timing/pair/live smoke. Fresh dual regressions. One four-frame seed audit then one disjoint timing pass and one paired pass: do not use directed measurements in the timing denominator. Live only after every gate is green.'))


def verify(pre):
    require_smoke();assert read(PLAN)['smoke_sha256']==sha(SMOKE)
    bind(prior.frozen.verify,START=START,PLAN=PLAN,historical=historical,native=native,REG=REG,COV=COV,LEARN=LEARN,NATIVE=NATIVE,GATES=GATES)(pre)


def register():
    start('register');pre=read(PRE);verify(pre);assert pre['passed'] is True
    assert not any(p.exists() for p in (STORE,PROTO,OUT/'registration.json',OUT/'live_started.json'))
    put(PROTO,dict(read(v1.PROTO),stage='S2-C v3.2',jobs=matrix(),preflight_sha256=sha(PRE),previous_delivery=PARENT_SHA,
        smoke_sha256=sha(SMOKE),native=native(),precision=read(PLAN)['precision'],attempts=1))
    put(OUT/'registration.json',dict(protocol=sha(PROTO),preflight=sha(PRE),smoke=sha(SMOKE),parent=PARENT_SHA,deployment=sha(DEPLOY),native=native()))
    STORE.mkdir()


require_live=bind(prior.frozen.require_live,PRE=PRE,PROTO=PROTO,OUT=OUT,verify=verify,native=native)


def monitored(episode):
    def once(job,binding):
        from diag_stage2_world_b_bounds_v1 import pid_list
        from throughput_probe import port_open
        r=episode(job,binding)
        # On Windows the venv launcher and interpreter are separate processes.
        cmd=("ConvertTo-Json -Compress -InputObject @(Get-CimInstance Win32_Process -ErrorAction Stop "
             "-Filter \"Name='python.exe' OR Name='pythonw.exe'\" | Where-Object "
             "{$_.CommandLine -match 's2c_online_perception_v3_2\\.py|s2c_preflight_worker_v3_2\\.py'} "
             "| ForEach-Object {$_.ProcessId})")
        remaining=json.loads(subprocess.check_output(['powershell.exe','-NoProfile','-Command',cmd],text=True))
        pids=pid_list();ports={str(p):not port_open(p) for p in (PORT,PORT+20)}
        marker_guard=all(f['palette']=={'ink_px':0,'marker_colour_px':0} and f['no_staged_markers'] and
            set(f['hidden'])=={'psm1','psm2','psm3'} and all(x[1]==0 for x in f['hidden'].values()) for f in r['frames'])
        integrity=r['strict'] and r.get('unauthorized')==0 and marker_guard and r['outcome'] not in (
            'contamination','infrastructure_error','cleanup_error') and 'marker readback veto' not in str(r.get('error'))
        clean=not remaining and not pids and all(ports.values()) and r['observer_exited'] and r['simulator_exited'] and r['ports_free']
        put(STORE/job['id']/'cleanup_v3_2.json',dict(job=job['id'],ports_free=ports,observer_pids=remaining,
            simulator_pids=pids,integrity=integrity,clean=clean,episode_sha256=sha(STORE/job['id']/'episode.json')))
        if not (integrity and clean):raise RuntimeError('live isolation/infrastructure/cleanup stop: '+job['id'])
        return r
    return once


if __name__=='__main__':{'plan':plan,'register':register}[sys.argv[1]]()
