"""S2-C v3.4. Directed optical replay and a separate write-once live authorization."""
import json
import os
from pathlib import Path
import subprocess
import sys

import s2c_protocol_v3_3 as prior
from s2c_protocol_v3_3 import A1,ASSETS,B1,D,DEPLOY,EXT,HEAD,HERE,PORT,ROOT,SAFE,bind,checked,key,locks,native,put,read,sha,v1,v2

PARENT=prior.OUT/'delivery_manifest.json'
PARENT_SHA='b3d5c6078d49c9956601be5359fbcf2d362caaaf96e0943bd3e13bbdb640b022'
OUT=D.with_name('s2c_closed_loop_v3_4')
STORE=EXT/'markerless_stage2_s2c_v3_4'
PROTO=ROOT/'config/learn/markerless_stage2_s2c_v3_4.json'
REG,COV,LEARN=[SAFE/(s+'_markerless_stage2_s2c_v3_4.json') for s in ('regressions','fsm_unit_coverage','learning_tests')]
PLAN,START,PRE,READY,SMOKE=[OUT/(n+'_v3_4.json') for n in ('preflight_plan','preflight_started','preflight_offline','directed_optical','zero_data_smoke')]
NATIVE=OUT/'native_binding_v3_4.json'
TASK=ROOT/'scripts/task/run_stage2_s2c_closed_loop_v3_4.py'
FSM=TASK.with_name('s2c_optical_fsm_v3_4.py')
TEST=ROOT/'scripts/tests/test_stage2_s2c_v3_4.py'
SOURCES=[Path(__file__),TASK,FSM,TEST,*[HERE/('s2c_'+n+'_v3_4.py') for n in
    ('online_perception','preflight','preflight_worker','smoke','score','episode_score')],*prior.SOURCES]
GATES=('frozen_v3_3','smoke','main_regression','learning_regression','ready_inplane','alignment_prior','guide_path','read_unknown')
META=[ROOT/'config/instruments'/n for n in ('rcm_config.json','420179.json','roles.json')]


def matrix():
    return [dict(job,seed=i,appearance_seed=i,rgbd_seed_base=512*i) for i,job in enumerate(prior.matrix(),254000)]


class Boundary(v2.Boundary):
    _base=bind(v2.Boundary.__call__,OUT=OUT,STORE=STORE,PROTO=PROTO,REG=REG,COV=COV,LEARN=LEARN,
               PLAN=PLAN,START=START,PRE=PRE,READY=READY,RECORDS=READY)
    def __init__(self,mode):
        super().__init__('plan' if mode=='smoke' else mode)
        self.mode=mode;self.allowed.add(prior.DLL)
        if mode!='smoke':self.allowed.update((prior.prior.DLL,locks.DLL))
    def resolve(self,s):raise PermissionError('v3.4 has no dataset split capability')
    def __call__(self,event,args):
        if event in ('open','os.listdir','os.scandir','os.mkdir') and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.path.abspath(os.fsdecode(args[0])))
            if self.mode=='smoke':
                if event=='os.mkdir' and p==OUT or event=='open' and args[2]&os.O_EXCL and p==SMOKE:return
                if p.is_relative_to(ROOT/'validation') and p!=DEPLOY:raise PermissionError('zero data only')
            if self.mode=='plan' and event=='open' and args[2]&os.O_EXCL and p==NATIVE:return
        self._base(event,args)


def start(mode):
    assert __debug__ and sys.flags.dont_write_bytecode
    g=Boundary(mode);sys.addaudithook(g);return g


def historical():
    m=read(checked(PARENT,PARENT_SHA));h=prior.historical()
    assert m['historical']==h and m['head']==HEAD and m['native']==native() and m['status']=='ONLINE_HARD_STOP'
    for n,d in m['sha256'].items():checked(ROOT/n,d)
    p=read(checked(prior.PRE,'9bcef15a82c7112ba05e7830fe5eadc9d99592d22c866a94aaed7bf6eb3688d5'))
    assert len(p['gates'])==11 and p['passed'] and all(v is True for v in p['gates'].values())
    return dict(h,v3_3_delivery=PARENT_SHA,v3_3_preflight=sha(prior.PRE),v3_3_files=len(m['sha256']),v3_3_external_manifest_entries=len(m['online_external_sha256']))


record_smoke=bind(prior.record_smoke,OUT=OUT,PROTO=PROTO,STORE=STORE,REG=REG,COV=COV,LEARN=LEARN,SOURCES=SOURCES,SMOKE=SMOKE)
require_smoke=bind(prior.require_smoke,SMOKE=SMOKE,SOURCES=SOURCES)


def plan():
    start('plan');require_smoke();history=historical()
    assert set(OUT.iterdir())=={SMOKE} and not any(p.exists() for p in (STORE,PROTO))
    for p in (REG,LEARN):
        a=read(p);assert a['success'] and a['tests_run']>0 and not any(a[k] for k in ('failures','errors','skipped'))
    ids=read(LEARN)['tests']
    assert [x for x in ids if not x.startswith('test_stage2_s2c_v3_4.')]==read(prior.LEARN)['tests']
    assert any(x.startswith('test_stage2_s2c_v3_4.') for x in ids)
    put(NATIVE,dict(binding=native(),compiled=False,from_manifest=PARENT_SHA))
    put(PLAN,dict(stage='S2-C v3.4 directed preflight ONLY',history=history,head=HEAD,gates=list(GATES),
        smoke=sha(SMOKE),native=native(),precision=read(prior.PLAN)['precision'],inputs={key(p):sha(p) for p in META},
        frozen='Reuse v3.3 1405-frame measurements, not new v3.4 timing/equivalence.',
        ready='10 independent sealed first shutters: require timely in_band and valid optical staging. Run same live FK/IK on each at ready_q; reserve >=1.8 degrees, max row0 error <=1.5mm against material midpoint cols11:13. All optical output immutable before any scoring_000 load.',
        prior='ep0/1/3/4 in independent processes: rebuild committed WORK ref from shutter 002, bind zero only from timely signed UNCUT at 003, same cut state, and score WORK shutter 005. Require 4 timely charts.',
        guide='Independent geometry audit only, ep0/5/6/7: material centres cols11:13, local wide chord 1:22, longitudinal centred finite difference (one sided at row0), orthogonal axes. Piecewise linear seam sampled at each quarter row from 0 to 9 inclusive (37 sites per guide, incl all 10 row centres); seed from previous successful q starting at ready_q. All 148 require >=1.8deg. Not an optical control signal or continuous collision proof.',
        read_unknown='ep2 shutter 003: original noisy packet, then <=2 draws regenerating depth from sealed native_depth with frozen stream_rgbd (original RGB unchanged). Exactly recorded seed+1,+2, 1-tick identities, same camera, initial UNCUT reference protocol. First non-UNKNOWN or conflict or timeout terminates. Record every exposure; require actual initial UNKNOWN, recovered timely UNCUT and zero false targets. No seed search.',
        live='254000..254009 each once, same cases/bands; 1.5 deg hard reserve, prefer 1.8. Only nonconflicting stationary closed UNKNOWN may trigger up to two fresh shutters, max 3 total incl timeout replacement. All shutters scored. Old motion/precision/200ms gates otherwise unchanged.',jobs=matrix()))


def verify(pre):
    require_smoke()
    locks_check=bind(locks.verify,START=START,PLAN=PLAN,historical=historical,native=native,REG=REG,COV=COV,LEARN=LEARN,NATIVE=NATIVE,GATES=GATES)
    locks_check(pre)
    for n,d in read(PLAN)['inputs'].items():checked(ROOT/n,d)


def register():
    start('register');pre=read(PRE);verify(pre);assert pre['passed'] is True
    assert not any(p.exists() for p in (STORE,PROTO,OUT/'registration.json',OUT/'live_started.json'))
    put(PROTO,dict(read(prior.PROTO),stage='S2-C v3.4',jobs=matrix(),preflight_sha256=sha(PRE),previous_delivery=PARENT_SHA,
        smoke_sha256=sha(SMOKE),native=native(),attempts=1,alignment='Calibrated optical in-plane axis search 0,+/-.5,..,+/-15. Prefer >=1.8deg, require >=1.5deg; seam-directed advance and same-shutter sweep. No truth axes.',
        view="Frozen s2c_markerless_view_v2: 0 < depth < .55*bank_depth, same exclusion masks, 18px tracking / 64px margin / 10px clearance / 1.25deg correction / <=3 updates. HOLD canonical WORK and READ canonical REVIEW.",
        timing='200 ms full noisy packet ready to reply, all attempts included. One closed timeout replacement only on initial attempt. Stationary closed READ at bound review can separately replace a nonconflicting UNKNOWN; never more than three total at that pause. No retry on an open jaw, conflict or certificate. Log cause and fresh seed.',
        review=read(prior.PROTO)['review']+' Nonconflicting UNKNOWN only: stationary closed review may take at most two fresh independent shutters; total <=3 at pause; all scored. Fresh closed alignment and open gate alone may consume same-cut approved optical prior.'))
    put(OUT/'registration.json',dict(protocol=sha(PROTO),preflight=sha(PRE),smoke=sha(SMOKE),parent=PARENT_SHA,deployment=sha(DEPLOY),native=native()))
    STORE.mkdir()


require_live=bind(locks.require_live,PRE=PRE,PROTO=PROTO,OUT=OUT,verify=verify,native=native,matrix=matrix)


def monitored(episode):
    def once(job,binding):
        from diag_stage2_world_b_bounds_v1 import pid_list
        from throughput_probe import port_open
        r=episode(job,binding)
        cmd=("ConvertTo-Json -Compress -InputObject @(Get-CimInstance Win32_Process -ErrorAction Stop "
             "-Filter \"Name='python.exe' OR Name='pythonw.exe'\" | Where-Object "
             "{$_.CommandLine -match 's2c_online_perception_v3_4\\.py|s2c_preflight_worker_v3_4\\.py'} | ForEach-Object {$_.ProcessId})")
        remain=json.loads(subprocess.check_output(['powershell.exe','-NoProfile','-Command',cmd],text=True))
        pids=pid_list();ports={str(i):not port_open(i) for i in (PORT,PORT+20)}
        clean=not remain and not pids and all(ports.values()) and r['observer_exited'] and r['simulator_exited'] and r['ports_free']
        integrity=r['strict'] and r.get('unauthorized')==0 and r['outcome'] not in ('contamination','infrastructure_error','cleanup_error') and 'marker readback veto' not in str(r.get('error')) and all(
            f['palette']=={'ink_px':0,'marker_colour_px':0} and f['no_staged_markers'] and set(f['hidden'])=={'psm1','psm2','psm3'} and all(x[1]==0 for x in f['hidden'].values()) for f in r['frames'])
        put(STORE/job['id']/'cleanup_v3_4.json',dict(clean=clean,integrity=integrity,observer_pids=remain,simulator_pids=pids,ports_free=ports,episode_sha256=sha(STORE/job['id']/'episode.json')))
        if not (clean and integrity):raise RuntimeError('live isolation/cleanup hard stop: '+job['id'])
        return r
    return once


if __name__=='__main__':{'plan':plan,'register':register}[sys.argv[1]]()
