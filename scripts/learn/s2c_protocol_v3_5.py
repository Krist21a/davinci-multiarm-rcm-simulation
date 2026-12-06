"""S2-C v3.5. Directed optical replay and a separate write-once live authorization."""
import json
import os
from pathlib import Path
import subprocess
import sys

import s2c_protocol_v3_4 as prior
import s2c_protocol_v3_3 as kernel
import s2u3a_io_v1 as data
from s2c_protocol_v3_3 import A1,ASSETS,B1,D,DEPLOY,EXT,HEAD,HERE,PORT,ROOT,SAFE,bind,checked,key,locks,native,put,read,sha,v1,v2

PARENT=prior.OUT/'delivery_manifest.json'
PARENT_SHA='6988dced861ec542a8f308d57e80f23186e8f3232a69cd84eb28b697d7ac5059'
OUT=D.with_name('s2c_closed_loop_v3_5')
STORE=EXT/'markerless_stage2_s2c_v3_5'
PROTO=ROOT/'config/learn/markerless_stage2_s2c_v3_5.json'
REG,COV,LEARN=[SAFE/(s+'_markerless_stage2_s2c_v3_5.json') for s in ('regressions','fsm_unit_coverage','learning_tests')]
PLAN,START,PRE,READY,SMOKE=[OUT/(n+'_v3_5.json') for n in ('preflight_plan','preflight_started','preflight_offline','directed_optical','zero_data_smoke')]
NATIVE=OUT/'native_binding_v3_5.json'
TASK=ROOT/'scripts/task/run_stage2_s2c_closed_loop_v3_5.py'
FSM=TASK.with_name('s2c_optical_fsm_v3_5.py')
TEST=ROOT/'scripts/tests/test_stage2_s2c_v3_5.py'
SOURCES=[Path(__file__),TASK,FSM,TEST,*[HERE/('s2c_'+n+'_v3_5.py') for n in
    ('online_perception','preflight','preflight_worker','smoke','score','episode_score')],*prior.SOURCES]
GATES=('frozen_assets','smoke','main_regression','learning_regression','passive_active_hold','alignment_prior','sleep_wake_work')
META=[ROOT/'config/instruments'/n for n in ('rcm_config.json','420179.json','roles.json')]


def matrix():
    return [dict(job,seed=i,appearance_seed=i,rgbd_seed_base=512*i) for i,job in enumerate(prior.matrix(),255000)]


class Boundary(v2.Boundary):
    _base=bind(v2.Boundary.__call__,OUT=OUT,STORE=STORE,PROTO=PROTO,REG=REG,COV=COV,LEARN=LEARN,
               PLAN=PLAN,START=START,PRE=PRE,READY=READY,RECORDS=READY)
    def __init__(self,mode):
        super().__init__('plan' if mode=='smoke' else mode)
        self.mode=mode;self.allowed.add(kernel.DLL)
        if mode!='smoke':self.allowed.update((kernel.prior.DLL,locks.DLL))
    def resolve(self,s):
        if self.mode!='offline' or s!='D2_val':raise PermissionError('split denied')
        return s
    def __call__(self,event,args):
        if event in ('open','os.listdir','os.scandir','os.mkdir') and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.path.abspath(os.fsdecode(args[0])))
            if (self.mode=='offline' and event=='open' and p in self.allowed and
                not args[2]&(os.O_CREAT|os.O_TRUNC|os.O_RDWR|os.O_WRONLY|os.O_APPEND) and
                (p.is_relative_to(data.D/'D2_val') or p.is_relative_to(data.DATA/'D2_val'))):
                return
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
    p=read(checked(prior.PRE,'d320816b04ea0ba4c7002bd859366fb5317afd54cfb0c0f1c5c993ab184fe60b'))
    assert len(p['gates'])==8 and p['passed'] and all(v is True for v in p['gates'].values())
    return dict(h,v3_4_delivery=PARENT_SHA,v3_4_preflight=sha(prior.PRE),v3_4_files=len(m['sha256']),v3_4_external_manifest_entries=len(m['online_external_sha256']))


def check_wakes(rows):
    assert len(rows)==4 and all(type(r.get('wake_ack')) is dict and set(r['wake_ack'])=={'awake'} and
        r['wake_ack']['awake'] is True for r in rows)


def record_smoke(s):
    check_wakes(s['channels'])
    bind(prior.record_smoke,OUT=OUT,PROTO=PROTO,STORE=STORE,REG=REG,COV=COV,LEARN=LEARN,SOURCES=SOURCES,SMOKE=SMOKE)(s)


def require_smoke():
    bind(prior.require_smoke,SMOKE=SMOKE,SOURCES=SOURCES)()
    check_wakes(read(SMOKE)['channels'])


def plan():
    start('plan');require_smoke();history=historical()
    assert set(OUT.iterdir())=={SMOKE} and not any(p.exists() for p in (STORE,PROTO))
    for p in (REG,LEARN):
        a=read(p);assert a['success'] and a['tests_run']>0 and not any(a[k] for k in ('failures','errors','skipped'))
    ids=read(LEARN)['tests']
    assert [x for x in ids if not x.startswith('test_stage2_s2c_v3_5.')]==read(prior.LEARN)['tests']
    assert any(x.startswith('test_stage2_s2c_v3_5.') for x in ids)
    put(NATIVE,dict(binding=native(),compiled=False,from_manifest=PARENT_SHA))
    put(PLAN,dict(stage='S2-C v3.5 directed preflight ONLY',history=history,head=HEAD,gates=list(GATES),
        smoke=sha(SMOKE),native=native(),precision=read(prior.PLAN)['precision'],inputs={key(p):sha(p) for p in META},
        frozen='No new 1405-frame performance/equivalence claim. Original DLL/source, strict slit paths and deployment remain pinned.',
        hold='ep4 shutter 024 and ep9 shutter 027 at 7mm, after committing actual 000/001 HOLD references in independent workers. Replay original packet then generate precisely one stationary next-seed depth from native_depth on the same RGB/rays; verify original regeneration. Require actual first negative veto, chronological two timely compatible optical reads, exactly confirm->complete, zero commands. Same first read after one active update must reject. No duplicate receipt or replacement noise draw.',
        prior='ep6 shutters 023..033 and ep2 013..016 inclusive. Rebuild reference using shutter 002. Only a signed nonconflicting same-cut historical READ with no intervening close can bind the prior. Require every replay timely, valid same-shutter bilateral prior chart, rounded prefix and exact material anchor, no successive world-front longitudinal jump >0.80mm (along previous chart direction). Retain direct_lips, direct mm, old chart and raw reasons for audit. Not a new READ or a target certificate.',
        cold='20 ordered D2_val manifest episodes 00000..00019; first work_closed_entrance in each, preceding loaded_ref, native HD noisy RGB-D using registered sigma/seed. In one warmed timing worker only, bind episode image reference, idle >=0.800s, issue ONE zero CUDA wake and sync, start wall immediately before SHM writes, do one full WORK. No retries, discards or second benchmark. Record wall/observer/CUDA split/wake and packet-ready (post-idle) to reply. All 20 finite full WORK, CUDA p95 <40ms; post-wake wall p95 <=130ms; reject late credentials and include them in distributions. No P-state assertion from latency alone.',
        live='255000..255009 once, same cases/bands. No holdouts. Each physical shutter is counted. Single-shutter 200 ms contract includes whole noisy-packet-ready through wake and reply for permits, as well as separate post-wake wall. No open reshoots, hard total 3 at eligible closed pauses. No prior cancels independent entrance, open or READ conflict veto.',jobs=matrix()))


def verify(pre):
    require_smoke()
    locks_check=bind(locks.verify,START=START,PLAN=PLAN,historical=historical,native=native,REG=REG,COV=COV,LEARN=LEARN,NATIVE=NATIVE,GATES=GATES)
    locks_check(pre)
    for n,d in read(PLAN)['inputs'].items():checked(ROOT/n,d)


def register():
    start('register');pre=read(PRE);verify(pre);assert pre['passed'] is True
    assert not any(p.exists() for p in (STORE,PROTO,OUT/'registration.json',OUT/'live_started.json'))
    put(PROTO,dict(read(prior.PROTO),stage='S2-C v3.5',jobs=matrix(),preflight_sha256=sha(PRE),previous_delivery=PARENT_SHA,
        smoke_sha256=sha(SMOKE),native=native(),attempts=1,alignment='Calibrated optical in-plane axis search 0,+/-.5,..,+/-15. Prefer >=1.8deg, require >=1.5deg; seam-directed advance and same-shutter sweep. No truth axes.',
        view="Frozen s2c_markerless_view_v2: 0 < depth < .55*bank_depth, same exclusion masks, 18px tracking / 64px margin / 10px clearance / 1.25deg correction / <=3 updates. HOLD canonical WORK and READ canonical REVIEW.",
        timing=read(PLAN)['live'],support=read(prior.PROTO)['support']+' Two fresh nonpositive-slack optical confirmations permit zero-pull completion only before any active updates; never a pull permit. Frozen active branch still needs two in_band confirmations.',
        review=read(prior.PROTO)['review']+' Fresh real bilateral WORK banks use same-cut review to anchor the chart, never a progress certificate. Raw lengths retained; closed_alignment alone need not use direct lips as length veto.',
        advance='Closed alignment proven jaw/hinge orientation for advancement along optical d. Fresh open alignment/independent .80mm conflict/sweep guards before closure.'))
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
             "{$_.CommandLine -match 's2c_online_perception_v3_5\\.py|s2c_preflight_worker_v3_5\\.py'} | ForEach-Object {$_.ProcessId})")
        remain=json.loads(subprocess.check_output(['powershell.exe','-NoProfile','-Command',cmd],text=True))
        pids=pid_list();ports={str(i):not port_open(i) for i in (PORT,PORT+20)}
        clean=not remain and not pids and all(ports.values()) and r['observer_exited'] and r['simulator_exited'] and r['ports_free']
        integrity=r['strict'] and r.get('unauthorized')==0 and r['outcome'] not in ('contamination','infrastructure_error','cleanup_error') and 'marker readback veto' not in str(r.get('error')) and all(
            f['palette']=={'ink_px':0,'marker_colour_px':0} and f['no_staged_markers'] and set(f['hidden'])=={'psm1','psm2','psm3'} and all(x[1]==0 for x in f['hidden'].values()) for f in r['frames'])
        put(STORE/job['id']/'cleanup_v3_5.json',dict(clean=clean,integrity=integrity,observer_pids=remain,simulator_pids=pids,ports_free=ports,episode_sha256=sha(STORE/job['id']/'episode.json')))
        if not (clean and integrity):raise RuntimeError('live isolation/cleanup hard stop: '+job['id'])
        return r
    return once


if __name__=='__main__':{'plan':plan,'register':register}[sys.argv[1]]()
