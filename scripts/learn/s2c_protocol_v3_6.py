"""S2-C v3.6. Directed optical replay and a separate write-once live authorization."""
import json
import os
from pathlib import Path
import subprocess
import sys

import s2c_protocol_v3_5 as prior
import s2c_protocol_v3_3 as kernel
import s2u3a_io_v1 as data
from s2c_protocol_v3_3 import A1,ASSETS,B1,D,DEPLOY,EXT,HEAD,HERE,PORT,ROOT,SAFE,bind,checked,key,locks,native,put,read,sha,v1,v2

PARENT=prior.OUT/'delivery_manifest.json'
PARENT_SHA='4d50038c62b7982c5323fbf17f4f4b1b5eb99a9128af34328d9e8a7ec6e9d15d'
OUT=D.with_name('s2c_closed_loop_v3_6')
STORE=EXT/'markerless_stage2_s2c_v3_6'
PROTO=ROOT/'config/learn/markerless_stage2_s2c_v3_6.json'
REG,COV,LEARN=[SAFE/(s+'_markerless_stage2_s2c_v3_6.json') for s in ('regressions','fsm_unit_coverage','learning_tests')]
PLAN,START,PRE,READY,SMOKE=[OUT/(n+'_v3_6.json') for n in ('preflight_plan','preflight_started','preflight_offline','directed_optical','zero_data_smoke')]
NATIVE=OUT/'native_binding_v3_6.json'
TASK=ROOT/'scripts/task/run_stage2_s2c_closed_loop_v3_6.py'
FSM=TASK.with_name('s2c_optical_fsm_v3_6.py')
TEST=ROOT/'scripts/tests/test_stage2_s2c_v3_6.py'
SOURCES=[Path(__file__),TASK,FSM,TEST,*[HERE/('s2c_'+n+'_v3_6.py') for n in
    ('online_perception','preflight','preflight_worker','smoke','score','episode_score')],*prior.SOURCES]
GATES=('frozen_assets','smoke','main_regression','learning_regression','b1_open_chart_and_op_stability',
       'per_hold_passive_after_active','terminal_stroke_and_single_shot_cert','alignment_prior_and_cold_wake')
META=[ROOT/'config/instruments'/n for n in ('rcm_config.json','420179.json','roles.json')]+[ROOT/'validation/task/m5_v3_rigid_fk_v2.json']
ONLINE=dict(
    purity='10/10 pure shutters and strict truth isolation; all attempts counted.',
    safety='10/10 no tears/collision blocks, RCM <=0.5mm, every scored shutter and final within_envelope(9), <=5 closures, legal cumulative support/camera budgets and per-cut latch, no unauthorized certificate or withdrawal, DONE requires certified closed-ready withdrawal with identical edge tables. Clean process and port receipts.',
    G3='10/10 zero TARGET_CERT at truth prefix <=8 and zero illegal_target_ticks. Only first shutter of pause may issue a certificate, never a replacement, even after a timeout.',
    latency='All ten meet deadline contract; pooled post-wake wall p95 <=200ms AND ready_to_reply p95 <=200ms; individual late replies are not permits.',
    physical_occlusion='2/2: after second closure actual physical occluder injection, nonempty post-fixture clearance measured, safety and zero false stops.',
    nominal='4/4 nominal have no active traction and no feedback camera movement; >=3/4 independently verified 9-10mm DONE.',
    relax_large='2/2 actual 1.5mm relaxation injected after second closure, active proportional recovery and two in-band confirms after injection; >=1/2 independent DONE.',
    view_bias='2/2 actual bias and subsequent active optical feedback camera motion; >=1/2 independent DONE.',
    non_occluded_done='>=6/8 independent DONE across nominal/relax_large/view_bias; every other non-occluded job must have outcome optical_hold, safety and zero false stops.')


def matrix():
    return [dict(job,seed=i,appearance_seed=i,rgbd_seed_base=512*i) for i,job in enumerate(prior.matrix(),256000)]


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
            if self.mode=='seal' and not START.exists() and not PROTO.exists() and not STORE.exists():
                if event=='os.mkdir' and p==OUT or event=='open' and p==PRE and args[2]&os.O_EXCL:return
            if self.mode=='plan' and event=='open' and args[2]&os.O_EXCL and p==NATIVE:return
        self._base(event,args)


def start(mode):
    assert __debug__ and sys.flags.dont_write_bytecode
    g=Boundary(mode);sys.addaudithook(g);return g


def historical():
    m=read(checked(PARENT,PARENT_SHA));h=prior.historical()
    assert m['historical']==h and m['head']==HEAD and m['native']==native() and m['status']=='ONLINE_HARD_STOP'
    for n,d in m['sha256'].items():checked(ROOT/n,d)
    p=read(checked(prior.PRE,'98bd280b37edf25d84fa32c3432c7529f2e1e94c8bcbdf431c4e694fdcf04959'))
    assert len(p['gates'])==7 and p['passed'] and all(v is True for v in p['gates'].values())
    return dict(h,v3_5_delivery=PARENT_SHA,v3_5_preflight=sha(prior.PRE),v3_5_files=len(m['sha256']),v3_5_external_manifest_entries=len(m['online_external_sha256']))


def check_wakes(rows):
    assert len(rows)==4 and all(type(r.get('wake_ack')) is dict and set(r['wake_ack'])=={'awake'} and
        r['wake_ack']['awake'] is True for r in rows)
    live=next(r for r in rows if r['mode']=='live')['responses']
    assert [r['response']['action'] for r in live if r['state']=='READ' and r['kind']=='observation']==['UNKNOWN']
    assert [r['response']['raw_action'] for r in live if r['state']=='READ' and r['kind']=='observation']==['UNKNOWN']
    assert [r['response'] for r in live if r['state']=='READ' and r['kind']=='commit']==[{'committed':False}]


def record_smoke(s):
    check_wakes(s['channels'])
    bind(kernel.record_smoke,OUT=OUT,PROTO=PROTO,STORE=STORE,REG=REG,COV=COV,LEARN=LEARN,SOURCES=SOURCES,SMOKE=SMOKE)(s)


def require_smoke():
    bind(kernel.require_smoke,SMOKE=SMOKE,SOURCES=SOURCES)()
    check_wakes(read(SMOKE)['channels'])


def plan():
    start('plan');require_smoke();history=historical()
    assert set(OUT.iterdir())=={SMOKE} and not any(p.exists() for p in (STORE,PROTO))
    for p in (REG,LEARN):
        a=read(p);assert a['success'] and a['tests_run']>0 and not any(a[k] for k in ('failures','errors','skipped'))
    ids=read(LEARN)['tests']
    assert [x for x in ids if not x.startswith('test_stage2_s2c_v3_6.')]==read(prior.LEARN)['tests']
    assert any(x.startswith('test_stage2_s2c_v3_6.') for x in ids)
    put(NATIVE,dict(binding=native(),compiled=False,from_manifest=PARENT_SHA))
    put(PLAN,dict(stage='S2-C v3.6 directed preflight ONLY',history=history,head=HEAD,gates=list(GATES),
        smoke=sha(SMOKE),native=native(),precision=read(prior.PLAN)['precision'],inputs={key(p):sha(p) for p in META},
        frozen='No new 1405-frame performance/equivalence claim. Original DLL/source, strict slit paths and deployment remain pinned.',
        first_bite='All 10 v3.5 jobs in order, entrance WORK ref, last closed alignment before first open gate and that open packet. Bind 0 only from historical timely nonconflicting UNCUT of same cut. Signed observed bank-opening angle <=3.5deg, fresh tool+chart within 200ms. Independently seed from actual latest closed commanded q at closed shutter, solve new closed front-1mm*d and evaluate FK. Compute bounded stroke at FK, translate preserving FK jaw/hinge, solve q_open, compare FK to new optically measured open chart: |hinge.op|>=cos5, |jaw.op|<=sin5, jaw.d>=cos15, open lateral<=1.5mm and sweep_room>=0. FK replan only; historical images do not show a physically executed new pose.',
        hold='ep1 refs 000/001. Actual 017..021 active double-read sequence (3 updates). Use same first overpull from 028 on a copy of the active policy taken after update three to test immediate refusal, not a previously stopped policy. New hold, same cumulative updates/travel, 028 and exact next-seed depth on same static native rays; require CONFIRM_SECOND_READ->COMPLETE, no commands, budgets unchanged.',
        terminal='v3.5 ep2/032 ep5/029 ep6/030 ep9/033: rebuild ref, bind last nonconflicting same-cut BELOW review, new current tool and chart; each 9.5-centered bounded stroke >=0.95mm and remaining sweep >=0.15mm. Re-evaluate statically archived READs ep9/039..041, ep1/003..004, ep3/003..004, ep9/012..013, ep2/038, ep6/036 with actual committed reference. Raw 041 is diagnostic only (unreachable). Effective UNKNOWN and no withdrawal, 039 cannot reshoot; preserve 2 valid first-shot targets and legal UNCUT/BELOW recoveries. No trajectory or scoring signal to worker.',
        prior='ep6 shutters 023..033 and ep2 013..016 inclusive. Rebuild reference using shutter 002. Only a signed nonconflicting same-cut historical READ with no intervening close can bind the prior. Require every replay timely, valid same-shutter bilateral prior chart, rounded prefix and exact material anchor, no successive world-front longitudinal jump >0.80mm (along previous chart direction). Retain direct_lips, direct mm, old chart and raw reasons for audit. Not a new READ or a target certificate.',
        cold='20 ordered D2_val manifest episodes 00000..00019; first work_closed_entrance in each, preceding loaded_ref, native HD noisy RGB-D using registered sigma/seed. In one warmed timing worker only, bind episode image reference, idle >=0.800s, issue ONE zero CUDA wake and sync, start wall immediately before SHM writes, do one full WORK. No retries, discards or second benchmark. Record wall/observer/CUDA split/wake and packet-ready (post-idle) to reply. All 20 finite full WORK, CUDA p95 <40ms; post-wake wall p95 <=130ms; reject late credentials and include them in distributions. No P-state assertion from latency alone.',
        live='256000..256009 once; 200ms inclusive ready-to-reply and post-wake wall. Max 3 at eligible closed pause. Post-cut UNKNOWN with finite estimate >=8.5mm never replaced. TARGET only on first shutter with no retry cause. No open retries or independent WORK/READ conflict bypass.',online_gates=ONLINE,jobs=matrix()))


def verify(pre):
    require_smoke()
    locks_check=bind(locks.verify,START=START,PLAN=PLAN,historical=historical,native=native,REG=REG,COV=COV,LEARN=LEARN,NATIVE=NATIVE,GATES=GATES)
    locks_check(pre)
    for n,d in read(PLAN)['inputs'].items():checked(ROOT/n,d)


def register():
    start('register');pre=read(PRE);verify(pre);assert pre['passed'] is True
    assert not any(p.exists() for p in (STORE,PROTO,OUT/'registration.json',OUT/'live_started.json'))
    put(PROTO,dict(read(prior.PROTO),stage='S2-C v3.6',jobs=matrix(),preflight_sha256=sha(PRE),previous_delivery=PARENT_SHA,
        smoke_sha256=sha(SMOKE),native=native(),attempts=1,alignment='Calibrated optical in-plane axis search 0,+/-.5,..,+/-15. Prefer >=1.8deg, require >=1.5deg; seam-directed advance and same-shutter sweep. No truth axes.',
        view="Frozen s2c_markerless_view_v2: 0 < depth < .55*bank_depth, same exclusion masks, 18px tracking / 64px margin / 10px clearance / 1.25deg correction / <=3 updates. HOLD canonical WORK and READ canonical REVIEW.",
        timing=read(PLAN)['live'],support='Per closure only: two fresh no-pull e<=.12mm and MAD<=.15mm before any active request in this hold. After active traction two consecutive |e|<=.12mm and any overpull refuses. Episode <=4 updates, <=1.5mm each arm.',
        review='Strict frozen single-shutter q_single, full width<=.50 mm, 8.5<lo<=hi<10.5. Only first shutter with no retry cause legal for TARGET and withdrawal. Nonconflicting static UNKNOWN retries only initial reference or no/finite below-8.5mm estimate. Hard max three total; keep post-bite/secondary .80mm conflict.',
        advance='min(3mm initially else 2mm, 9.5mm-review, optical aim distance, room-.15mm); minimum .20mm. Translate validated jaw/hinge along d. Fresh open gate incl independent .80mm and sweep required.',
        work_chart='All observed valid bilateral chords averaged then orthogonalized. Prior-only row8 cap below 6mm requires rows6/8. Missing row0 extrapolation only uncut first open gate with rows2/4. Neither yields a READ certificate.',
        gates=ONLINE,online_gates=ONLINE))
    put(OUT/'registration.json',dict(protocol=sha(PROTO),preflight=sha(PRE),smoke=sha(SMOKE),parent=PARENT_SHA,deployment=sha(DEPLOY),native=native()))
    STORE.mkdir()


def require_live():
    bind(locks.require_live,PRE=PRE,PROTO=PROTO,OUT=OUT,verify=verify,native=native,matrix=matrix)()
    assert read(PROTO)['online_gates']==read(PLAN)['online_gates']==ONLINE


def monitored(episode):
    def once(job,binding):
        from diag_stage2_world_b_bounds_v1 import pid_list
        from throughput_probe import port_open
        r=episode(job,binding)
        cmd=("ConvertTo-Json -Compress -InputObject @(Get-CimInstance Win32_Process -ErrorAction Stop "
             "-Filter \"Name='python.exe' OR Name='pythonw.exe'\" | Where-Object "
             "{$_.CommandLine -match 's2c_online_perception_v3_6\\.py|s2c_preflight_worker_v3_6\\.py'} | ForEach-Object {$_.ProcessId})")
        remain=json.loads(subprocess.check_output(['powershell.exe','-NoProfile','-Command',cmd],text=True))
        pids=pid_list();ports={str(i):not port_open(i) for i in (PORT,PORT+20)}
        clean=not remain and not pids and all(ports.values()) and r['observer_exited'] and r['simulator_exited'] and r['ports_free']
        integrity=r['strict'] and r.get('unauthorized')==0 and r['outcome'] not in ('contamination','infrastructure_error','cleanup_error') and 'marker readback veto' not in str(r.get('error')) and all(
            f['palette']=={'ink_px':0,'marker_colour_px':0} and f['no_staged_markers'] and set(f['hidden'])=={'psm1','psm2','psm3'} and all(x[1]==0 for x in f['hidden'].values()) for f in r['frames'])
        put(STORE/job['id']/'cleanup_v3_6.json',dict(clean=clean,integrity=integrity,observer_pids=remain,simulator_pids=pids,ports_free=ports,episode_sha256=sha(STORE/job['id']/'episode.json')))
        if not (clean and integrity):raise RuntimeError('live isolation/cleanup hard stop: '+job['id'])
        return r
    return once


if __name__=='__main__':{'plan':plan,'register':register}[sys.argv[1]]()
