"""Host-mode repeat of the sealed v3.6 algorithms. Only v3.7 paths are writable."""
import json
from pathlib import Path
import subprocess
import sys

import s2c_protocol_v3_6 as frozen
from s2c_protocol_v3_6 import (
    A1, B1, D, DEPLOY, EXT, GATES, HEAD, HERE, META, ONLINE, PORT, ROOT, SAFE,
    bind, checked, key, matrix, native, put, read, sha, v1,
)

PARENT=frozen.OUT/'delivery_manifest.json'
PARENT_SHA='ed454208abc00e0ace651b93085b12dd7f3a7d85cc1d53bfdbf84bd2387b1cb5'
OUT=D.with_name('s2c_closed_loop_v3_7')
STORE=EXT/'markerless_stage2_s2c_v3_7'
PROTO=ROOT/'config/learn/markerless_stage2_s2c_v3_7.json'
REG,COV,LEARN=[SAFE/(n+'_markerless_stage2_s2c_v3_7.json') for n in ('regressions','fsm_unit_coverage','learning_tests')]
PLAN,START,PRE,READY,SMOKE,NATIVE=[OUT/(n+'_v3_7.json') for n in
    ('preflight_plan','preflight_started','preflight_offline','directed_optical','zero_data_smoke','native_binding')]
TASK=ROOT/'scripts/task/run_stage2_s2c_closed_loop_v3_7.py'
TEST=ROOT/'scripts/tests/test_stage2_s2c_v3_7.py'
SOURCES=[Path(__file__),TASK,TEST,*[HERE/('s2c_'+n+'_v3_7.py') for n in ('preflight','smoke','score')],*frozen.SOURCES]
PATHS={n:globals()[n] for n in ('OUT','STORE','PROTO','REG','COV','LEARN','PLAN','START','PRE','READY','SMOKE','NATIVE','SOURCES')}
WORKER_PATTERN=r'''(?:^|[\\/"'\s])s2c_(?:online_perception|preflight_worker)_v3_6\.py(?=$|["'\s])'''


class Boundary(frozen.Boundary):
    _base=bind(frozen.v2.Boundary.__call__,**PATHS,RECORDS=READY)
    __call__=bind(frozen.Boundary.__call__,**PATHS)


start=bind(frozen.start,Boundary=Boundary)
record_smoke=bind(frozen.record_smoke,**PATHS)
require_smoke=bind(frozen.require_smoke,**PATHS)


def historical():
    m=read(checked(PARENT,PARENT_SHA))
    h=frozen.historical()
    assert m['status']=='OFFLINE_PREFLIGHT_HARD_STOP' and m['historical']==h and m['head']==HEAD
    assert m['native']==native() and m['deployment']==sha(DEPLOY) and m['online_external_sha256']=={}
    for n,d in m['sha256'].items():checked(ROOT/n,d)
    decision=read(checked(frozen.OUT/'decision.json',m['decision_sha256']))
    assert decision['phase']==m['status'] and decision['attempts']==0 and decision['no_M7'] and not decision['holdout_access']
    assert not any(p.exists() for p in (frozen.PROTO,frozen.STORE,frozen.OUT/'registration.json',frozen.OUT/'live_started.json'))
    assert decision['preflight']=={k:k!='alignment_prior_and_cold_wake' for k in GATES}
    assert read(frozen.PLAN)['jobs']==matrix() and read(frozen.PLAN)['online_gates']==ONLINE
    return dict(h,v3_6_delivery=PARENT_SHA,v3_6_preflight=sha(frozen.PRE),v3_6_files=len(m['sha256']),v3_6_live_attempts=0)


def plan():
    start('plan');require_smoke();history=historical()
    assert set(OUT.iterdir())=={SMOKE} and not any(p.exists() for p in (STORE,PROTO))
    for p in (REG,LEARN):
        r=read(p);assert r['success'] and not any(r[k] for k in ('failures','errors','skipped'))
    tests=read(LEARN)['tests'];old_tests=read(frozen.LEARN)['tests']
    assert [t for t in tests if not t.startswith(TEST.stem+'.')]==old_tests and len(tests)>len(old_tests)
    template=read(frozen.PLAN)
    assert template['gates']==list(GATES) and template['online_gates']==ONLINE and template['jobs']==matrix()
    put(NATIVE,dict(binding=native(),compiled=False,from_manifest=PARENT_SHA))
    put(PLAN,dict(template,stage='S2-C v3.7 directed preflight ONLY',history=history,smoke=sha(SMOKE),
        parent_delivery=PARENT_SHA,source_plan_sha256=sha(frozen.PLAN),sources={key(p):sha(p) for p in SOURCES},
        telemetry='Two read-only external host snapshots bracketing the entire cold benchmark. No per-frame polling or worker input. No requested setting changes. Single pass.'))


verify=bind(frozen.verify,**PATHS,historical=historical,require_smoke=require_smoke)
require_live=bind(frozen.require_live,**PATHS,verify=verify)


def _registration_put(path,value):
    if path==PROTO:
        assert value['jobs']==matrix() and value['online_gates']==ONLINE and value['previous_delivery']==PARENT_SHA
        value=dict(value,stage='S2-C v3.7',frozen_algorithms_manifest=PARENT_SHA)
    put(path,value)


# v3.6 never wrote a live config. Use its unchanged registration function,
# including its v3.5 base config, not an invented v3.6 protocol on disk.
register=bind(frozen.register,**PATHS,PARENT_SHA=PARENT_SHA,start=start,verify=verify,put=_registration_put)


def observer_pids():
    pat=WORKER_PATTERN.replace("'","''")
    cmd=("ConvertTo-Json -Compress -InputObject @(Get-CimInstance Win32_Process -ErrorAction Stop "
         "-Filter \"Name='python.exe' OR Name='pythonw.exe'\" | Where-Object "
         "{$_.CommandLine -match '"+pat+"'} | ForEach-Object {$_.ProcessId})")
    pids=json.loads(subprocess.check_output(['powershell.exe','-NoProfile','-Command',cmd],text=True))
    assert type(pids) is list and all(type(pid) is int and pid>0 for pid in pids)
    return pids


def monitored(episode):
    def once(job,binding):
        from diag_stage2_world_b_bounds_v1 import pid_list
        from throughput_probe import port_open
        r=episode(job,binding)
        remain=observer_pids();pids=pid_list();ports={str(n):not port_open(n) for n in (PORT,PORT+20)}
        clean=not remain and not pids and all(ports.values()) and r['observer_exited'] and r['simulator_exited'] and r['ports_free']
        integrity=(r['strict'] and r.get('unauthorized')==0 and r['outcome'] not in ('contamination','infrastructure_error','cleanup_error')
            and 'marker readback veto' not in str(r.get('error')) and all(
                f['palette']=={'ink_px':0,'marker_colour_px':0} and f['no_staged_markers'] and
                set(f['hidden'])=={'psm1','psm2','psm3'} and all(x[1]==0 for x in f['hidden'].values()) for f in r['frames']))
        folder=STORE/job['id']
        put(folder/'cleanup_v3_7.json',dict(clean=clean,integrity=integrity,observer_pids=remain,simulator_pids=pids,
            ports_free=ports,episode_sha256=sha(folder/'episode.json')))
        if not (clean and integrity):raise RuntimeError('live isolation/cleanup hard stop: '+job['id'])
        return r
    return once


if __name__=='__main__':{'plan':plan,'register':register}[sys.argv[1]]()
