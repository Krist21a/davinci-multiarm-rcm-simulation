"""v3.1: zero-study-image transport smoke, then write-once offline and live gates."""
import os
from pathlib import Path
import sys

import s2c_protocol_v3 as frozen
from s2c_protocol_v3 import A1,ASSETS,B1,D,DEPLOY,DLL,EXT,GATES,HEAD,HERE,PORT,ROOT,SAFE,TEST,bind,checked,data,key,matrix,native,put,read,sha,v1,v2

PARENT=frozen.OUT/'delivery_manifest.json'
PARENT_SHA='81cf1d0c1ab35b5d7f19395623069adc652f0e83219effb712607bd84040c32b'
OUT=D.with_name('s2c_closed_loop_v3_1')
STORE=EXT/'markerless_stage2_s2c_v3_1'
PROTO=ROOT/'config/learn/markerless_stage2_s2c_v3_1.json'
REG,COV,LEARN=[SAFE/(s+'_markerless_stage2_s2c_v3_1.json') for s in ('regressions','fsm_unit_coverage','learning_tests')]
PLAN=OUT/'preflight_plan_v3_1.json'
START=OUT/'preflight_started_v3_1.json'
PRE=OUT/'preflight_offline_v3_1.json'
READY=OUT/'ready_predictions_v3_1.json'
TIME=OUT/'timing_frames_v3_1.json'
PAIR=OUT/'equivalence_frames_v3_1.json'
SMOKE=OUT/'zero_data_smoke_v3_1.json'
NATIVE=frozen.NATIVE
TASK=ROOT/'scripts/task/run_stage2_s2c_closed_loop_v3_1.py'
SOURCES=[Path(__file__),TASK,HERE/'s2c_preflight_v3_1.py',HERE/'s2c_smoke_v3_1.py',HERE/'s2c_score_v3_1.py',*frozen.SOURCES]


class Boundary(v2.Boundary):
    _base=bind(v2.Boundary.__call__,OUT=OUT,STORE=STORE,PROTO=PROTO,REG=REG,COV=COV,LEARN=LEARN,
        PLAN=PLAN,START=START,PRE=PRE,READY=READY,RECORDS=TIME)
    def __init__(self,mode):
        super().__init__('plan' if mode=='smoke' else mode);self.mode=mode;self.allowed.add(DLL)
    def __call__(self,event,args):
        if event in ('open','os.listdir','os.scandir','os.mkdir') and isinstance(args[0],(str,bytes,os.PathLike)):
            p=Path(os.path.abspath(os.fsdecode(args[0])))
            if self.mode=='smoke':
                if event=='os.mkdir' and p==OUT or event=='open' and args[2]&os.O_EXCL and p==SMOKE:return
                if p.is_relative_to(ROOT/'validation') and p!=DEPLOY:raise PermissionError('zero-data smoke: no study evidence')
            if self.mode=='offline' and event=='open' and p==PAIR and args[2]&os.O_EXCL:return
        return self._base(event,args)


def start(mode):
    assert __debug__ and sys.flags.dont_write_bytecode
    g=Boundary(mode);sys.addaudithook(g);return g


def historical():
    h=frozen.historical();m=read(checked(PARENT,PARENT_SHA))
    assert h==m['historical'] and native()==m['native']
    for n,d in m['sha256'].items():checked(ROOT/n,d)
    assert m['status']=='OFFLINE_PREFLIGHT_HARD_STOP' and not frozen.PROTO.exists() and not frozen.STORE.exists()
    return dict(h,v3_delivery=PARENT_SHA,v3_artifacts=len(m['sha256']),v3_optical_native=m['native'])


def check_smoke(s):
    assert s['passed'] is True and s['seeds_consumed']==s['real_images']==s['live_attempts']==0
    rows=s['channels'];assert len(rows)==4 and {x['mode'] for x in rows}=={'ready','timing','pair','live'}
    for x in rows:
        assert x['exit_code']==0 and x['ack']['ready'] is True and x['responses'] and x['launcher_pid']>0
        if x['mode']!='live':
            a=x['ack']
            assert type(a['pid']) is int and a['pid']>0 and a['mode']==x['mode'] and a['synthetic_warmups']==5
            assert a['legacy_comparator']==bool(a['hit_pixel_audit'])==(x['mode']=='pair')


def record_smoke(s):
    check_smoke(s)
    assert not any(p.exists() for p in (OUT,PROTO,STORE,REG,COV,LEARN))
    # Nothing under OUT exists until every channel completes and exits normally.
    OUT.mkdir()
    put(SMOKE,dict(s,sources={key(p):sha(p) for p in SOURCES},native=native(),deployment_sha256=sha(DEPLOY)))


def require_smoke():
    s=read(SMOKE);check_smoke(s)
    assert s['sources']=={key(p):sha(p) for p in SOURCES} and native()==s['native'] and sha(DEPLOY)==s['deployment_sha256']


def plan():
    start('plan');require_smoke()
    assert set(OUT.iterdir())=={SMOKE} and not any(p.exists() for p in (STORE,PROTO,REG,COV,LEARN))
    put(PLAN,dict(read(frozen.PLAN),stage='S2-C v3.1 offline preflight ONLY',history=historical(),parent_delivery=PARENT_SHA,
        original_plan_sha256=sha(frozen.PLAN),smoke_sha256=sha(SMOKE),native=native(),
        change='Worker PID must be a positive exact int, not equal to Windows venv launcher PID. All other v3 checks unchanged.',
        fallback='Report both <=14 budget and frozen v3 zero-fallback target. No weaker authorization than v3.'))


def verify(pre):
    require_smoke()
    assert sha(SMOKE)==read(PLAN)['smoke_sha256']
    bind(frozen.verify,START=START,PLAN=PLAN,historical=historical,REG=REG,COV=COV,LEARN=LEARN,NATIVE=NATIVE)(pre)


def register():
    start('register');pre=read(PRE);verify(pre);assert pre['passed'] is True
    assert not any(p.exists() for p in (STORE,PROTO,OUT/'registration.json',OUT/'live_started.json'))
    put(PROTO,dict(read(v1.PROTO),stage='S2-C v3.1',jobs=matrix(),preflight_sha256=sha(PRE),previous_delivery=PARENT_SHA,
        smoke_sha256=sha(SMOKE),native=native(),precision=read(PLAN)['precision'],attempts=1))
    put(OUT/'registration.json',dict(protocol=sha(PROTO),preflight=sha(PRE),smoke=sha(SMOKE),parent=PARENT_SHA,deployment=sha(DEPLOY),native=native()))
    STORE.mkdir()


require_live=bind(frozen.require_live,PRE=PRE,PROTO=PROTO,OUT=OUT,verify=verify)


if __name__=='__main__':{'plan':plan,'register':register}[sys.argv[1]]()
