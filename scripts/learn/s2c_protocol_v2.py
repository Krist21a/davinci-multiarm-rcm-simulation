"""Two distinct locks: a read-only calibration preflight, then (only on success) a live registration."""
import os
from pathlib import Path
import subprocess
import sys

import s2c_protocol as v1
from s2c_protocol import A1,ASSETS,B1,D,DEPLOY,EXT,HEAD,HERE,PORT,ROOT,SAFE,checked,key,put,read,sha
import s2u3a_io_v1 as data

PARENT=v1.OUT/'delivery_manifest.json'
PINS={**v1.PINS,PARENT:'cb3635a83bc3559042b94621d57edff5310a186cd898f392917433dba53fb6ae'}
OUT=D.with_name('s2c_closed_loop_v2')
PROTO=ROOT/'config/learn/markerless_stage2_s2c_v2.json'
STORE=EXT/'markerless_stage2_s2c_v2'
REG,COV,LEARN=[SAFE/(s+'_markerless_stage2_s2c_v2.json') for s in ('regressions','fsm_unit_coverage','learning_tests')]
START=OUT/'preflight_started_v2.json'
PRE=OUT/'preflight_offline_v2.json'
RECORDS=OUT/'preflight_observations_v2.json'
READY=OUT/'ready_predictions_v2.json'
PLAN=OUT/'preflight_plan_v2.json'
TEST=ROOT/'scripts/tests/test_stage2_s2c_v2.py'
TASK=ROOT/'scripts/task/run_stage2_s2c_closed_loop_v2.py'
SOURCES=[Path(__file__),TASK,TASK.with_name('s2c_optical_fsm_v2.py'),TEST,ROOT/'scripts/vision/s2c_markerless_view_v2.py',
    *[HERE/('s2c_'+n+'_v2.py') for n in ('online_perception','fast_pose_reader','preflight','preflight_worker','score')]]
GATES=('equivalence','fallback','work_p95','clean_foreground','occluded_detection','ready_staging','main_regression','learning_regression')


class Boundary:
    def __init__(self,mode):
        if mode not in ('plan','offline','regression','register','live','seal'):raise ValueError(mode)
        self.mode=mode;self.allowed={p for p,_ in ASSETS.values()};self.allow=self.allowed
    def resolve(self,s):
        if self.mode!='offline' or s!='D2_cal':raise PermissionError('not authorized for split')
        return s
    def __call__(self,event,args):
        if event not in ('open','os.listdir','os.scandir','os.mkdir','os.rename','os.remove','os.rmdir','os.truncate','os.link','os.symlink'):return
        for obj in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(obj,(str,bytes,os.PathLike)):continue
            p=Path(os.path.abspath(os.fsdecode(obj)));parts={v.casefold() for v in p.parts}
            if any(any(t in v for t in ('h1_holdout','holdout_h1','h2_confirm','confirm_h2')) for v in parts):raise PermissionError('locked holdout')
            if not(p.is_relative_to(ROOT) or p.is_relative_to(EXT)):continue
            wr=event not in ('open','os.listdir','os.scandir') or event=='open' and args[2]&(os.O_CREAT|os.O_TRUNC|os.O_RDWR|os.O_WRONLY|os.O_APPEND)
            if wr:
                x=event=='open' and args[2]&os.O_EXCL
                if p==OUT and event=='os.mkdir' and self.mode=='plan':continue
                if x and self.mode=='offline' and p.parent==OUT and p.name in {f'cal_{i:02d}_v2.json' for i in range(80)}:continue
                if x and p.parent==OUT and p.name in {
                    'plan':{PLAN.name},'offline':{START.name,PRE.name,READY.name,RECORDS.name},
                    'seal':{'s2c_summary.json','decision.json','delivery_manifest.json'},
                    'register':{'registration.json'},'live':{'live_started.json'}}.get(self.mode,set()):continue
                if self.mode=='register' and (p==PROTO and x or p==STORE and event=='os.mkdir'):continue
                if self.mode=='live' and p.is_relative_to(STORE) and (x or event=='os.mkdir'):continue
                if self.mode=='regression' and (event=='os.mkdir' and p==SAFE or event=='open' and p in (REG,COV,LEARN) and not p.exists()):continue
                raise PermissionError('no overwrite or unauthorized write: '+str(p))
            if parts&{'d2_train','d2_val','d_train','d_cal','d_val','d2_preflight'} and self.mode not in ('regression','seal'):
                raise PermissionError('split denied')
            if 'd2_cal' in parts and self.mode not in ('regression','seal') and (self.mode!='offline' or p not in self.allowed):
                raise PermissionError('unbound calibration read')
            if p.is_relative_to(EXT) and p not in self.allowed and not(p.is_relative_to(STORE) and self.mode in ('live','seal')):
                raise PermissionError('unbound external read: '+str(p))


def start(mode):
    assert sys.flags.dont_write_bytecode and __debug__
    g=Boundary(mode);sys.addaudithook(g);return g


def matrix():
    return [dict(e,seed=s,appearance_seed=s,rgbd_seed_base=512*s) for e,s in zip(v1.matrix(),range(253000,253010),strict=True)]


def historical():
    m=read(checked(PARENT,PINS[PARENT]))
    for p,h in PINS.items():checked(p,h)
    for n,h in m['sha256'].items():checked(ROOT/n,h)
    original=read(v1.OUT/'live_started.json')
    for n,h in (original['python_source_sha256']|original['mechanical_inputs_sha256']).items():checked(ROOT/n,h)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==HEAD
    assert subprocess.check_output(['git','--no-optional-locks','status','--short','--untracked-files=no'],cwd=ROOT,text=True)==m['historical']['dirty']
    for p,h in ASSETS.values():checked(p,h)
    head=B1.parent/'u_head_v5_1_hd.json';checked(head,read(B1)['sha256'][key(head)])
    dep=read(checked(DEPLOY,'d29fc259917afd3376565f631a110f292dc032f8bbeb495e5f77e0b6a5a87690'))
    assert dep['head']==read(head) and dep['q_single']==3.105427690933453
    return dict(head=HEAD,original_python_files=len(original['python_source_sha256']),prior_files=len(m['sha256']),
        scale_head=sha(head),q_single=dep['q_single'],upstream={key(p):h for p,h in PINS.items()},assets={k:h for k,(_,h) in ASSETS.items()})


def plan():
    start('plan');history=historical()
    assert not any(p.exists() for p in (PLAN,START,PROTO,STORE,OUT,REG,COV,LEARN))
    OUT.mkdir()
    put(PLAN,dict(scope='Non-anatomical PBD sheet; offline preflight, NOT a live registration.',history=history,
        parent=sha(PARENT),data='Only hash-bound D2_cal 80 trajectories/1405 native HD frames, manifest sigma and seed. Ten sealed S2-C v1 sensor_000 and authorized camera extrinsics. Their scoring_000 nodes only after all ten optical predictions are written.',
        equivalence='Every exposure, identical GPU detector predictions, compare frozen fast.Reader pad16 vs pad64. Include all refusals and fallbacks. Require 0 accepted disagreements, 0 reason disagreements, nonempty common accepted and maximum Euclidean TCP difference <=1e-6 mm. New full-field fallbacks <=14.',
        latency='One timed full WORK per frame in disk order including native host/shared transfer, IPC, both actual forwards, decodes, serial CPU postprocessing, foreground and serialization; start after frozen noise generation, stop at response, only then run original solver on identical detector observations. No warm-frame removal, no retries. p95<=150ms. All 1405 counted even if rejected or >200ms; CUDA reported separately. Frozen WORK reference per family/episode for offline replay; never treat a timed-out replay as a live credential.',
        foreground='Report clean canonical work_closed_entrance and all no-obstacle closed entrance roles, stratified including review. Require 0 false object frames, 0 false parallax, and observed bilateral support on clean designated work_closed_entrance (no abstention credit). All occlusion_closed must detect the actual registered foreground, not just any object: independently project the fixture sphere centre into native image; it must land in a returned full object box (+/- half pixel) with component median depth within sphere axial extent +/-2mm. Report all per-frame signed optical clearances, legal steps/refusals including missing prior. No injection/scoring values passed to optics or servo.',
        staging='10/10 timely in-band loaded_ready with finite staging. Independent endpoint: material row-0 midpoint (cols11,12); true direction centres[10]-centres[0], opening row0 col14-col9 orthogonalized, consistent with frozen U3b chart scorer. Compare entrance=row0-.005*direction and oriented axes, maxima <=2.5mm, <=6deg, <=6deg. Also report exact deterministic fixture entrance centre0-.005*fixture_v separately.',
        regressions='Fresh main and learning suites, no skips/errors/failures. Independent versioned code only. No live registration, simulator, seeds, or online outputs if any preflight gate fails.',
        gates=list(GATES),prospective_seeds=[j['seed'] for j in matrix()]))


def gate_check():
    pre=read(PRE);assert set(pre['gates'])==set(GATES) and all(v is True for v in pre['gates'].values()) and pre['passed'] is True
    s=read(checked(START,pre['started_sha256']));checked(PLAN,s['plan']);checked(RECORDS,pre['observations_sha256']);checked(READY,pre['ready_sha256'])
    for n,h in s['sources'].items():checked(ROOT/n,h)
    for p in (LEARN,REG,COV):checked(p,pre['regression_sha256'][key(p)])
    return pre


def register():
    start('register');gate_check();historical()
    assert not any(p.exists() for p in (STORE,PROTO,OUT/'registration.json',OUT/'live_started.json'))
    old=read(v1.PROTO);put(PROTO,dict(old,stage='S2-C v2',jobs=matrix(),preflight_sha256=sha(PRE),
        previous_protocol=sha(v1.PROTO),v1_delivery=sha(PARENT),repairs=read(PLAN),attempts=1))
    put(OUT/'registration.json',dict(protocol=sha(PROTO),preflight=sha(PRE),parent=sha(PARENT),deployment=sha(DEPLOY)))
    STORE.mkdir()


def require_live():
    if not PRE.is_file() or not PROTO.is_file() or not (OUT/'registration.json').is_file():
        raise PermissionError('offline preflight and live registration required')
    pre=gate_check();r=read(OUT/'registration.json');checked(PROTO,r['protocol']);checked(PRE,r['preflight'])
    assert read(PROTO)['jobs']==matrix() and read(PROTO)['preflight_sha256']==sha(PRE)
    return pre


if __name__=='__main__':{'plan':plan,'register':register}[sys.argv[1]]()
