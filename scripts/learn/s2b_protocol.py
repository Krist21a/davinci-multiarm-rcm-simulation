"""Write-once registration for the eight simulation-only M6a development trajectories."""
import os
from pathlib import Path
import subprocess
import sys

from s2u3a_io_v1 import ROOT,HERE,D,SAFE,EXT,MODELS,sha,checked,key,read,put

OUT=D.with_name('s2b_m6a_v1')
STORE=EXT/'markerless_stage2_s2b_v1'
PROTO=ROOT/'config/learn/markerless_stage2_s2b_m6a_v1.json'
M6=ROOT/'config/task/m6_hinge_dev_v1.json'
A1=D.with_name('s2u3a_1_v1')/'delivery_manifest.json'
B1=D.with_name('s2u3b_1_v1')/'delivery_manifest.json'
WEIGHT=MODELS.with_name('u3a_1')/'outboard_v2_1_hd.pt'
PINS={D/'delivery_manifest.json':'a094da4f27376cd1be765561d32375a3386629299a57524d78c72977e873c6ac',
      A1:'5f6d5b456e1f826552267a673dce4b4deb5500aaeac1963d24643b6c7c461ea8',
      B1:'9130350564c36a2f7afe083232f164b0f4b1a7b5c9b4bb73f1cda9ecaf07350e',
      M6:'5a9093d1b896657c93182d6aa89545691fc6ca89f0797dcbe6e9fbdd10734caf',
      WEIGHT:'5b989d4456501b7252d5f1ff8381ee33e28989976024cd5024d106b9191e5fb2'}
HEAD='1c65d8274c5710d7da00807ec0bf53dabcdfeafa'
REG,COV,LEARN=[SAFE/(s+'_markerless_stage2_s2b.json') for s in ('regressions','fsm_unit_coverage','learning_tests')]
STAGE='ab79740061a8a7551dee3de89cc9edc01bd7165e85c7f558f8326834320f18c8'
PORT=25210
TASK=ROOT/'scripts/task/run_stage2_s2b_m6a_v1.py'
SOURCES=[Path(__file__),TASK,HERE/'s2b_m6a_policy.py',HERE/'s2b_m6a_online_observer.py',HERE/'s2b_score.py',
         ROOT/'scripts/tests/test_stage2_s2b_m6a_v1.py']


class Boundary:
    def __init__(self,mode):
        self.mode=mode
        self.allow={WEIGHT}
    def __call__(self,event,args):
        if event not in ('open','os.listdir','os.scandir','os.mkdir','os.rename','os.remove','os.rmdir','os.truncate','os.link','os.symlink'):return
        for obj in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(obj,(str,bytes,os.PathLike)):continue
            p=Path(os.path.abspath(os.fsdecode(obj)));parts={s.casefold() for s in p.parts}
            if any(any(t in s for t in ('h1_holdout','h2_confirm','holdout_h1','confirm_h2')) for s in parts):raise PermissionError('locked holdout')
            if not (p.is_relative_to(ROOT) or p.is_relative_to(EXT)):continue
            wr=event not in ('open','os.listdir','os.scandir') or event=='open' and args[2]&(os.O_CREAT|os.O_TRUNC|os.O_RDWR|os.O_WRONLY|os.O_APPEND)
            if wr:
                if (event=='os.mkdir' or event=='open' and args[2]&os.O_EXCL) and (
                    p.is_relative_to(OUT) or p.is_relative_to(STORE) and self.mode in ('register','live')
                    or p==PROTO and self.mode=='register'):continue
                if self.mode=='regression' and (p==SAFE and event=='os.mkdir' or p in (REG,COV,LEARN) and event=='open' and not p.exists()):continue
                raise PermissionError('protected historical write '+str(p))
            if self.mode not in ('seal','regression') and parts&{'d2_train','d2_cal','d2_val','d_train','d_cal','d_val'}:raise PermissionError('closed data split')
            if p.is_relative_to(EXT) and not(p.is_relative_to(STORE) or p in self.allow):raise PermissionError('unbound external read')


def start(mode):
    assert __debug__ and sys.flags.dont_write_bytecode
    g=Boundary(mode);sys.addaudithook(g)
    for p,h in PINS.items():checked(p,h)
    assert read(A1)['weights']['hd']==PINS[WEIGHT]
    if mode!='register':
        a=read(OUT/'registration.json');checked(PROTO,a['protocol']);checked(Path(__file__),a['guard'])
    return g


def matrix():
    return [dict(id=f'ep{i}',index=i,seed=250000+i,scenario='nominal' if i<4 else 'relax_large',
        guide_band_m=(.0001,.0005,.0015,None)[i%4],appearance_seed=250000+i,sigma_m=.0005,
        rgbd_seeds=[512*(250000+i)+j for j in range(10)]) for i in range(8)]


def register():
    start('register')
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==HEAD
    assert not any(p.exists() for p in (OUT,STORE,PROTO,REG,COV,LEARN))
    OUT.mkdir();STORE.mkdir()
    g=read(M6)['traction'];traction={k:g[k] for k in ('deadband_m','max_mad_m','kp','updates','max_step_m','max_slew_m','travel_per_arm_m')}
    assert list(traction.values())==[.00012,.00015,1.5,4,.0006,.00015,.0015]
    put(PROTO,dict(stage='S2-B / M6a only',scope='Development on non-anatomical PBD sheet in an isolated headless World B simulation. No M5, M6b, S2-C, clinical or force inference.',
        head=HEAD,parents={key(p):h for p,h in PINS.items()},world_stage_sha256=STAGE,port=PORT,ws_port=PORT+20,
        rows=[4,5,6,7],pairs=[[1,22],[1,14],[9,22]],traction=traction,jobs=matrix(),ecm_work=[3.,0.,.080],
        advance='Frozen U2 v3 two-bite ladder [3,5], zero advance jitter, retained approach/end solve and withdrawal; fixed working ECM only. Truth/FK deterministic staging is not perception. Require real 2 closures and strict prefix 5 BEFORE switching. Never issue a third closure.',
        optics='Native 1280x960, 70 deg, unprinted render, per-exposure make_stream_rgbd sigma_m=.0005 and unique seeds; centred native 512 crop in observer. Colour counts before policy, zero three green and no staged markers. A single real loaded reference at same stationary ECM/cutter pose; no recapture or substitution.',
        isolation='Strict truth boundary throughout the live simulation; sensor renderer and write-only scorer may handle mesh, as may pre-checkpoint planning and mechanical veto. Separate observer process, shared RGB uint8 and noisy depth float32 only; transport header is op/epoch/tick/intrinsics, never run metadata. Controller only consumes optical scalars; actuator returns bool. No access to locked splits.',
        injection='At stationary closed 5mm entrance, relax jobs only: 5 rounds alternating primary then assist, -0.0003m per arm per round. Separate ledger from control; mechanical guard before and after each arm. No reference to amplitude in policy.',
        control='Sample every job using the same control law. Fresh positive optical command only; bounded symmetric updates, alternating <=.00015m per arm, max four, <=.0015m total per arm. Negative/dispersion/missing/refusal/deadline/stale/budget: no further motion, no blind release. Require two distinct fresh in-band exposures (independent sensor seed and later simulator tick, one held step between confirmations). Require normal Port.guard before ready withdrawal; fail-closed cases hold in place.',
        timing='Deadline starts at availability of the native noisy RGB-D sensor packet; includes copying/IPC, CPU/GPU inference, optical readout and reply. Also report observer wall, CUDA forward and full shutter-to-reply time separately. No disk writes on action path. Reference and ALL physical decision attempts count including timeout; no dropped slow samples. >200ms means reject, even if otherwise in band. No claimed 5 Hz camera/render rate. 20 synthetic prewarm exposures, no study imagery.',
        scoring='After actuation derive paired 3D row differences (loaded minus current in mm), unscaled MAD and median for all three pairs, never feed measures back. Strictly decreasing signed median gap at each completed control UPDATE (exclude no-motion confirmation); after confirmation all three |median|<=0.12mm, plus normal model band. Only offline truth assertions for this score. Real accepted commands per-arm are audited; planned or partial commands do not count.',
        gates=dict(isolation='8/8; all shutters pure; strict, no unauthorized truth read or policy truth input',
            mechanics='8/8; captured safety/normal finish or equivalent monitored envelope, no tear/collision/failure, drift <=0.0005, both grasps and envelope(9); dedicated process exited and ports released',
            nominal='4/4 usable at 2-bite checkpoint, confirmed in_band, 0 active commands, guarded closed ready',
            recovery='4/4 incl no guide; actual injection; first usable gap >.12mm/MAD<=.15; positive protected actions, monotonic physical restoration, double in-band, normal guard and safe return',
            timing='all eight attempted; pooled and each episode measured decision wall p95<=200ms; every overrun refused'),
        attempts=1,stop='One fresh instance for each assigned job in sequence, never retry or swap seeds. Abort dispatch on inability to isolate or clean up a process; otherwise record each outcome. No S2-C or git actions.'))
    put(OUT/'registration.json',dict(protocol=sha(PROTO),guard=sha(Path(__file__))))
    print('registered',sha(PROTO))


if __name__=='__main__':register()
