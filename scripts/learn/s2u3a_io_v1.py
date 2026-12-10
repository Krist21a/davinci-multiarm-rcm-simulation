"""Write-once U3a phases. A split is authorized before its identifiers are resolved."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/'scripts'/s) for s in ('vision','task','analysis','build')]
D=ROOT/'validation/task/markerless_stage2_v1/d2_v3'
OUT=D.with_name('s2u3a_v1')
PROTO=ROOT/'config/learn/markerless_stage2_u3a_v1.json'
EXT=Path('F:/davinci_m5_learn')
DATA=EXT/'markerless_stage2_d2_v3'
MODELS=EXT/'markerless_stage2_models_v1/u3a'
CACHE=MODELS/'train_cache'
S1=ROOT/'validation/task/markerless_stage1_v1'
DET=S1/'s1c_detector_v4_1'
CAD=EXT/'markerless_stage1_v1/s1_stage1_cad_v1.npz'
DLL=CAD.parent/'_s1c_detector_v3_1/raster_v3_1.dll'
VIEWS=('main','hd')
STREAMS=('stream_rgbd','stream_rgb_fk')
NS={'D2_train':160,'D2_cal':80,'D2_val':60}
FRAMES={'D2_train':2797,'D2_cal':1405,'D2_val':1057}
STAGE={'train':'D2_train','cache':'D2_train','cal':'D2_cal','val':'D2_val'}
SAFE=ROOT/'validation/safety'
REG=SAFE/'regressions_markerless_stage2_u3a.json'
COV=SAFE/'fsm_unit_coverage_markerless_stage2_u3a.json'
LEARN=SAFE/'learning_tests_markerless_stage2_u3a.json'
WORK=('work_closed_entrance','relax_hold','bias_closed','bias_correction_closed','occlusion_closed','parallax_closed')
PINS={D/'delivery_manifest.json':'a094da4f27376cd1be765561d32375a3386629299a57524d78c72977e873c6ac',
      D/'audit_d2_v3.json':'e432f1c5356eb716ed983938bde57339206158dfb5c2b356294c7db4a09b6ad7',
      ROOT/'config/learn/markerless_stage2_d2_v3_registered.json':'773c1bf1938c77952d7432e8bec2fe946a0ccddc51316dda8bbc853bdcc73197',
      CAD:'6b6a86a3f55d1d2761ed19c25b5b7f90d7887bb441c6a7788a2aa5dd21c8f031',
      DLL:'49d56f20c3f45b129bc2551dba714b21ec4f967aac60903e199e25f2dd4c67e0',
      DET/'detector_v4_main.pt':'b8450595e72fc0eaaeea178db59058ecc5276f19ee0cd87ea82c651f9ee5329e',
      DET/'detector_v4_hd.pt':'920c42639c06f1a8506e605352bd3b2ea2d0530c896e009d7ee4754e44e19940'}


def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def checked(p,h):
    if sha(p)!=h: raise ValueError('fingerprint mismatch: '+str(p))
    return p


def read(p):
    return json.loads(Path(p).read_bytes())


def put(p,d):
    with p.open('x',encoding='ascii',newline='\n') as f:
        json.dump(d,f,indent=1,ensure_ascii=True,allow_nan=False)
        f.write('\n')


def key(p):
    return (p.relative_to(ROOT) if p.is_relative_to(ROOT) else p).as_posix()


class Boundary:
    def __init__(self,mode):
        self.mode=mode;self.allowed={CAD,DLL}
        self.split=STAGE.get(mode)

    def resolve(self,s):
        if s not in NS or s!=self.split: raise PermissionError('split not authorized in this phase')
        return s

    def __call__(self,event,args):
        if event not in ('open','os.mkdir','os.listdir','os.scandir','os.rename','os.remove','os.rmdir','os.truncate','os.link','os.symlink'):
            return
        for obj in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(obj,(str,bytes,os.PathLike)): continue
            parts={v.casefold() for v in Path(os.fsdecode(obj)).parts}
            if parts&{'h1_holdout','holdout_h1','h2_confirm'}: raise PermissionError('locked holdout')
            p=Path(os.path.abspath(os.fsdecode(obj)))
            if not (p.is_relative_to(ROOT) or p.is_relative_to(EXT)): continue
            write=event not in ('open','os.listdir','os.scandir') or event=='open' and args[2]&(os.O_RDWR|os.O_WRONLY|os.O_CREAT|os.O_APPEND|os.O_TRUNC)
            if write:
                exclusive=event=='open' and bool(args[2]&os.O_EXCL)
                if self.mode=='register' and (p==PROTO and exclusive or p in (OUT,MODELS.parent,MODELS,CACHE) and event=='os.mkdir'): continue
                if p.is_relative_to(OUT) and exclusive: continue
                if self.mode=='cache' and p.parent==CACHE and exclusive: continue
                if self.mode=='train' and p.parent==MODELS and exclusive: continue
                if self.mode=='regression' and (p in (REG,COV,LEARN) and event=='open' and not p.exists() or p==SAFE and event=='os.mkdir'): continue
                raise PermissionError('historical or unauthorized write: '+str(p))
            for s in NS:
                if s.casefold() in parts and (s!=self.split or p not in self.allowed):
                    raise PermissionError('not a bound split file')
            if p.is_relative_to(EXT) and p not in self.allowed and not (
                    self.mode in ('cache','train') and p.parent==CACHE or p.parent==MODELS and self.mode in ('train','cal','val','seal')):
                raise PermissionError('unbound external input: '+str(p))
            if 'd_train' in parts or 'd_cal' in parts or 'd_val' in parts:
                if p not in self.allowed: raise PermissionError('old raw split locked')
            if p.is_relative_to(ROOT/'validation/task/m6_hinge_support_v3') and self.mode in ('cache','train','cal'):
                raise PermissionError('no historical M6 data in fit/calibration')


def start(mode):
    assert sys.flags.dont_write_bytecode and __debug__
    g=Boundary(mode);sys.addaudithook(g)
    if mode!='register':
        reg=read(OUT/'registration.json');checked(PROTO,reg['protocol_sha256'])
        for n,h in reg['dependencies'].items(): checked(ROOT/n,h)
    return g


def episodes(g,s):
    g.resolve(s)
    pins=read(checked(D/'delivery_manifest.json',PINS[D/'delivery_manifest.json']))['sha256']
    for i in range(NS[s]):
        base=f'ep{i:05d}';p=D/s/(base+'.json');g.allowed.add(p)
        m=read(checked(p,pins[key(p)]))
        assert m['episode']['split']==s and m['episode']['index']==i and m['outcome']=='complete'
        yield m,pins[key(p)]


def packet(g,m,f):
    import numpy as np
    e=m['episode'];s=g.resolve(e['split']);name=f['name']
    assert Path(name).name==name and name.endswith('.npz')
    p=DATA/s/f"ep{e['index']:05d}"/name;g.allowed.add(p)
    return np.load(checked(p,f['sha256']),allow_pickle=False)


def register():
    start('register')
    for p,h in PINS.items(): checked(p,h)
    head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()
    assert head=='1c65d8274c5710d7da00807ec0bf53dabcdfeafa'
    assert not any(p.exists() for p in (PROTO,OUT,MODELS,REG,COV,LEARN))
    deps=[DET/'cache_registration.json',DET/'fit.json',D.parent/'s2a4_offline_v1/evaluation_registration.json',
          D.parent/'s2a4_offline_v1/registration.json',D.parent/'s2a_offline_v1/relax_and_views.json']
    deps += [HERE/n for n in ('s2u3a_io_v1.py','render_twin_unprinted.py','s2a4_outboard_net.py','s2a4_outboard_reader_v1_1.py',
             'train_s2a4_outboard.py','detector_v4_1.py','cache_s1c_v4_1.py','markerless_tool_pose_v4_2.py','markerless_tool_pose_v3_2.py',
             'eval_s1c_v4_1.py','raster_v3_1.py','raster_v3_1.cpp','s2a2_screen.py','s1b_planes_v4.py')]
    deps += [ROOT/'scripts/vision/tcp_occlusion_gate_v1_3_1.py']
    hashes={key(p):sha(p) for p in deps}
    contract=dict(id='S2-U3a-v1',head=head,scope='Non-anatomical World B; offline only; no SlitLipTrackNet or online control.',
        parent_sha256={key(p):h for p,h in PINS.items()},dependencies=hashes,
        data=dict(trajectories=NS,paired_frames=FRAMES,storage=DATA.as_posix(),split_rules='Only D2_train gradients. Only frozen D2_cal for sigma. D2_val once, after four weight and sigma hashes. H1/H2 denied.'),
        crops=dict(main=[640,480,384],hd=[1280,960,512],means='Native square centre; principal point at (size-1)/2. HD work jaw 62281/62281, min margin +44.45 px.'),
        sensor='Full native frozen make_stream_rgbd with manifest episode sigma and frame rgbd_seed; memoize exactly identical draws during fit, randomize trajectory order. RGB+FK: RGB and corrupted FK/jaw in camera frame; zero fourth optical channel; never use depth. No label/obstacle/scenario/travel/guide in either reader.',
        outboard_fit=dict(epochs=24,batch=6,seed=33001,optimizer='AdamW .0008 cosine .00003, clip 2, CUDA bf16. Final epoch only.',
          pairs='Self loaded reference + all listed closed work roles; one review_closed_ref -> first review_closed auxiliary per episode. One D2_train-only verified background patch negative per episode/epoch; use both self and loaded reference. Common integer translation in multiples of 4 up to 16px, mild gain/bias; no wrapped edges. No absolute xy channels; stride-32 aligned translation property, not arbitrary 1px equivariance.',
          roles=WORK,loss='Frozen V1 segmentation, heat, subpixel, visibility and bidirectional flows; only grid dimensions generalized.'),
        detector_fit=dict(epochs=12,batch_per_stream=4,seed=34001,optimizer='AdamW .0002 cosine .00001, clip 2, CUDA bf16; strict Stage 1 state init. All 2797 frames in both depth and RGB-only streams every epoch.'),
        occlusion='Score every exposure. Explicit sphere blocked when a ray at a rendered CAD jaw pixel or true TCP/blade tip intercepts the r=2mm sphere at least 0.5mm in front and raw depth matches nearest sphere surface within 0.5mm. No scenario-only positives. Per-feature sphere overlap vetoes seen in supervision. Clear: independent Stage 1 coarse_clear TCP and no explicit sphere. Other statuses reported separately; also report all non-sphere frames.',
        calibration='Each domain: sqrt(mean(var(du),var(dv))) on common detected and label-visible points on clear D2_cal exposures. No gradient, threshold fit or selection. Same frozen gates and TRF.',
        outboard_gates=dict(PAIRS=[[1,22],[1,14],[9,22]],ROWS=[4,6,8,10],deadband_mm=.12,max_mad_mm=.15,cycle_px=1.5,
           min_loaded_refs=57,first_would_pull_min=11,final_in_band_min=11,strict_monotone_complete=12,
           nominal_false_pull=0,nominal_valid_fraction=.90,all_usable_closed_gap_mae_max_mm=.10,negative_refusals_fraction=1.,
           scoring='All non-reference closed-entrance exposures including review; reference shutters reported separately, not credited in availability/MAE. Keep loaded_ref as work reference; review_closed_ref as review reference. Paired-row median loaded minus current 3D chord on the selected rows/pair. Ref establishment and negative paired tests must not be vacuous.'),
        detector_gates=dict(per_domain=True,each_fixed_moving_min_distinct_occluded_seeds=10,explicit_false_accept=0,
            clear_coverage_min=.85,rgbd_median_exclusive_mm=.50,fk_median_exclusive_mm=1.20,outlier_over_2mm_rate_exclusive=.05,
            rgbd_abs_signed_z_median_exclusive_mm=.20,missing_denominator='FAIL; no silent omission'),
        negatives='Frozen A4 list of 31 real no-sheet exposures, both cameras, eval only; plus black and seeded random noise. No historical raw frame in gradients. Historical nominal/relax_large twin is informational; use archive native resolution, no invented HD.',
        latency='One frozen validation pass. Eligible non-reference closed frames in natural order. Wall and CUDA events around both modules and serial RGB-D joint path; predecode noise excluded, reference stored. First 20 valid warmups, then >=200 valid runs per camera; repeat only for timing if <220 unique joint successes, disclose unique frame/episode counts. No valid paths => NOT MEASURABLE, never substitute fast rejection. Residual budget=200ms-serial wall p95.',
        stopping='Write exclusive val_started before first val access, no retuning/re-evaluation; phase source pins before first use. No controller authorization.')
    OUT.mkdir();MODELS.mkdir(parents=True,exist_ok=False);CACHE.mkdir()
    put(PROTO,contract);put(OUT/'registration.json',dict(protocol_sha256=sha(PROTO),dependencies=hashes,head=head))
    print('registered',sha(PROTO),flush=True)


if __name__=='__main__': register()
