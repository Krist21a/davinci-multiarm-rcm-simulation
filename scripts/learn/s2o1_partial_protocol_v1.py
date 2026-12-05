"""Write-once old-coupon P1 acquisition screen; never an authorization for online control."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

import s2c_protocol_v3_7 as base

ROOT=base.ROOT
NAME='s2o1_partial_observability_v1'
OUT=base.D.parent/NAME
STORE=base.EXT/NAME
PROTO=ROOT/'config/learn'/f'{NAME}.json'
PARENT=base.OUT/'delivery_manifest.json'
PIN='a2ebfd71b18c1e450e84ec4b9e89b379da90cb78b0f6a1f49e41b3ac767aa6cf'
HERE=Path(__file__).resolve().parent
OWN=[HERE/n for n in ('s2o1_partial_protocol_v1.py','s2o1_partial_capture_v1.py',
    's2o1_partial_screen_v1.py','s2o1_sim_session_v1.py')]
SOURCES=OWN+[HERE/'stage2_world_b_driver_v3.py',HERE/'stage2_world_b_capture.py',HERE/'render_twin_unprinted.py',
    ROOT/'scripts/task/seam_topology.py',ROOT/'scripts/task/seam_damage_v2.py',ROOT/'src/tissue/markerless_stage2_hinge_v1.lua',
    ROOT/'config/task/cut_task.json',ROOT/'config/learn/markerless_stage2_d2_v3_registered.json',
    ROOT/'validation/task/m5_v3_rigid_fk_v2.json',ROOT/'scenes/davinci_si_articulated_verified.ttt',
    *base.SOURCES]
BANDS=(.0001,.0005,.0015,None)
ROWS=(3,5,7,9)
SEED_BASE=4100000
MIN_PARTIAL=math.ceil(math.log(.05)/math.log(.99))
assert MIN_PARTIAL==299
read=base.read
sha=base.sha
put=base.put


def jobs():
    # Each phase block shares appearance across bands; neither class nor phase
    # is encoded in color within an episode's sequence of real cuts.
    return [dict(index=4*t+b,seed=SEED_BASE+4*t+b,appearance_seed=SEED_BASE,
        rgbd_seed_base=512*(SEED_BASE+4*t+b),sigma_m=.0005,guide_band_m=band,
        phase_tenths=t,targets=list(ROWS)) for t in range(10) for b,band in enumerate(BANDS)]


def boundary(mode):
    assert __debug__ and sys.flags.dont_write_bytecode
    def guard(event,args):
        if event not in ('open','os.listdir','os.scandir','os.mkdir','os.remove','os.rename','os.rmdir','os.truncate','os.link','os.symlink'):return
        for obj in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(obj,(os.PathLike,str,bytes)):continue
            p=Path(os.path.abspath(os.fsdecode(obj)))
            if any(any(x in part.lower() for x in ('h1_holdout','holdout_h1','h2_confirm','confirm_h2')) for part in p.parts):
                raise PermissionError('locked split')
            if not (p.is_relative_to(ROOT) or p.is_relative_to(base.EXT)):continue
            if event in ('os.listdir','os.scandir'):continue
            if event=='open' and not args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):continue
            exclusive=event=='open' and args[2]&os.O_EXCL
            if mode=='plan' and (exclusive and p in (PROTO,OUT/'registration.json') or event=='os.mkdir' and p in (OUT,STORE)):continue
            if mode=='capture' and p.is_relative_to(STORE):
                if event=='os.mkdir' or exclusive or ('scratch' in p.relative_to(STORE).parts and event=='open'):continue
            if mode=='capture' and exclusive and p in (OUT/'scan_started.json',OUT/'scan_receipt.json'):continue
            if mode=='score' and exclusive and p.parent==OUT and p.name in ('frozen_read_replay.json','decision.json','delivery_manifest.json'):continue
            raise PermissionError('P1 historical/unauthorized write: '+str(p))
    sys.addaudithook(guard)


def locks():
    m=read(base.checked(PARENT,PIN))
    assert m['head']==base.HEAD and m['status']=='ONLINE_HARD_STOP' and m['historical']==base.historical()
    for n,h in m['sha256'].items():base.checked(ROOT/n,h)
    return {p.relative_to(ROOT).as_posix():sha(p) for p in SOURCES}


def plan():
    boundary('plan')
    assert not any(p.exists() for p in (OUT,STORE,PROTO))
    assert all(b'\r' not in p.read_bytes() for p in OWN)
    h=locks()
    assert shutil.disk_usage(base.EXT).free>20*1024**3
    OUT.mkdir();STORE.mkdir()
    put(PROTO,dict(stage='P1a old-coupon development truth-acquisition: coverage and reader feasibility, NOT acceptance',
        head=base.HEAD,parent_manifest=PIN,sources=h,jobs=jobs(),online_seeds=0,no_M7=True,holdout_access=False,
        scope='Unmodified actual 24x14 surface-seam. No synthetic edge edits, force labels or alternative topology. Central reverse diagonal is absent from the original mesh. Prefix is frozen contiguous face/edge predicate.',
        scan='40 independent simulator launches: four guide bands x ten 0.1mm steps, 4 successive guarded bites toward rows 3,5,7,9. Target tip material coordinate r-1+phase/10 interpolated on deformed bilateral centreline, not relabeled as actual damage. Same appearance across depth offsets. Once per cell; retain off-target states and vetoes. No censoring, no backfilling.',
        capture='One stationary closed WORK and one closed REVIEW at uncut and after each successful bite at entrance. Each physical shutter saved once with native/noisy depth, RGB, calibrated camera metadata separately from scorer. Noisy depth sigma 0.5mm. Archive both independent edge receipts for each pair; never a sensor channel.',
        front='No native continuous structural-prefix truth exists. Record actual pre-close FK tip projection onto deformed material centreline as a continuous execution covariate. Also report the frozen optical apparent frontier when measured. Neither defines a class or replaces the independent edge predicate.',
        labels='Per target r: partial only if prefix=r-1 and farthest newly dead row-end=r, full only if prefix=r (report further damage separately); all other states remain off-target. Preserve actual central triangle-survival pair, edges and end-of-row labels in separate scorer sidecars.',
        pairs='Same band, target row and camera; different dynamic episodes, opposite measured structural class, comparable apparent front (two finite frozen READ s_hat estimates within 0.15mm). Greedy no-replacement nearest difference then ascending episode IDs. Same appearance. Pairs are diagnostic only. Report unmatched/missing and clean/noisy pixel identity plus depth differences; no synthetic duplicate controls.',
        reader='Per completed episode start isolated frozen v3.6 worker. First uncut READ only, committed only on timely UNCUT; otherwise abstain entire sequence. Replay each post-cut READ once with the same reference and recorded noisy packet. No state/seed/truth in request. Raw outputs reported; not a live cert.',
        stop='Isolation/purity, guard/physical veto, infrastructure or process/port cleanup failure: stop dispatch immediately, preserve attempted prefix and untouched slots. Do not change the trajectory until a separately versioned plan.',
        qualification=dict(unit='independent real mechanical episode, not image/view/noise augmentation',row=9,
            strata=list(BANDS),partial_miss_one_sided_cp95_upper=.01,min_partial_per_test_stratum_zero_misses=MIN_PARTIAL,
            full_recognition_min=.80,split='group physical realizations (including matched families) into disjoint development and blind test halves; never fit on pilot or exchange train/test frames',
            outcome='The scan alone has at most ten row-9 episodes per band, hence cannot qualify or disprove observability. If both terminal classes and comparable-front pairs exist in ALL bands, pass capture feasibility only and design/lock independent powered P1b. Otherwise stop at acquisition/coverage inconclusive; not authority to replace the coupon. No P2/P3 or online execution.'),
        resources=dict(ports=[25310,25330],attempts_per_slot=1,scheduled_bites=160,max_closures_per_episode=4)))
    put(OUT/'registration.json',dict(protocol_sha256=sha(PROTO),parent=PIN,head=base.HEAD))


def verify():
    reg=read(OUT/'registration.json')
    spec=read(base.checked(PROTO,reg['protocol_sha256']))
    assert spec['jobs']==jobs() and spec['sources']==locks() and reg['parent']==spec['parent_manifest']==PIN
    return spec


if __name__=='__main__':plan()
