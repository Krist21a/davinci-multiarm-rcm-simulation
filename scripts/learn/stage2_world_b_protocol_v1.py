"""Author and fingerprint the unsigned World B acquisition contract. No dataset dispatch."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
PROTO=ROOT/'config/learn/markerless_stage2_d2_v1.json'
OUT=ROOT/'validation/task/markerless_stage2_v1/s2u1_smoke_v1'
STORE=Path('F:/davinci_m5_learn/markerless_stage2_d2_smoke_v1')
SCENE='scenes/davinci_si_articulated_verified.ttt'
FIX='config/task/m5_v3_frozen_fixture_v1.json'
FK='validation/task/m5_v3_rigid_fk_v2.json'
FEAT='validation/task/markerless_stage1_v1/s1c_detector_v4_1/cache_registration.json'
ARCH={c:'validation/task/'+('m6_hinge_dev_v2' if c=='view_bias' else 'm6_hinge_support_v3')+'/'+c+'/run.json' for c in ('nominal','relax_large','view_bias')}
NAMES=('scripts/learn/stage2_world_b_protocol_v1.py','src/tissue/markerless_stage2_hinge_v1.lua',
       'scripts/learn/stage2_world_b_staging.py','scripts/learn/stage2_world_b_capture.py','scripts/learn/verify_stage2_g0_world_b.py',
       'scripts/learn/run_stage2_u1_smoke.py','scripts/tests/test_stage2_world_b_u1.py','scripts/learn/test_stage2_world_b_u1_learning_v1.py',
       'scripts/learn/close_stage2_u1_v1.py')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def put(p,d):
    with Path(p).open('x',encoding='ascii',newline='\n') as f:
        json.dump(d,f,ensure_ascii=True,allow_nan=False,indent=1)
        f.write('\n')


def locks():
    def hook(event,args):
        if event not in ('open','os.listdir','os.scandir','os.mkdir','os.remove','os.rename','os.rmdir','os.truncate'):
            return
        for obj in args[:2 if event=='os.rename' else 1]:
            if not isinstance(obj,(str,bytes,os.PathLike)):
                continue
            p=Path(os.fsdecode(obj)).absolute()
            if any(t.lower() in ('h2_confirm','h1_holdout','d_train','d_cal','d_val','markerless_stage2_d2_v1') for t in p.parts):
                raise PermissionError('split not authorized for U1')
            if p.is_relative_to(ROOT) and (event not in ('open','os.scandir','os.listdir') or
                    event=='open' and args[2]&(os.O_CREAT|os.O_TRUNC|os.O_WRONLY|os.O_APPEND|os.O_RDWR)):
                if p==PROTO and event=='open' and args[2]&os.O_EXCL:
                    continue
                if p.is_relative_to(OUT) and (event=='os.mkdir' or event=='open' and args[2]&os.O_EXCL):
                    continue
                safe=ROOT/'validation/safety'
                if p==safe and event=='os.mkdir' or p.parent==safe and p.name in (
                    'regressions_markerless_stage2_u1.json','fsm_unit_coverage_markerless_stage2_u1.json',
                    'learning_tests_markerless_stage2_u1.json') and event=='open' and not p.exists():
                    continue
                raise PermissionError('historical repository write denied: '+str(p))
    sys.addaudithook(hook)


def draft():
    parents=[SCENE,'config/task/cut_task.json',FIX,'validation/task/m5_v3_fixture_preflight_v1/registration.json',FK,
        'scripts/task/ground_truth.py','src/tissue/tissue.lua','src/tissue/surface_seam.lua','src/tissue/m5_v4_transverse_hinge_v1.lua',
        'scripts/learn/render_twin_unprinted.py','scripts/learn/markerless_stage1_capture.py','scripts/task/run_m5_v4_hinge_closed_loop_v3.py',
        'scripts/task/m5_v4_hinge_controller_v1.py','scripts/task/run_m6_hinge_dev.py','config/task/m6_hinge_dev_v1.json',
        'config/task/m6_hinge_dev_v2.json','config/task/m6_hinge_support_v3.json',FEAT,*ARCH.values(),
        'scripts/task/m5_v4_bend_staging.py','scripts/task/run_m5_v4_bend_pair_v1.py','scripts/task/run_m5_v4_bend_terminal_v1.py',
        'scripts/task/run_m5_v3_outer_positive_v5.py','scripts/task/m5_v3_frozen_fixture.py','scripts/task/m5_v3_rigid_fk_v2.py',
        'scripts/task/sim_world.py','scripts/build/simtools.py','scripts/task/seam_damage_v2.py','scripts/task/seam_topology.py',
        'src/endoscope/rcm_controller.lua','scripts/learn/s2a2_outer.py','scripts/learn/capture_m5_temporal_coded.py',
        'src/tissue/cell_certificate_print.lua','config/instruments/rcm_config.json','config/endoscope/endoscope.json',
        'config/endoscope/task.json','scripts/vision/cut_perception.py','scripts/learn/collect.py']
    fixture=read(ROOT/FIX)
    prior=read(ROOT/'validation/task/m6_hinge_support_v3/registration.json')['sources']
    # Bind the complete original staged-controller dependency graph as well as
    # the compact runtime contract. Verify inherited entries against their seal.
    for n,h in prior.items():
        assert sha(ROOT/n)==h,n
    pins=prior|{n:sha(ROOT/n) for n in parents}
    p=dict(id='markerless_stage2_d2_v1',status='DRAFT_PENDING_USER_SIGNATURE',scope='Only six paired G0 scene runs and four smoke episodes authorized. Non-anatomical PBD sheet; geometric/model quantities only.',
        baseline='1c65d8274c5710d7da00807ec0bf53dabcdfeafa',parent_sha256=pins,
        fixture={k:fixture[k] for k in ('ready_q','sheet_origin','u','v','grasp_points')},
        sheet=dict(seam_mode='surface',bend_coefficient=-.08,pull_per_arm_m=.0002,guide_band_m=[.0001,.0005,.0015,None],
            null_encoding='omit guide_band_m entirely',ruler_print=False,indexed_print=False,material_pattern=False,markers=False),
        camera=dict(angle_deg=70,main=[640,480],hd=[1280,960],ecm_work=[3,0,.080],ecm_review=[0,4.5,.088],
            work_envelope=dict(yaw_deg=[-2,5.5],pitch_deg=[-1.5,4.5],insertion_m=[.078,.088]),
            acquisition='Same physical sensor, two native render resolutions, zero intervening sim steps; confirm unchanged time, extrinsics, targets and closed/open state. No 20-degree review.'),
        optics='No CERT, BANKS, temporal print or axis spheres in markerless stage. Three green tip shapes: layer zero and renderable bit clear, special properties except that bit and static/respondable flags checked unchanged. Native RGB passed to render_unprinted_twin on visible live triangles (1.5mm foreground tolerance), no redaction. Count ink/marker colours on both final RGB arrays. Prior: read encoder q, calibrated CutterFK and encoder jaw, then frozen make_stream_rgb_fk noise. No clean/label pose in model inputs.',
        roles=dict(inputs=['rgb','depth','intrinsics','hd_rgb','hd_depth','hd_intrinsics','sensor_fk_tcp_M','sensor_fk_jaw_rad'],
            metadata='role, ECM target, closure count, per-arm cumulative signed and absolute travel, labels and obstacle pose for audit/pairing only. No online controller.',
            labels="Exclusive dataset_label purpose; label_nodes, label_tissue_alive, label_tcp_M, label_yaw_M, label_grip, label_jaw_rad and independently scored structural prefix."),
        injection=dict(cases=['nominal','relax_large','view_bias','occlusion_fixed','occlusion_moving'],
            relax_mm_per_arm=[-1.5,-.9,-.3,0.],view_bias='Replay archived v2 accepted bias and two M6b corrections, not new online visual steering.',
            obstacle='After second closure at closed entrance: t + .035 * unit(distal-t), distal = yaw-frame transform @ fixed MARKER_DISTAL_OFF under scenario_injection. Diameter .004m; static, nonrespondable, noncollidable. Fixed stays there; moving offsets along initial optical R[:,0], triangle wave 0.4mm steps, +/-1.2mm.'),
        d2=dict(root='F:/davinci_m5_learn/markerless_stage2_d2_v1/',active=False,
            splits={s:dict(n=n,per_band=n//4,seed_base=b) for s,n,b in (('D2_train',160,210000),('D2_cal',80,220000),('D2_val',60,230000))},
            balance='Entire trajectories; i%4 selects guide, (i//4)%5 selects scenario. U2 stratified work-pose envelope, paired locked work/review after each bite.',
            conformal='Per band n=20 k=ceil(.95*(n+1))=20. Valid per-band n must remain at least 19; 80 pooled does not guarantee coverage after arbitrary abstentions.',
            H2_confirm=dict(state='HARD_LOCKED',blocks=200,design='5 scenarios x 4 guides x 10 paired seeds; no identifiers or paths resolved before S2-D.'),
            prefixes_mm=[0,3,5,7,8,9,10],proposal='U2 targets: terminal target cycle [7,8,9,10,9,10,8,9,10,7] by trajectory block, independent of outputs; actually reached prefix scored, never label a requested prefix as reached. 10mm offline labels only, not an exemption from veto or a stop certificate.'),
        safety='Unchanged Port.guard including within_envelope(damage,9), RCM, collision, tear, strain and grasp checks. No adaptive trajectory, no extra closure to park. Fail closed on refusal.',
        g0=dict(guide=.0001,tapes=ARCH,comparison='Archive-indexed actual cutter moves, grip state, ECM and bilateral traction including registered microsteps. Fresh printed stage and fresh markerless stage. At every sim.step including setup: compare exact nodes SHA256 (float64), ordered entire edge triples (int64), all actual arm joints (float64), sorted-key full RCM stats. Compare issued mutating commands, terminal status and step counts. Same read-only probe in both; no tolerances in comparison.'),
        smoke=dict(root=STORE.as_posix(),seeds=[241000,241001,241002,241003],
            cases=['relax_large','view_bias','occlusion_moving','nominal'],bands=[.0001,.0005,.0015,None],
            measurement='No new motion search. Historic nominal tape for moving and unguided. Record labels at every replay exposure incl work_open, work_closed_entrance, review_closed, loaded_ref and each relaxation stage. If a guard refuses, report partial trajectory; no retry/change in safety thresholds.'),
        audit=dict(stations=dict(rows=[0,2,4,6,8,10],cols=[1,9,14,22]),jaws='32 frozen S1-C v4 CAD landmarks using label yaw/jaw and hinge; material visibility <3mm, jaw visibility <=0.5mm at nearest valid raw depth on FULL image, before crop; disclose full-image offscreen/unseen as separate counts.',
            crop='Pixel-centre projection; centre crops 384, HD 512, HD half-scale pixel centres (uv+.5)/2-.5 and then 384. Signed minimum distance to inclusive [0,S-1] sides in output pixels; report per view class and target family, no zero padding of empty sets.',
            span='World-space Euclidean chords for rows 4,6,8,10; signed loaded_ref - current, per-row and median/MAD in mm. No force inference.',
            throughput='wall_s includes launching and stopping each fresh scene. Ideal 300/4 times observed mean, not measured four-way throughput. Report NPZ storage x300 and F free bytes. No estimate from incomplete smoke as if complete.'))
    put(PROTO,p)


if __name__=='__main__':
    locks();draft()
