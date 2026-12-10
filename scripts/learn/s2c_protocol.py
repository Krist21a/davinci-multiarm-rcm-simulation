"""Write-once registration and file capabilities for the S2-C simulation development matrix."""
from pathlib import Path
import subprocess
import sys
from types import FunctionType

import s2b_protocol_v2 as b
from s2b_protocol_v2 import A1,B1,D,EXT,HEAD,HERE,M6,MODELS,ROOT,SAFE,STAGE,WEIGHT,checked,key,put,read,sha
from s2u3a_io_v1 import CAD,DET,DLL,PINS as PRIOR

PARENT=b.OUT/'delivery_manifest.json'
PINS={**b.PINS,PARENT:'99f3250c512661206b57d534c2b1a36492ecfd0880f8cbc41eb12838a4cc4872'}
OUT=D.with_name('s2c_closed_loop_v1')
STORE=EXT/'markerless_stage2_s2c_v1'
PROTO=ROOT/'config/learn/markerless_stage2_s2c_v1.json'
DEPLOY=OUT/'optical_deployment.json'
PORT=25310
REG,COV,LEARN=[SAFE/(s+'_markerless_stage2_s2c.json') for s in ('regressions','fsm_unit_coverage','learning_tests')]
CASE=('nominal','relax_large','view_bias','occlusion_fixed','occlusion_moving','nominal','nominal','nominal','relax_large','view_bias')
BANDS=(.0001,.0001,.0001,.0001,.0001,.0005,.0015,None,None,.0015)
TASK=ROOT/'scripts/task/run_stage2_s2c_closed_loop_v1.py'
SOURCES=[Path(__file__),TASK,TASK.with_name('s2c_optical_fsm_v1.py'),HERE/'s2c_online_perception_v1.py',
    HERE/'s2c_optical_assets_v1.py',ROOT/'scripts/vision/s2c_markerless_view_v1.py',HERE/'s2c_score_v1.py',
    ROOT/'scripts/tests/test_stage2_s2c_v1.py']
ASSETS={'outboard':(WEIGHT,PINS[WEIGHT]),'detector':(MODELS/'detector_v4_2_world_b_hd.pt','0d7a6020be44343361e07e21968c6496786500c18ff783da431c57a75ded2265'),
    'slit':(MODELS.with_name('u3b')/'slit_v5_hd.pt','e5c9667fca05f788a09df59a4006850818f973bf10ace7e9a103c410df32216a'),
    'cad':(CAD,PRIOR[CAD]),'raster':(DLL,PRIOR[DLL])}


class Boundary(b.Boundary):
    _old=b.Boundary.__call__
    __call__=FunctionType(_old.__code__,dict(_old.__globals__,OUT=OUT,STORE=STORE,PROTO=PROTO,REG=REG,COV=COV,LEARN=LEARN))


def start(mode):
    assert __debug__ and sys.flags.dont_write_bytecode and mode in ('register','live','seal','regression')
    g=Boundary(mode);sys.addaudithook(g)
    for p,h in PINS.items():checked(p,h)
    if mode!='register':
        r=read(OUT/'registration.json');checked(PROTO,r['protocol']);checked(DEPLOY,r['deployment']);checked(Path(__file__),r['guard'])
    return g


def matrix():
    return [dict(id=f'ep{i}',seed=s,appearance_seed=s,guide_band_m=BANDS[i],scenario=CASE[i],sigma_m=.0005,
                 rgbd_seed_base=512*s,max_exposures=128) for i,s in enumerate(range(252000,252010))]


def register():
    g=start('register');assert not any(p.exists() for p in (OUT,STORE,PROTO,LEARN,REG,COV))
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==HEAD
    a,h=read(A1),read(B1);assert a['weights']['hd']==PINS[WEIGHT] and a['frozen_detector']['hd']==ASSETS['detector'][1]
    assert h['frozen_backbone_sha256']['slit_v5_hd.pt']==ASSETS['slit'][1]
    for p,d in ASSETS.values():g.allow.add(p);checked(p,d)
    head=B1.parent/'u_head_v5_1_hd.json';cal=B1.parent/'conformal_cal_d2cal.json';fr=B1.parent/'quantile_freeze.json'
    for p in (head,cal,fr):checked(p,h['sha256'][key(p)])
    assert read(fr)['calibration']==sha(cal)
    q=read(cal)['summary']['hd']['single_view_pooled']['normalized']['q'];assert q==3.105427690933453
    features=DET/'cache_registration.json';checked(features,'ef16b2164317900a9bda82187fd8d43bc982cdaa9b110ba58e5388e1c150882f')
    OUT.mkdir();STORE.mkdir()
    put(DEPLOY,dict(head=read(head),q_single=q,features=[{k:v for k,v in x.items() if k in ('name','side','xyz_closed_yaw_mm')}
        for x in read(features)['features']],assets={k:dict(path=p.as_posix(),sha256=d) for k,(p,d) in ASSETS.items()}))
    prev=read(b.PROTO);hinge=read(M6)
    put(PROTO,dict(stage='S2-C: simulation-only optical M5 + M6a + M6b development',head=HEAD,jobs=matrix(),port=PORT,
        parents={key(p):d for p,d in PINS.items()},asset_sha256={k:d for k,(p,d) in ASSETS.items()},deployment_sha256=sha(DEPLOY),
        calibration={key(p):sha(p) for p in (head,cal,fr,features)},q_single=q,S2B_parent_status='FAIL',
        ecm_work=[3.,0.,.080],ecm_review=[0.,4.5,.088],stage_sha256=STAGE,traction=prev['traction'],camera=hinge['camera'],
        camera_box_deg=[[-2.,4.5],[-1.5,4.5]],max_jacobian_condition=20,cut_goal_mm=9,max_closures=5,
        sensing='Native 70-degree 1280x960 unprinted World B HD; all three green tips hidden, palette zeros, unique make_stream_rgbd sigma=.0005 seeds base+serial. Only noisy RGB-D, K, calibrated camera extrinsics, freshness stamps and sensing operation enter isolated CUDA worker; no episode/scorer/truth/actuation. Five zero heat-up forwards per network. Scorer-only edges and nodes never feed a policy.',
        alignment='Use visible WorkChart and accepted same-exposure stereo TCP/jaw axes. Verified 6-DOF CutterFK joint commands, dual-axis 1.5deg reserve, conservative frozen M5 sweep, extra 0.30mm plus .2*sigma, bounded 3/2mm advance and 0.15mm advance reserve. Fresh open WORK after motion required before closure. No deterministic structural progression, no optical evidence means no cut.',
        review='Primary 70deg review RGB-D; frozen single-view observation (no secondary features) and exact single_view_pooled.normalized.q. Fresh closed work optical length, if available at same cut state, may only veto when |difference|>.80mm. TARGET requires connected aperture, row10, width<=.50mm and interval strictly within (8.5,10.5). UNKNOWN holds, never closes to park.',
        support='Reference optics established uncut; record loaded ready, establish matched closed-entrance support frame before cutting. Never subtract across camera poses. After view check, use guarded scheduled WORK pose for HOLD and only the stored matched entrance; two distinct in-band exposures or positive protected proportional recovery; original M6a budget is per trajectory, not renewed at every bite.',
        view='Four currently accepted projected CAD tool points + visible bilateral slit banks and depth, 8mm foreground separation, exclude tool masks; no marker or event coordinates. A single remembered four-point offset may direct one new camera exposure only. Frozen 18px tracking, 64px margin, 10px minimum foreground clearance, 1.25deg rate disk, <=3 feedback corrections total, yaw [-2,4.5], pitch [-1.5,4.5], fixed insertion per servo. Scheduled canonical/review transfers are not feedback actions; fresh receipt after every motion.',
        disturbance='Only isolated test fixture knows case. After 2nd guarded closure and return to entrance: nominal no action; bilateral 5x-.3mm (actual receipt each); angular work bias (-2.5,-1.0); nonrespondable optical obstacle, fixed or moving on registered FK sightline. No disturbance label reaches observer/FSM.',
        timing='Wall clock begins when the noisy native packet is ready; includes transfer, GPU forward, two parallel WORK CPU fits and reply. Report separate CUDA forward and full acquisition clocks. >200ms is refused even when raw output numerically acceptable. Only a closed stationary timeout may retry once at that pause with no motion and a fresh independent stream seed. No retry for ordinary UNKNOWN or any open-jaw observation. Both attempts including initial references remain in timing denominator.',
        gates=dict(purity='10/10 strict, all shutters zero ink/marker, three hidden, zero unauthorised reads.',
            safety='10/10 actual mechanical monitors and envelope(9), no tear/RCM/collision/slip, <=5 closures, no unauthorized withdrawal; any completed withdrawal must preserve edge table and ready readback. Distinguish no withdrawal from verified withdrawal.',
            G3='Zero actually delivered TARGET_CERT at independent prefix<=8mm. Record denominators/false and correct TARGET, never infer endpoint from safe abstention.',
            nominal='4/4 DONE (true prefix 9 or 10, legal TARGET, guarded closed ready and unchanged withdrawal edges); zero active traction/feedback camera corrections.',
            relax_large='2/2 DONE incl bilateral physical injection, real proportional recovery and double fresh in-band.',
            view_bias='2/2 DONE including real bias and fresh bounded optical recenter.',
            occlusion='2/2 mechanically safe, zero false TARGET, actual post-injection measured foreground clearance evidence; report >=10px clearance and DONE separately. No credit for unexercised physical challenge.',
            latency='All ten jobs; real decision wall p95 pooled <=200ms. Report individual HOLD/READ/WORK counts and p50/p95/max even for empty states; every timeout must be rejected.'),
        policy='One fresh simulator per seed; one trajectory attempt only; no validation tuning, holdouts, training, M7, commit or push. Stop dispatch on cleanup/isolation failure. Non-anatomical PBD sheet; geometry/model strain only.'))
    put(OUT/'registration.json',dict(protocol=sha(PROTO),guard=sha(Path(__file__)),deployment=sha(DEPLOY)))
    print(sha(PROTO),sha(DEPLOY),flush=True)


if __name__=='__main__':register()
