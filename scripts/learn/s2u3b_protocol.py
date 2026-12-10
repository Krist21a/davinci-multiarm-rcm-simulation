"""Write-once U3b registration and split-specific input capabilities."""
import os
from pathlib import Path
import sys

import s2u3a_io_v1 as io
from s2u3a_io_v1 import ROOT, HERE, EXT, D, VIEWS, sha, checked, key, read, put

OUT = D.with_name('s2u3b_v1')
MODEL = io.MODELS.with_name('u3b')
CACHE = MODEL/'train_cache'
PROTO = ROOT/'config/learn/markerless_stage2_u3b_v1.json'
A1 = D.with_name('s2u3a_1_v1')
G6 = ROOT/'validation/perception/frames/m5b_v1_9_1_marked_truth'
BANDS = (.0001, .0005, .0015, None)
NOISE = (0., .00025, .0005, .001)
REG, COV, LEARN = [io.SAFE/(n+'_markerless_stage2_u3b.json') for n in ('regressions','fsm_unit_coverage','learning_tests')]
G6P = {
    G6/'tick_007.npz':'5d799987968b7317566d46b0abfc52fc72bcb5c21b5df5e1851ba6afa91f831b',
    G6/'tick_016.npz':'7f4b5c27f92dfac906e1dff7b0362865b6b73a6c54a7d9d056a2edd59bd96e15',
    G6/'meta.json':'f5087158bfb5ad02ae4bbb348ee7fc8a52015122c20ed6c4d0fa04da87c432ec',
    G6/'capture.json':'f982942fb68bd0cafa5585ba2eaf7dcbf783871351e411af429ae1c5673c8eaa',
    io.S1.parent/'m5b_v19_frozen_label_ambiguity.json':'5859098ee96b22c00fa3d3600c4467d5981e4df3ec6f1cdcdacb16ac40f3c798',
    io.S1.parent/'m5b_v1_9_1_marked_truth.json':'5c61f19cab5160d4c2fa02c17ac7dcdf32c14a8eaa2ed01ba642c13b80ba13f8'}
PINS = {
    D/'delivery_manifest.json':io.PINS[D/'delivery_manifest.json'],
    A1/'delivery_manifest.json':'5f6d5b456e1f826552267a673dce4b4deb5500aaeac1963d24643b6c7c461ea8',
    io.S1/'stage1_closeout_v1.json':'7e24c31c15666c191badc31b80c56758949faca4c11211ba580cb7ce65052d20'
}
INIT = {v:io.S1/'s1b_dev_v4'/f's1b_tracker_v4_{v}.pt' for v in VIEWS}
PINS.update(zip(INIT.values(),('763796f499a71ed27612b6932475d8f189cc4abda5886a4782029eda69db687c',
                               '712239ba2f029ffc6b6b45da65399e178f49283487a1161a81a867513666470e')))
SPLITS = {'cache':'D2_train','fit':'D2_train','oof':'D2_train','cal':'D2_cal','val':'D2_val'}


class Boundary:
    def __init__(self,mode):
        self.mode=mode
        self.split=SPLITS.get(mode)
        self.allowed=set(PINS)|{io.CAD,io.DLL}

    def resolve(self,s):
        if s not in io.NS or s!=self.split: raise PermissionError('unauthorized split')
        return s

    def __call__(self,event,args):
        if event not in ('open','os.listdir','os.scandir','os.mkdir','os.rename','os.link','os.symlink','os.remove','os.rmdir','os.truncate'):return
        for obj in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(obj,(str,bytes,os.PathLike)):continue
            p=Path(os.path.abspath(os.fsdecode(obj)));parts={q.lower() for q in p.parts}
            if any(any(t in q for t in ('h1_holdout','holdout_h1','h2_confirm','confirm_h2')) for q in parts):raise PermissionError('locked holdout')
            if not (p.is_relative_to(ROOT) or p.is_relative_to(EXT)):continue
            write=event not in ('open','os.listdir','os.scandir') or event=='open' and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
            if write:
                new=event=='os.mkdir' or event=='open' and args[2]&os.O_EXCL
                if new and (p.is_relative_to(OUT) or p==PROTO and self.mode=='register' or
                    p.is_relative_to(MODEL) and self.mode in ('register','cache','fit','oof')):continue
                if self.mode=='regression' and (p==io.SAFE and event=='os.mkdir' or p in (REG,COV,LEARN) and event=='open' and not p.exists()):continue
                raise PermissionError('protected write '+str(p))
            if self.mode!='seal' and any(s.lower() in parts and (s!=self.split or p not in self.allowed) for s in (*io.NS,'D_train','D_cal','D_val')):raise PermissionError('unbound split path')
            if p.is_relative_to(EXT) and p not in self.allowed and not (p.is_relative_to(MODEL) and
                (not p.is_relative_to(CACHE) or self.mode in ('cache','fit','oof','seal'))):raise PermissionError('unbound external input')
            if self.mode not in ('register','val','seal','regression') and (p in G6P or p.is_relative_to(G6)):raise PermissionError('locked G6')


def start(mode):
    if not __debug__ or not sys.flags.dont_write_bytecode:raise RuntimeError('requires python -B without -O')
    g=Boundary(mode);sys.addaudithook(g)
    for p,h in PINS.items():checked(p,h)
    if mode!='register':
        s=read(OUT/'registration.json')
        checked(PROTO,s['protocol_sha256']);checked(Path(__file__),s['guard_sha256'])
    return g


def register():
    start('register')
    for p,h in G6P.items():checked(p,h)
    assert not any(p.exists() for p in (OUT,MODEL,PROTO,REG,COV,LEARN))
    OUT.mkdir();MODEL.mkdir();CACHE.mkdir()
    put(PROTO,dict(version='S2-U3b v1',scope='Offline non-anatomical PBD sheet; reused development validation. No motion, no H1/H2. HD RGB-D primary, Main RGB-D independent. No FK shadow.',
        parents={key(p):h for p,h in (PINS|G6P).items()},
        train=dict(splits=io.NS,frames=io.FRAMES,folds=4,allocation='Sort by index within each (band,scenario), round-robin across four folds; 10/band/fold. Exclude entire fold from every parameter update in its auxiliary model. Both cameras start independently from frozen Stage 1 V4 train weights.',
            epochs=6,batch=8,seed=5303,lr=.0003,eta_min=.000015,optimizer='AdamW, cosine, clip2, bf16, fixed last epoch. Identical recipe for full and fold models.',
            stations=[0,2,4,6,8,10],columns=[9,14],roles='All D2_train exposures, including review reference self-pairs. Each current frame paired only with own same-family optical reference. Native RGB-D via per-frame registered sigma_m and rgbd_seed; no resampling or alternate seed.',
            semantics=['background/intact','aperture','left bank','right bank','scissors','foreground/occlusion'],unknown_label=255),
        reader=dict(cycle_max_px=1.5,row10_required_at_mm=8,require_continuous_aperture=True,require_flush_veto=True,
            uncut='No aperture and intact bilateral support from entry through middle, positive depth evidence across intact centre; categorical only, never an accepted length interval.',
            review='Use every review_closed_ref and review_closed for classification. Pair latter with immediately preceding work_closed_entrance, never match by true prefix. Reference pairs may use loaded_ref. No interval for invalid optical reading.',
            dual='When both valid reject disagreement >0.80mm, including valid categorical uncut at zero. Do not average views; secondary agreement is a scale feature.',
            cert='Raw symmetric interval in mm, no clipping/snapping. TARGET when full width <=0.50 and low>8.5 and high<10.5 with aperture and bilateral row10. BELOW when verified and high<9, TARGET takes precedence. Else UNKNOWN. Nonfinite always UNKNOWN.',
            work='Optical current camera metres; front interpolated bilateral centre at measured material prefix, directed entry-to-distal axis, opening col9 to col14 orthogonalized, aim C9 and limit C10. No unsupported extrapolation. Compare against true centreline Ck/C9/C10 and directed axes C10-C0 and bank chord at front. Both angles directed. Clean = work_open or work_closed_entrance with no active obstacle.'),
        scale=dict(form='0.05mm+softplus(linear standardized optical features); OOF-only fit per camera. Gaussian NLL plus 0.001 L2 on slopes; no metadata. Both views OOF predictions from same held-out trajectory.',
            optical_features='Three heat peaks + three 5x5 entropies, median/max valid cycle, plane residual/inlier fraction, aperture pixel area, bank depth contrast, apex lateral distance, valid station count, directly measured row10, valid consistent secondary flag and absolute discrepancy. Missing secondary zero-filled.',
            folds_required=4,pooled='Per camera: max normalized error of all optically accepted numeric review windows per trajectory BEFORE interval/cert selection. n=0 windows excluded, never count categorical UNCut. ceil(0.95*(n+1)) without clipping. Tabulate 4 Mondrian & constant-u baselines. Only pooled q used online; no band input.',
            freeze='Both backbone/head pairs frozen before cal. Require all four n_g>=19/camera and finite order stats before unlocking D2_val. Inadequate support => blocked downstream, no fallback quantile.'),
        gates=dict(G3_false_TARGET_outside_9_10=0,expected_0_8_9_10=[60,29,28,18],HD_target_recall=.70,main_target_recall='report',
            cal_effective_per_band=19,val_effective=51,val_simultaneous_coverage=.90,median_abs_mm={'main':.25,'hd':.15},
            widths='p50/p90/p95 all finite accepted intervals and max TARGET width <=0.50; no emitted TARGET is not a positive recall pass.',
            G6='Same archived actual 10 and restored 7/8 optical frames, compare RGB and decoded z fingerprints, use same real Main pipeline. No TARGET and either UNKNOWN or interval spans 7 and 10.',
            HD_work=dict(availability=.85,direction_p95_lt_deg=5,opening_p95_lt_deg=5,front_p50_lt_mm=.30,limit_abs_signed_median_lt_mm=.25,limit_signed_p95_lt_mm=.60,report_abs_p95=True),
            FSM='Per camera HOLD optical usable, READ single and dual valid numeric review, WORK detector accepted AND optical chart. Real single-frame wall and CUDA events. Rerun both exposures together for dual timing, never add marginal quantiles. 20 valid warmups then >=200 distinct valid exposures/state; shortage fails. p95<=200ms. Noise synthesis, file I/O and scorer excluded. Report nominal same-posture independently from historical decision.'),
        stop='Write-once; no post-val changes or re-evaluation, commits, pushes, holdouts, online control or clinical claims.'))
    put(OUT/'registration.json',dict(protocol_sha256=sha(PROTO),guard_sha256=sha(Path(__file__))))
    print('registered',sha(PROTO))


if __name__=='__main__': register()
