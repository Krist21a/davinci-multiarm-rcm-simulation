"""Immutable U3b.1 registration and development-only, file-bound phase capabilities."""
import os
from pathlib import Path
import sys

import s2u3b_protocol as old
from s2u3b_protocol import A1,BANDS,D,G6,G6P,HERE,NOISE,ROOT,VIEWS,checked,io,key,put,read,sha

OUT=old.OUT.with_name('s2u3b_1_v1')
PROTO=old.PROTO.with_name('markerless_stage2_u3b_1_v1.json')
PARENT=old.OUT/'delivery_manifest.json'
BB=old.OUT/'backbones.json'
PINS={PARENT:'8b17a34a318434b18cdee1b58d97e781bce56ffeb56c20f003d67f13fb1cb148',
      BB:'443f4a249be92afd906c85b49b75738e0d1aaff0204c49249edb9b376f36f723',
      A1/'delivery_manifest.json':old.PINS[A1/'delivery_manifest.json'],
      D/'delivery_manifest.json':old.PINS[D/'delivery_manifest.json']}
REG,COV,LEARN=[io.SAFE/(n+'_markerless_stage2_u3b_1.json') for n in ('regressions','fsm_unit_coverage','learning_tests')]
PHASES={'register':None,'oof':'D2_train','cal':'D2_cal','val':'D2_val','regression':None,'seal':None}


class Boundary(old.Boundary):
    def __init__(self,mode):
        if mode not in PHASES:raise ValueError(mode)
        self.mode=mode;self.split=PHASES[mode];self.allowed={io.CAD,io.DLL}

    def __call__(self,event,args):
        if event not in ('open','os.listdir','os.scandir','os.mkdir','os.rename','os.link','os.symlink','os.remove','os.rmdir','os.truncate'):return
        for obj in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(obj,(str,bytes,os.PathLike)):continue
            p=Path(os.path.abspath(os.fsdecode(obj)));parts={q.casefold() for q in p.parts}
            if any(any(s in q for s in ('holdout_h1','h1_holdout','h2_confirm','confirm_h2')) for q in parts):raise PermissionError('locked holdout')
            if not (p.is_relative_to(ROOT) or p.is_relative_to(io.EXT)):continue
            write=event not in ('open','os.scandir','os.listdir') or event=='open' and args[2]&(os.O_CREAT|os.O_TRUNC|os.O_WRONLY|os.O_APPEND|os.O_RDWR)
            if write:
                if (event=='open' and args[2]&os.O_EXCL and (p.parent==OUT or p==PROTO and self.mode=='register')
                    or event=='os.mkdir' and self.mode=='register' and p==OUT):continue
                if self.mode=='regression' and (p==io.SAFE and event=='os.mkdir' or p in (REG,COV,LEARN) and event=='open' and not p.exists()):continue
                raise PermissionError('historical or unauthorized write '+str(p))
            if (self.mode!='seal' or p.is_relative_to(io.EXT)) and any(s.lower() in parts and (s!=self.split or p not in self.allowed) for s in (*io.NS,'D_train','D_cal','D_val')):raise PermissionError('unbound split')
            if p.is_relative_to(io.EXT) and p not in self.allowed:raise PermissionError('unbound external file '+str(p))
            if self.mode not in ('seal','val','regression') and (p.is_relative_to(G6) or p in G6P or
                p.parent==old.OUT and p.name.startswith(('eval_','latency_','interpretation_','conformal_cal_'))):raise PermissionError('not a design input')


def start(mode):
    assert sys.flags.dont_write_bytecode and __debug__
    g=Boundary(mode);sys.addaudithook(g)
    for p,h in PINS.items():checked(p,h)
    parent=read(PARENT);checked(old.PROTO,parent['protocol']);assert parent['sha256'][key(BB)]==PINS[BB]
    weights=read(BB)['weights']
    for v in VIEWS:
        assert set(weights[v])=={'-1','0','1','2','3'}
        for k,r in weights[v].items():
            path=old.MODEL/r['name'];assert parent['external_sha256'][r['name']]==r['sha256']
            g.allowed.add(path);checked(path,r['sha256'])
    if mode!='register':
        lock=read(OUT/'registration.json');checked(PROTO,lock['protocol']);checked(Path(__file__),lock['guard'])
    return g


def register():
    start('register')
    assert not any(p.exists() for p in (OUT,PROTO,REG,COV,LEARN))
    OUT.mkdir();pr=read(old.PROTO)
    put(PROTO,dict(stage='S2-U3b.1',parents={key(p):h for p,h in PINS.items()},weights={
        r['name']:r['sha256'] for fs in read(BB)['weights'].values() for r in fs.values()},original_protocol=sha(old.PROTO),
        inherited_hard_gates=pr['gates'],original_cert=pr['reader']['cert'],original_scale=pr['scale'],
        scope='Revised single offline D2_val evaluation, not blind confirmation. Non-anatomical PBD sheet only. Same D2_train/cache + 4 disjoint OOF folds, no gradients into any backbone, per-frame registered RGB-D noise, no FK/truth as sensor. No control/H1/H2.',
        readout='At least three bilateral finite stations; one of 0,2. Same connected opening at earliest valid entry-half station and all 3 landmarks. Same aperture and foreground/flush veto. Visible bank-specific lips within 4.5*scale, midpoint within 6*scale of apex, longitudinal displacement not less than -1.5*scale on the candidate segment. Project midpoint with perspective correction, no length snapping. Only last measured segment ending at 10 permits f<=1.08 with row<=10.5. Row10 mandatory for length >=8 or TARGET.',
        work='Separate instantaneous station chart from READ certificate. Need >=3 valid bilateral 3D stations and directly measured row10. Use earliest->10 direction and col9->14 projected opening. Interpolate across valid station brackets for C9/front. Work-only anchor: bank-supported visible lip midpoint (no aperture gate on work map); else current proven intact; else on work_open only, fresh optical numeric/UNCUT from preceding paired review, invalidated at each opening/closure. No scenario, known target, action count, structural label, invented zero or future view. Refuse if no optical front or no supporting bracket. Chart never authorizes a stop.',
        engineering='One bank-neighborhood extraction and robust fit per station with shared residuals. Refitting on changed inliers is necessary for exact frozen plane geometry. Morphology support dx^2+dy^2<=2*r^2, ceil radius for bounding box only, empty bank unsupported. B=2 forward uses [ref_R,ref_W,cur_R,cur_W] via frozen forward; deterministic strict float32 for both B=1 and B=2 slit (TF32 off), not a claim of bitwise bf16 equivalence. Check tensor atol=1e-4 rtol=1e-5, exact origins in controlled batch test; report paired optical decisions and numeric deltas in train. Heteroscedastic feature adds frontier_apex_px. No assumed 3x speedup.',
        oof_bias='Prespecified experiment, not a selector. Run all 160 held-out trajectories/camera. Within same geometry compare apex vs frontier on identical windows, separately score sealed V5 historical OOF and newly available rows. Signed estimate minus structural prefix, per 7/8/9/10 and pooled; report denominators and medians, no claim of elimination from smaller MAE alone. Run fixed revision regardless of direction of measured bias; never tune on val.',
        calibration='Per camera unchanged max per trajectory, pooled exact 95% order statistic and four Mondrian diagnostics, same constant-u comparator, single-view ablation has own pooled q. All four bands >=19 effective in both cameras, heads and calibration locked before val. Fail closed if not satisfied.',
        validation='Unchanged 60 episodes/1057 frames, clear work frames and scoring geometry, 20 valid warmups then >=200 distinct valid frames/state. Dual timing requires two actual consistent numeric/categorical observations as in parent. Include fresh sensor conversion, batched network and CPU geometry. Separate both G6 definitions: no TARGET and UNKNOWN or spanning; legacy no numeric interval or spanning 7/10. Baseline remains untouched.',
        stop='Write once and report per-gate failures. Never adjust thresholds, replay validation, start online control, commit or push.'))
    put(OUT/'registration.json',dict(protocol=sha(PROTO),guard=sha(Path(__file__))))
    print('registered',sha(PROTO),flush=True)


if __name__=='__main__':register()
