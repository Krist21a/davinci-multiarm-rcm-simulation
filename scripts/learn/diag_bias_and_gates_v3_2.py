"""Read-only D_train attribution. Counterfactual masks never enter a detector or a release artifact."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from types import FunctionType

import numpy as np
import torch

from check_raster_alignment_v3_1 import pose
from eval_s1c_dcal_v3_2 import WEIGHT, load
import markerless_tool_pose_v3_2 as solver
from markerless_tool_reader_v2 import articulated, material
from raster_v3_1 import FACTOR, RUN, STORE, kernel
from render_twin_unprinted import _SURFACE_TRIS
from s1c_oracle_probe_v3 import scorer_visibility
from s1c_support_v2 import REPLAY_SHA
from s1c_support_v3_1 import labels, library
import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import data, io
from tcp_occlusion_gate_v1_2 import gate, surface, valid

REG = RUN/'diag_bias_and_gates_registration_v3_2.json'
OUT = RUN/'diag_bias_and_gates_v3_2.json'
DELIVERY = '82c0d423db44828956c7ee51a4efb6feb48901fd7d9fe0cbe0f91713dccca084'
ORACLE = 'be6ddb46149a2f71385c185a836cc82b968aff45e1c03801fa73b6bc1d8f03f2'
EPISODES = (3,4,7,14,2,10,12,16,1,13,15,18,0,5,6,8)
MASKS = ('detector','oracle')
ARMS = ('baseline','oracle_hits_gate','trim_hits')
METHOD = dict(
    scope='Only verified 16 D_train episodes and their pitch sidecars. D_cal, D_val and H1 forbidden. '
          'Read frozen support counts (not 320 episodes). No training, simulation, release or protocol change.',
    residual='Decoded axial z minus polygon-offset corrected true jaw depth, mm. Pool pixels within each '
          'group (also frame-median quantiles). Oracle = published raw-supported visible jaw, +/-0.5mm. '
          'Separate projected overlap, nearer surfaces, raw-corroborated nearer surfaces (+/-0.5mm), and '
          'raw-unsupported training label 255. Ties/overlap retained; depth agreement is not an object ID.',
    counterfactual='Freeze detector, all heatmaps, seed mask, eroded z0 and six seed scores. Only outer '
          'ICP hits mask and final gate mask/IoU change in oracle arm; only ICP hits below current CAD by '
          '>1mm excluded in trim arm. Record all gate-reaching fits and accepted subsets; on common frames '
          'report median paired dZ shift, 95% percentile bootstrap resampling episodes (seed 329, 2000 reps).',
    gates='At true pose assume rank=7, compute native TCP and each blade independently, including conditional '
          'empty-centre predicates and support, bias and MAD for both masks. Never count an undefined '
          'statistic as a threshold failure or proof of success. Counterfactual removes only plus-tip veto.',
    geometry='24/32 are nested choices entirely from the 430 eligible vertices, not 11+24/32. Start from '
          'highest minimum Main/HD historical loaded visibility, then weighted farthest point in closed '
          'common yaw coordinates (nearest selected distance times sqrt(min fraction)); break ties by name. '
          'Actual per-frame visibility = v3.1 supervision, not a detector prediction. Independent unbiased '
          'isotropic pixel noise per coordinate. Geometry-only: profile unknown TCP X/Y, rotation, jaw. '
          'Bayesian: independent local angular priors per component 2deg and jaw 1.15deg, no translation '
          'prior. Invert the quantile of the frame-specific posterior bounds numerically for target precision.')


def guard():
    names = {f'ep{i:05d}' for i in EPISODES}
    def deny(event,args):
        if event not in ('open','os.listdir','os.scandir') or not isinstance(args[0],(str,bytes)):
            return
        parts = [x.lower() for x in Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).parts]
        if any(x in ('d_cal','d_val','h1_holdout') or x.startswith(('s1c_eval_dcal_','s1b_calibration_')) for x in parts):
            raise PermissionError('evaluation artifacts/splits locked')
        for i,p in enumerate(parts[:-1]):
            if p in ('d_train','_s1c_replay_v1') and Path(parts[i+1]).stem not in names:
                raise PermissionError('outside registered training replay')
    sys.addaudithook(deny)
    io.bind('D_train')
    spec = io.read(data.checked(data.PROTOCOL_PATH.with_name('markerless_stage1_v1_2.json'),err.SIGNED))
    for name in ('v1','v1_1'):
        pins = spec['predecessors']
        data.checked(data.REPO/pins[name+'_path'],pins[name+'_sha256'])


def cohort():
    replay_dir = io.ROOT/'s1c_replay_v1'
    rep = io.read(data.checked(replay_dir/'replay.json',REPLAY_SHA))
    audit = io.read(data.checked(data.ROOT/'audit_v2.json',data.AUDIT_SHA256))
    capture = io.read(data.checked(data.ROOT/'capture.json',audit['capture_sha256']))
    if not audit['passed'] or set(map(int,rep['verified']))!=set(EPISODES):
        raise ValueError('wrong cohort')
    eps = []
    for i in EPISODES:
        tag = f'ep{i:05d}'
        path = 'D_train/'+tag+'.json'
        rec = io.read(data.checked(data.ROOT/path,capture['outcomes'][path]['manifest_sha256']))
        vf = io.read(data.checked(replay_dir/(tag+'_verified.json'),rep['verified'][str(i)]))
        folder = STORE.parent/'D_train'/tag/'markerless_v2_continued'
        side = STORE.parent/'_s1c_replay_v1'/tag
        if (rec['episode']['split']!='D_train' or rec['episode']['index']!=i or Path(rec['out'])!=folder or
            len(rec['frames'])!=len(vf['frames']) or vf['index']!=i):
            raise ValueError('episode manifest mismatch')
        ref = [r['name'] for r in rec['frames']].index(rec['reference_frame'])
        for r,s in zip(rec['frames'],vf['frames']):
            if (Path(r['name']).name!=r['name'] or s['name']!='label_'+r['name'] or s['frame_sha256']!=r['sha256']):
                raise ValueError('unpaired sidecar')
        eps.append((i,folder,side,ref,rec['frames'],vf['frames']))
    return eps


def quant(values,percentiles=(10,50,90)):
    v = [x for x in values if x is not None]
    return dict(n=len(v),**{f'p{p}':float(np.percentile(v,p)) if v else None for p in percentiles})


def fraction(n,d):
    return float(n/d) if d else None


def raster(cam,faces,k):
    out = np.full((data.SIZE,data.SIZE),np.inf)
    if len(faces):
        q = np.divide(1.,cam[:,2],out=np.zeros(len(cam)),where=cam[:,2]>1e-5)
        verts = np.column_stack((k[2:]-cam[:,:2]*q[:,None]*k[:2],q))
        kernel()(verts,np.ascontiguousarray(faces,dtype=np.int32),len(faces),data.SIZE,data.SIZE,FACTOR,out)
    return out


def scene_layers(a,p,M,cad,k):
    rt,t = a[p+'cam_R'],a[p+'cam_t']
    pitch = raster((cad['pitch_mesh_V']@M[:,:3].T+M[:,3]-t)@rt,cad['pitch_mesh_F'],k)
    nodes = a['label_nodes'].reshape(-1,3)
    alive = {(min(i,j),max(i,j)) for i,j,ok in a['label_tissue_alive'] if ok}
    faces = [idx for idx,edges in _SURFACE_TRIS if all(e in alive for e in edges)] if len(nodes) else []
    return pitch,raster((nodes-t)@rt,faces,k)


def residuals(z,rz,raw,mask,oracle,train_mask,pitch,sheet,far):
    good = np.isfinite(rz)&valid(z,far)
    px = dict(detector=good&mask,oracle=good&oracle,detector_oracle_intersection=good&mask&oracle,
              detector_without_oracle=good&mask&~oracle)
    residual = {k:1000*(z[m].astype(float)-rz[m]) for k,m in px.items()}
    neg = px['detector'].copy()
    neg[neg] = residual['detector']<-.5
    raw_ok = valid(raw,far)
    wr,sh = pitch<rz,sheet<rz
    w = wr&raw_ok&(abs(raw-pitch)<=.0005)
    t = sh&raw_ok&(abs(raw-sheet)<=.0005)
    def count(m):
        return int(np.count_nonzero(neg&m))
    attrs = dict(denominator=int(neg.sum()),training_unknown_255=count(train_mask==255),
        oracle_visible=count(oracle),wrist_projected=count(np.isfinite(pitch)),sheet_projected=count(np.isfinite(sheet)),
        wrist_nearer=count(wr),sheet_nearer=count(sh),nearer_union=count(wr|sh),
        wrist_raw_supported=count(w),sheet_raw_supported=count(t),both_raw_supported=count(w&t),
        either_raw_supported=count(w|t),unattributed=count(~(w|t)),
        unknown255_wrist_supported=count((train_mask==255)&w),unknown255_sheet_supported=count((train_mask==255)&t))
    return residual,attrs


def gate_flags(rgb,z,intr,tcp,tips,mask,rz,crop):
    h,w = z.shape
    far = intr[3]
    def patch(x):
        if not np.isfinite(x).all() or not 0<x[2]<far:
            return None
        u,v = np.rint([w/2-.5,h/2-.5]-intr[2]*x[:2]/x[2]).astype(int)
        return (u,v) if 4<=u<w-4 and 4<=v<h-4 else None
    here = patch(tcp)
    f = dict(tcp_bounds=here is None,central_foreground=False,specular_empty_centre=False,ring_foreground=False)
    if here is not None:
        u,v = here
        nine = z[v-4:v+5,u-4:u+5]
        centre = nine[3:6,3:6]
        ds = centre[valid(centre,far)].astype(float)
        ring = nine[valid(nine,far)].astype(float)
        f['central_foreground'] = bool(len(ds) and np.max(1000*(ds-tcp[2])) < -3)
        f['specular_empty_centre'] = bool(not len(ds) and (rgb[v-1:v+2,u-1:u+2].min(2)>240).any())
        f['ring_foreground'] = bool(not len(ds) and len(ring) and np.max(1000*(ring-tcp[2])) < -3)
    iou = solver.iou(mask,rz)
    surf = surface(z[crop],mask,rz,far)
    f.update(silhouette_iou=iou<.5,surface_support_lt10=surf['n']<10,
             surface_median_bias=None if not surf['n'] else abs(surf['bias_m'])>.0005,
             surface_spread=None if not surf['n'] else surf['mad_m']>.0015)
    tip_in = {}
    for name,t in zip(('plus','minus'),tips):
        at = patch(t)
        tip_in[name] = at is not None
        near = False
        if at is not None:
            u,v = at
            d = z[v-1:v+2,u-1:u+2]
            ds = d[valid(d,far)].astype(float)
            near = bool(len(ds) and np.max(1000*(ds-t[2])) < -3)
        f['tip_'+name] = near
    first = next((key for key,val in f.items() if val),'ok')
    if first.startswith('tip_'):
        first = 'blade_tip_foreground'
    real = gate(rgb,z,intr,tcp,tips,mask,rz,rank=7,iou=iou,surface_crop=crop)
    if first!=real:
        raise ValueError('independent predicates disagree with frozen gate: '+first+' vs '+real)
    return dict(flags=f,first=real,iou=iou,tip_patch_in_bounds=tip_in,surface=surf,
                no_plus_reject=any(v for k,v in f.items() if k!='tip_plus'),
                tips_either=f['tip_plus'] or f['tip_minus'],tips_both=f['tip_plus'] and f['tip_minus'])


def solve_control(reader,output,k,rgb,depth,intr,oracle,mode):
    """Private function bindings isolate the two scorer interventions; no module is patched."""
    sampled,fit = [],{}
    def cut(*args):
        mesh,A,b,jaw,K,rz,z,use = args
        new = (valid(z,intr[3])&oracle if mode=='oracle_hits_gate' else
               use&(z>=rz-.001) if mode=='trim_hits' else use)
        sampled.append(int(np.count_nonzero(new&np.isfinite(rz))))
        return solver.hits(mesh,A,b,jaw,K,rz,z,new)
    def observe(rgb,z,native,tcp,tips,mask,rz,*,rank,iou,surface_crop):
        if mode=='oracle_hits_gate':
            mask,iou = oracle,solver.iou(oracle,rz)
        fit.update(tcp=tcp.tolist(),iou=iou)
        return gate(rgb,z,native,tcp,tips,mask,rz,rank=rank,iou=iou,surface_crop=surface_crop)
    base = solver.Reader.estimate
    scorer = FunctionType(base.__code__,dict(base.__globals__,hits=cut,gate=observe),base.__name__)
    scorer.__kwdefaults__ = base.__kwdefaults__
    res = scorer(reader,output,k,intr[3],rgbd=(rgb,depth,intr))
    return dict(accepted=res['accepted'],reason=res['reason'],fitted_tcp=fit.get('tcp'),iou=fit.get('iou'),
                overlap_per_outer_step=sampled)


def pixel_stats(rows):
    x = np.concatenate(rows) if rows else np.empty(0)
    med = float(np.median(x)) if len(x) else None
    return dict(pixels=len(x),median_mm=med,mad_mm=float(np.median(abs(x-med))) if len(x) else None,
                lt_minus_0p5=fraction((x<-.5).sum(),len(x)),lt_minus_1=fraction((x< -1).sum(),len(x)),
                gt_plus_0p5=fraction((x>.5).sum(),len(x)),frame_medians_mm=quant([np.median(v) for v in rows if len(v)]))


def paired_change(rows,arm,accepted):
    clusters = defaultdict(list)
    for r in rows:
        a,b = (r['fits'][k] for k in ('baseline',arm))
        if a['dz_mm'] is not None and b['dz_mm'] is not None and (not accepted or a['accepted'] and b['accepted']):
            clusters[r['index']].append((a['dz_mm'],b['dz_mm']))
    if not clusters:
        return dict(n=0)
    vals = list(map(np.array,clusters.values()))
    a,b = np.concatenate(vals).T
    rng = np.random.default_rng(329)
    shifts = [np.median(np.concatenate([vals[j][:,1]-vals[j][:,0] for j in rng.integers(len(vals),size=len(vals))]))
              for _ in range(2000)]
    return dict(n=len(a),episodes=len(vals),baseline_dz_mm=quant(a),control_dz_mm=quant(b),
        paired_shift_mm=quant(b-a),median_shift_cluster_ci95_mm=np.percentile(shifts,[2.5,97.5]).tolist(),
        median_change_abs_dz_mm=float(np.median(abs(b)-abs(a))))


def summarize(rows):
    out = dict(frames=len(rows),surface_pixels={},gate={},fits={})
    if not rows:
        return out
    for key in rows[0]['residuals']:
        out['surface_pixels'][key] = pixel_stats([r['residuals'][key] for r in rows])
    attr = Counter()
    for r in rows:
        attr.update(r['attribution'])
    out['negative_attribution'] = dict(counts=dict(attr),fractions={k:fraction(v,attr['denominator']) for k,v in attr.items()})
    for key in MASKS:
        g = [r['gates'][key] for r in rows]
        out['gate'][key] = dict(first_reasons=dict(Counter(a['first'] for a in g)),
            independent_reject={f:sum(bool(a['flags'][f]) for a in g) for f in g[0]['flags']},
            undefined={f:sum(a['flags'][f] is None for a in g) for f in g[0]['flags']},
            tip_out_of_bounds={s:sum(not a['tip_patch_in_bounds'][s] for a in g) for s in ('plus','minus')},
            both_tips_reject=sum(a['tips_both'] for a in g),either_tip_reject=sum(a['tips_either'] for a in g),
            minus_only=sum(a['flags']['tip_minus'] and not a['flags']['tip_plus'] for a in g),
            plus_only=sum(a['flags']['tip_plus'] and not a['flags']['tip_minus'] for a in g),
            rejected_without_plus=sum(a['no_plus_reject'] for a in g),iou=quant([a['iou'] for a in g]),
            surface_bias_mm=quant([a['surface']['bias_m']*1000 for a in g if a['surface']['n']]),
            surface_mad_mm=quant([a['surface']['mad_m']*1000 for a in g if a['surface']['n']]))
    n,d = np.sum([r['pitch_adjusted'] for r in rows],axis=0).tolist()
    out['pitch_adjusted_coverage'] = dict(visible_and_unblocked=n,unblocked=d,pooled=fraction(n,d),
                                          frame_ratio=quant([fraction(*r['pitch_adjusted']) for r in rows]))
    for arm in ARMS:
        fits = [r['fits'][arm] for r in rows]
        count = sum(f['accepted'] for f in fits)
        out['fits'][arm] = dict(accepted=count,rate=fraction(count,len(rows)),reasons=dict(Counter(f['reason'] for f in fits)),
            gate_reaching_dz_mm=quant([f['dz_mm'] for f in fits]),
            accepted_dz_mm=quant([f['dz_mm'] for f in fits if f['accepted']]))
        if arm!='baseline' and len(rows)>=18:
            out['fits'][arm].update(paired_gate_reaching=paired_change(rows,arm,False),
                                    paired_accepted=paired_change(rows,arm,True))
    return out


def feature_sets(cad,support):
    retained = support['retained']
    counts = support['counts']
    pool = [p for p in library(cad,retained) if
            min(counts[v][p['name']]['loaded_fraction'] for v in data.VIEWS)>=.40]
    if len(pool)!=support['qualified_candidates'] or len(pool)!=430:
        raise ValueError('selection must start with the registered 430 candidates')
    pool.sort(key=lambda p:p['name'])
    xyz = np.array([p['xyz'] for p in pool])+cad['hinge_Y']
    freq = np.array([min(counts[v][p['name']]['loaded_fraction'] for v in data.VIEWS) for p in pool])
    chosen = [int(freq.argmax())]
    distance = np.full(len(pool),np.inf)
    while len(chosen)<32:
        distance = np.minimum(distance,np.linalg.norm(xyz-xyz[chosen[-1]],axis=1))
        chosen.append(int(np.argmax(distance*np.sqrt(freq))))
    selected = [pool[i] for i in chosen]
    extra = list({p['name']:p for p in support['selected']+selected}.values())
    names = support['features'][:len(support['features'])-len(support['selected'])]+[p['name'] for p in extra]
    configs = {11:support['features'],24:[p['name'] for p in selected[:24]],32:[p['name'] for p in selected]}
    idx = {n:[names.index(x) for x in group] for n,group in configs.items()}
    pts,sides = material(cad,retained+extra)
    closed = articulated(pts,sides,cad['hinge_Y'],0.)
    details = {}
    for n,ids in idx.items():
        mm = 1000*closed[ids]
        dd = np.linalg.norm(mm[:,None]-mm[None],axis=2)[np.triu_indices(n,1)]
        details[n] = dict(features=[dict(name=names[i],side=int(sides[i]),xyz_closed_yaw_mm=(closed[i]*1000).tolist(),
            registered_loaded_fraction={v:counts[v][names[i]]['loaded_fraction'] for v in data.VIEWS}) for i in ids],
            xyz_span_mm=np.ptp(mm,axis=0).tolist(),diameter_mm=float(dd.max()),minimum_separation_mm=float(dd.min()),
            principal_rms_spread_mm=(np.linalg.svd(mm-mm.mean(0),compute_uv=False)/np.sqrt(n)).tolist())
    return extra,pts,sides,idx,details


ANG_SIGMA = np.deg2rad([2.,2.,2.,1.15])


def optical_info(J):
    """Eliminate free transverse shifts, then marginalize the four angular nuisance directions."""
    if not len(J):
        return dict(orth=0.,s2=[],coef2=[])
    H = J[:,[0,1,2,6]]*ANG_SIGMA
    X = np.column_stack((J[:,5],H))
    xy = J[:,3:5]
    X -= xy@np.linalg.lstsq(xy,X,rcond=1e-12)[0]
    if np.linalg.norm(X[:,0])<1e-8:
        return dict(orth=0.,s2=[],coef2=[])
    U,s,_ = np.linalg.svd(X[:,1:],full_matrices=False)
    good = s>max(float(s[0])*1e-10,1e-12)
    u,c = U[:,good],X[:,0]
    coef = u.T@c
    orth = np.linalg.norm(c-u@coef)
    if orth<1e-8:
        orth = 0.
    model = dict(orth=float(orth**2),s2=(s[good]**2).tolist(),coef2=(coef**2).tolist())
    # Independent Schur/profile check in the augmented pixel+prior system.
    for sigma in (.1,1.):
        design = np.vstack((J/sigma,np.diag([*np.reciprocal(ANG_SIGMA[:3]),0.,0.,0.,1/ANG_SIGMA[3]])[[0,1,2,6]]))
        nuisance = design[:,[0,1,2,3,4,6]]
        projected = design[:,5]-nuisance@np.linalg.lstsq(nuisance,design[:,5],rcond=1e-12)[0]
        fisher = model['orth']/sigma**2+np.sum(np.asarray(model['coef2'])/(sigma**2+np.asarray(model['s2'])))
        if not np.isclose(projected@projected,fisher,rtol=1e-7,atol=1e-8):
            raise ArithmeticError('posterior depth information mismatch')
    return model


def bound_tables(infos):
    orth = np.array([m['orth'] for m in infos])
    s2,c2 = (np.array([m[k]+[0.]*(4-len(m[k])) for m in infos]) for k in ('s2','coef2'))
    def bounds(sigma,prior):
        info = orth/sigma**2
        if prior:
            info += np.sum(c2/(sigma**2+s2),axis=1)
        return np.divide(1000.,np.sqrt(info),out=np.full_like(info,np.inf),where=info>0)
    def order(v,p):
        v = np.sort(v)
        at = (len(v)-1)*p/100
        lo,hi = v[int(np.floor(at))],v[int(np.ceil(at))]
        return lo+(hi-lo)*(at%1) if np.isfinite(hi) else np.inf
    results = {}
    for key,prior in (('image_only',False),('angular_priors_only',True)):
        at1 = bounds(1.,prior)
        out = dict(frames=len(at1),unbounded=int(np.isinf(at1).sum()),at_sigma1_mm={},max_sigma_px={})
        for p in (50,90):
            b = order(at1,p)
            out['at_sigma1_mm']['p'+str(p)] = float(b) if np.isfinite(b) else None
            thresholds = {}
            for target in (1.5,1.0):
                low,high = 1e-8,2.
                if order(bounds(low,prior),p)>target:
                    thresholds[str(target)] = None
                    continue
                while order(bounds(high,prior),p)<=target:
                    high *= 2
                for _ in range(48):
                    mid = (low+high)/2
                    if order(bounds(mid,prior),p)<=target:
                        low=mid
                    else:
                        high=mid
                thresholds[str(target)] = low
            out['max_sigma_px']['p'+str(p)] = thresholds
        results[key] = out
    return results


def selfcheck():
    rng = np.random.default_rng(913)
    J = rng.normal(size=(22,7))*[40,50,30,2000,2000,300,10]
    m = optical_info(J)
    table = bound_tables([m]*4)
    for key,prior in [('image_only',False),('angular_priors_only',True)]:
        d = np.diag([*np.reciprocal(ANG_SIGMA[:3])**2,0.,0.,0.,1/ANG_SIGMA[3]**2]) if prior else 0.
        out = table[key]
        def direct(sigma):
            return 1000*np.sqrt(np.linalg.inv(J.T@J/sigma**2+d)[5,5])
        np.testing.assert_allclose(out['at_sigma1_mm']['p50'],direct(1.),rtol=1e-8)
        np.testing.assert_allclose(direct(out['max_sigma_px']['p90']['1.5']),1.5,rtol=1e-8)
    # Unconstrained Z indistinguishable from a free X displacement remains unbounded even with angular priors.
    J[:,5] = J[:,3]
    m = optical_info(J)
    assert m['orth']==0. and sum(m['coef2'])<1e-15


def feature_frame(a,p,cad,reader,support,extra,pts,sides,idx,k):
    train_mask,_,seen = labels(a,p,cad,reader.mesh,support['retained'],extra)
    A,b,jaw = pose(a,p)
    tcp = A@cad['tip_Y']+b
    chart = solver.Pose(A,tcp,np.eye(3),cad['hinge_Y'],cad['tip_Y'])
    xyz,J = chart.points(np.r_[np.zeros(6),jaw],pts,sides)
    _,P = solver.pixels(xyz,J,k)
    P = P.reshape(-1,2,7)
    geometry = {}
    for n,ids in idx.items():
        v = seen[ids]
        geometry[n] = dict(visible=v.tolist(),information=optical_info(P[ids][v].reshape(-1,7)))
    return train_mask,geometry


def indexed(rows):
    return {(r['index'],r['frame']):r for r in rows}


@torch.inference_mode()
def main():
    if REG.exists() or OUT.exists():
        raise FileExistsError('diagnostic evidence must be fresh')
    guard()
    selfcheck()
    delivery = io.read(data.checked(RUN/'solver_delivery_v3_2.json',DELIVERY))
    def previous(name):
        path = RUN/name
        return io.read(data.checked(path,delivery['new_files_sha256'][path.relative_to(data.REPO).as_posix()]))
    prev_reg = previous('solver_diag_registration_v3_2.json')
    err.check(prev_reg)
    prev = previous('solver_diag_v3_2.json')
    if prev['passed'] or prev_reg['checkpoint_sha256']!=WEIGHT:
        raise ValueError('unexpected prior decision')
    prior = {v:indexed(prev['frames'][v+'_stream_rgbd']) for v in data.VIEWS}
    ident = {v:indexed(rs) for v,rs in io.read(data.checked(RUN/'oracle_probe_v3_1.json',ORACLE))['frames'].items()}
    del prev
    model,support = load()
    eps = cohort()
    if sum(len(e[4]) for e in eps)!=271 or {str(e[0]):io.fingerprint(e[4]) for e in eps}!=prev_reg['episodes']:
        raise ValueError('frame hashes differ from frozen cohort')
    cad = io.cutter(STORE.parent)
    reader = solver.Reader(cad,support)
    extra,pts,sides,idx,details = feature_sets(cad,support)
    io.write(REG,dict(amendment_sha256=err.SIGNED,episodes=prev_reg['episodes'],checkpoint_sha256=WEIGHT,
        replay_sha256=REPLAY_SHA,delivery_sha256=DELIVERY,oracle_probe_sha256=ORACLE,cad_sha256=io.CAD_SHA,
        support_sha256=data.sha(RUN/'label_support_v3_1.json'),selected=details,method=METHOD,
        source_sha256=io.sources(Path(__file__).name,'s1c_support_v3_1.py','markerless_tool_pose_v3_2.py',
             'raster_v3_1.py','raster_v3_1.cpp','render_twin_unprinted.py','../vision/tcp_occlusion_gate_v1_2.py')))
    rows = defaultdict(list)
    for ix,folder,side,ref,frames,sidecars in eps:
        for i,(rec,sc) in enumerate(zip(frames,sidecars,strict=True)):
            with np.load(data.checked(side/sc['name'],sc['sha256']),allow_pickle=False) as f:
                pitch_pose = f['label_pitch']
            with np.load(data.checked(folder/rec['name'],rec['sha256']),allow_pickle=False) as f:
                a = {k:f[k] for k in f.files if k not in ('sensor_fk_tcp_M','sensor_fk_jaw_rad')}
            for view,p in zip(data.VIEWS,('','hd_')):
                key = ix,rec['name']
                intr = a[p+'intrinsics']
                crop,k = data.native_crop(intr)
                rgb,raw = a[p+'rgb'],a[p+'depth']
                _,depth,_ = data.make_stream_rgbd(rgb,raw,intr,rec['sigma_m'],rec['rgbd_seed'])
                z = depth[crop]
                out = model(torch.from_numpy(data.image_channels(rgb[crop],z))[None].cuda())
                mask = out[0][0].detach().cpu().numpy()>0
                tcp,vis = scorer_visibility(a,p)
                A,b,jaw = pose(a,p)
                tips = articulated(reader.points[1:3],reader.sides[1:3],cad['hinge_Y'],jaw)@A.T+b
                rz = reader.mesh.render(A,b,jaw,k)
                full = np.isfinite(rz)
                train_mask,geom = feature_frame(a,p,cad,reader,support,extra,pts,sides,idx,k)
                oracle = train_mask==1
                if not np.array_equal(oracle,full&valid(raw[crop],intr[3])&(abs(raw[crop]-rz)<=.0005)):
                    raise ValueError('visible mask mismatch')
                pitch,sheet = scene_layers(a,p,pitch_pose,cad,k)
                residual,attr = residuals(z,rz,raw[crop],mask,oracle,train_mask,pitch,sheet,intr[3])
                gates = {m:gate_flags(rgb,depth,intr,tcp,tips,q,rz,crop) for m,q in zip(MASKS,(mask,oracle))}
                expected = ident[view][key]
                if (expected['vis']!=vis or expected['identity_gate']!=gates['oracle']['first'] or
                    gates['oracle']['surface']!=expected['identity']):
                    raise ValueError('oracle gate or residual disagrees with sealed probe')
                fits = {}
                for arm in ARMS:
                    res = solve_control(reader,out,k,rgb,depth,intr,oracle,arm)
                    fit = res.pop('fitted_tcp')
                    res['dz_mm'] = float(1000*(fit[2]-tcp[2])) if fit is not None else None
                    fits[arm] = res
                    if arm=='baseline':
                        old = prior[view][key]
                        if old['reason']!=res['reason'] or old['visibility']!=vis or old['loaded']!=(i>=ref) or (
                                res['accepted'] and not np.allclose(fit,old['tcp_m'],atol=1e-9,rtol=0)):
                            raise ValueError('baseline no longer matches v3.2 replay')
                unblocked = full&(rz<=pitch)
                rows[view].append(dict(index=ix,frame=rec['name'],loaded=i>=ref,sigma_m=rec['sigma_m'],
                     visibility=vis,residuals=residual,attribution=attr,gates=gates,fits=fits,geometry=geom,
                     pitch_adjusted=[int((oracle&unblocked).sum()),int(unblocked.sum())]))
        print('scored train-only episode',ix,flush=True)
    groups,info = {},{}
    for view,rs in rows.items():
        clear = [r for r in rs if r['visibility']=='coarse_clear']
        blocked = [r for r in rs if r['visibility']=='depth_blocked']
        zero = [r for r in clear if r['sigma_m']==0]
        if (len(rs),len(clear),len(blocked),len(zero))!=(271,253,18,60):
            raise ValueError('replay denominator mismatch')
        groups[view] = {key:summarize(g) for key,g in dict(clear_all=clear,clear_zero=zero,
              clear_loaded=[r for r in clear if r['loaded']],clear_unloaded=[r for r in clear if not r['loaded']],
              zero_loaded=[r for r in zero if r['loaded']],zero_unloaded=[r for r in zero if not r['loaded']],
              depth_blocked=blocked).items()}
        info[view] = {}
        for n in idx:
            gs = [r['geometry'][n] for r in clear]
            seen = np.array([g['visible'] for g in gs],int)
            info[view][n] = dict(visible_points=quant(seen.sum(1)),visible_clear_fraction_by_feature=seen.mean(0).tolist(),
                                  **bound_tables([g['information'] for g in gs]))
        for r in rs:
            r['residuals'] = {name:pixel_stats([x]) for name,x in r['residuals'].items()}
    io.write(OUT,dict(registration_sha256=data.sha(REG),scope=METHOD,available_candidates=430,feature_sets=details,
        groups=groups,geometry=info,frames=rows,comparison_checks='All 542 baseline first reasons, accepted TCPs, '
        'and oracle first reasons/surface statistics reproduced. All independent gate predicates cross-checked '
        'against frozen gate for both mask types.',release=False))
    print('sealed',OUT.name,data.sha(OUT),flush=True)


if __name__=='__main__':
    main()
