"""Paired training-only diagnostic. Truth and optical support enter only after predictions return."""
from collections import defaultdict

import numpy as np
import torch

from check_raster_alignment_v3_1 import pose as scoring_pose
from eval_s1c_dcal_v2 import assess
from eval_s1c_dcal_v3_2 import BASELINE, CRITERIA, DIAG, DOMAINS, FREEZE, REG, WEIGHT, decision, infer, load, scored
from markerless_tool_pose_v3_2 import Pose, Reader, pixels
from raster_v3_1 import RUN
from s1c_oracle_probe_v3 import replay, scorer_visibility
from s1c_support_v3_1 import labels
import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import data, io, local_peaks


def dist(x):
    x = np.asarray(x)
    return dict(n=len(x),p10=float(np.quantile(x,.1)) if len(x) else None,p50=float(np.median(x)) if len(x) else None,
                p90=float(np.quantile(x,.9)) if len(x) else None,rms=float(np.sqrt(np.mean(x*x))) if len(x) else None)


def axes(rows):
    accepted = [r['delta_cam_m'] for r in rows if r['accepted'] and r['visibility']=='coarse_clear']
    d = np.asarray(accepted).reshape(-1,3)*1000.
    out = {key:dist(col) for key,col in zip('XYZ',d.T)}
    out['abs_z_mm'] = dist(abs(d[:,2]))
    bad = d[np.linalg.norm(d,axis=1)>2.]
    out['outliers'] = len(bad)
    out['outliers_z_largest_component'] = int(np.sum(np.argmax(abs(bad),axis=1)==2)) if len(bad) else 0
    return out


def profile_depth(jac):
    # Profile optical Z against rotation, lateral TCP displacement and jaw angle.
    z = jac[:,5]
    nuisance = jac[:,[0,1,2,3,4,6]].copy()
    nuisance /= np.maximum(1e-12,np.linalg.norm(nuisance,axis=0))
    orth = z-nuisance@np.linalg.lstsq(nuisance,z,rcond=1e-10)[0]
    return float(np.linalg.norm(orth))


def optical(a,p,outputs,cad,reader,support,ep,r,vis):
    if vis!='coarse_clear':
        return {}
    _,xy,visible = labels(a,p,cad,reader.mesh,support['retained'],support['selected'])
    A,b,jaw = scoring_pose(a,p)
    tip = cad['tip_Y']
    chart = Pose(A,A@tip+b,np.eye(3),cad['hinge_Y'],tip)
    _,k = data.native_crop(a[p+'intrinsics'])
    xyz,J = chart.points(np.r_[np.zeros(6),jaw],reader.points,reader.sides)
    proj,P = pixels(xyz,J,k)
    P = P.reshape(-1,2,7)
    if not np.allclose(xy[visible],proj[visible],atol=3e-5,rtol=0):
        raise ValueError('supervision/projection convention mismatch')
    results = {}
    for stream,out in outputs.items():
        _,heat,logit = [t[0].detach().float() for t in out]
        seen = ((heat.flatten(1).amax(1)>0)&(logit>0)).cpu().numpy()
        joint = visible&seen
        J = P[joint].reshape(-1,7)
        coeff = profile_depth(J) if joint.sum()>=4 else 0.
        errors = (local_peaks(heat)[joint]-proj[joint]).tolist()
        results[stream] = dict(index=ep['index'],frame=r['name'],named=np.flatnonzero(joint).tolist(),
             annotated=int(visible.sum()),detected=int(seen.sum()),matched=int(joint.sum()),errors_px=errors,
             normalized_z_information_px_per_m=coeff,oracle_fixed_nuisance_px_per_m=float(np.linalg.norm(J[:,5])))
    return results


def uv_summary(rows,names):
    errors = [np.array(r['errors_px']).reshape(-1,2) for r in rows]
    all_err = np.concatenate(errors)
    def sigma(x):
        return float(np.sqrt(np.var(x,axis=0).mean())) if len(x)>1 else None
    sigmas = {i:sigma(np.concatenate([x for x,r in zip(errors,rows) if r['index']!=i])) for i in {r['index'] for r in rows}}
    bound,known = [],[]
    for r in rows:
        s,q = sigmas[r['index']],r['normalized_z_information_px_per_m']
        if q>1e-6 and s is not None:
            bound.append(1000*s/q)
            known.append(1000*s/r['oracle_fixed_nuisance_px_per_m'])
    by_name = defaultdict(list)
    for r in rows:
        for j,e in zip(r['named'],r['errors_px']):
            by_name[names[j]].append(np.linalg.norm(e))
    return dict(clear_frames=len(rows),matched=sum(r['matched'] for r in rows),annotated=sum(r['annotated'] for r in rows),
        detected=sum(r['detected'] for r in rows),radial_px=dist(np.linalg.norm(all_err,axis=1)),sigma_coord_px=sigma(all_err),
        bias_uv_px=all_err.mean(0).tolist(),per_feature_radial_px={k:dist(by_name[k]) for k in names},
        crlb_tcp_z_std_mm=dist(bound),crlb_fixed_nuisance_std_mm=dist(known),unbounded_or_insufficient=len(rows)-len(bound),
        leave_one_episode_out_sigma_px=sigmas)


@torch.inference_mode()
def main():
    err.bind('D_train')
    criteria = io.read(CRITERIA)
    if criteria['paired_v31_replay_sha256']!=BASELINE or criteria['checkpoint_sha256']!=WEIGHT:
        raise ValueError('wrong replay registration')
    baseline = io.read(data.checked(RUN/'replay_check_v3_1.json',BASELINE))
    model,support = load()
    eps = replay()
    cad = io.cutter(eps[0]['folder'].parents[2])
    reader = Reader(cad,support)
    source = io.sources('markerless_tool_pose_v3_2.py','diag_s1c_solver_v3_2.py','eval_s1c_dcal_v3_2.py',
        'markerless_tool_pose_v3_1.py','raster_v3_1.py','raster_v3_1.cpp','s1c_support_v3_1.py',
        's1c_oracle_probe_v3.py','../vision/tcp_occlusion_gate_v1_2.py','../vision/tcp_occlusion_gate_v1_1.py',
        'render_twin_unprinted.py','stage1_errata_v1_2.py')
    io.write(REG,dict(amendment_sha256=err.SIGNED,source_sha256=source,criteria_sha256=data.sha(CRITERIA),
        checkpoint_sha256=WEIGHT,fit_sha256=data.sha(RUN/'fit.json'),replay_v31_sha256=BASELINE,split='D_train',
        episodes={ep['index']:io.fingerprint(ep['frames']) for ep in eps},ablation_not_selectable=True))
    archived = {domain:{(r['index'],r['frame']):r for r in baseline['frames'][domain]} for domain in DOMAINS}
    records,oldrows,points,ablation = (defaultdict(list) for _ in range(4))
    for ep in eps:
        for i,r in enumerate(ep['frames']):
            with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                for v,p in zip(data.VIEWS,('','hd_')):
                    pred,out = infer(a,r,p,model,reader,ablation=True)
                    tcp,vis = scorer_visibility(a,p)
                    optical_rows = optical(a,p,out,cad,reader,support,ep,r,vis)
                    for stream in data.STREAMS:
                        key = v+'_'+stream
                        records[key].append(scored(pred[stream],tcp,vis,ep,i,r))
                        last = archived[key][ep['index'],r['name']]
                        before = scored(last,tcp,vis,ep,i,r)
                        if (last['visibility']!=vis or last['loaded']!=before['loaded'] or
                            (last['accepted'] and abs(last['error_m']-before['error_m'])>1e-10)):
                            raise ValueError('baseline is not paired to the scored exposure')
                        oldrows[key].append(before)
                        if optical_rows:
                            points[key].append(optical_rows[stream])
                    ablation[v].append(scored(pred['flat_box'],tcp,vis,ep,i,r))
        print('paired replay',ep['index'],flush=True)
    after = {k:assess(rs) for k,rs in records.items()}
    before = {k:assess(rs) for k,rs in oldrows.items()}
    if before!=baseline['all']:
        raise ValueError('baseline statistics mismatch')
    comparisons = {}
    for k in DOMAINS:
        common = [(o,n) for o,n in zip(oldrows[k],records[k]) if o['accepted'] and n['accepted']]
        comparisons[k] = dict(old=axes(oldrows[k]),new=axes(records[k]),paired_old=axes([o for o,n in common]),
                              paired_new=axes([n for o,n in common]))
    flat = {v:dict(summary=assess(rs),axes_mm=axes(rs)) for v,rs in ablation.items()}
    checks = decision(after,before)
    passed = all(d['safety'] and d['improved'] for d in checks.values())
    io.write(DIAG,dict(registration_sha256=data.sha(REG),passed=passed,decision=checks,v31=before,v32=after,
             axes_mm=comparisons,flat_box_ablation=flat,
             keypoints={k:uv_summary(rs,support['features']) for k,rs in points.items()},
             frames=records,baseline_frames=oldrows,flat_box_frames=ablation,keypoint_frames=points))
    if passed:
        io.write(FREEZE,dict(amendment_sha256=err.SIGNED,checkpoint_sha256=WEIGHT,diag_sha256=data.sha(DIAG),
                             source_sha256=source,scope='one read-only D_cal evaluation, no holdout'))
    print('release D_cal:',passed,checks,flush=True)


if __name__=='__main__':
    main()
