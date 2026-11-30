"""Freeze, calibrate on held-out D_train, preflight, then (only with a verified release) evaluate D_cal."""
import argparse
from collections import defaultdict

import numpy as np
import torch

from cache_s1c_v4_1 import CACHE, DIAG, DIAG_HASH, MANIFEST
from detector_v4_1 import DetectorV4, observations
from diag_s1c_solver_v3_2 import axes, dist
from eval_s1c_dcal_v2 import assess
from eval_s1c_dcal_v3_2 import DOMAINS, scored
from markerless_tool_pose_v4_1 import Reader
from s1c_oracle_probe_v3 import scorer_visibility
from s1c_oracle_probe_v4_1 import EPISODES, PROOF, RELEASE, RUN, SIGNED, TRAIN, bind, cohort, data, io, require_oracle

REG = RUN/'inference_registration.json'
SIGMA = RUN/'sigma_uv.json'
PRE = RUN/'preflight_271.json'
FREEZE = RUN/'preflight_decision.json'
DEST = io.ROOT/'s1c_eval_dcal_v4_1'
OLD = io.ROOT/'s1c_detector_v3_1/solver_diag_v3_2.json'
OLD_HASH = '06b4e54a8a24ec4b8fdda3aeee9a5b7b001ccf67ae8389ba65450836eaa3c15b'
SOURCES = ('eval_s1c_v4_1.py','markerless_tool_pose_v4_1.py','detector_v4_1.py','cache_s1c_v4_1.py',
           's1c_oracle_probe_v4_1.py','markerless_tool_pose_v3_2.py','markerless_tool_reader_v2.py',
           'eval_s1c_dcal_v3_2.py','eval_s1c_dcal_v2.py','diag_s1c_solver_v3_2.py','s1c_oracle_probe_v3.py',
           'markerless_stage1_data.py','render_twin_unprinted.py','raster_v3_1.py','raster_v3_1.cpp',
           '../vision/tcp_occlusion_gate_v1_3_1.py')


def models():
    require_oracle()
    fit = io.read(RUN/'fit.json')
    reg = io.read(data.checked(RUN/'training_registration.json',fit['registration_sha256']))
    if (reg['amendment_sha256']!=SIGNED or set(reg['train'])!=TRAIN or set(reg['held_out'])!=set(EPISODES) or
        fit['epochs']!=reg['epochs'] or fit['epochs']!=20 or fit['held_out_gradient_exposures']!=0 or
        set(fit['weights'])!=set(data.VIEWS)):
        raise ValueError('incomplete frozen fit')
    for k,h in reg['source_sha256'].items():
        data.checked(io.HERE/k,h)
    data.checked(RELEASE,reg['criteria_sha256'])
    receipts = io.read(data.checked(MANIFEST,reg['cache_sha256']))
    support = io.read(data.checked(RUN/'cache_registration.json',receipts['registration_sha256']))
    data.checked(PROOF,support['oracle_sha256'])
    nets = {}
    for v in data.VIEWS:
        state = torch.load(data.checked(RUN/f'detector_v4_{v}.pt',fit['weights'][v]),weights_only=True,map_location='cpu')
        if (state['view']!=v or state['registration_sha256']!=fit['registration_sha256'] or state['epochs']!=20):
            raise ValueError('wrong camera model')
        net = DetectorV4(v).eval().cuda().to(memory_format=torch.channels_last).requires_grad_(False)
        net.load_state_dict(state['model'])
        nets[v] = net
    return nets,fit,receipts['receipts'],support


def detect(net,rgb,depth):
    inputs = data.image_channels(rgb,depth)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        output = net(torch.from_numpy(inputs)[None].cuda().contiguous(memory_format=torch.channels_last))
    return observations(output)


def register():
    limits = io.read(data.checked(DIAG,DIAG_HASH))['geometry']
    io.write(REG,dict(amendment_sha256=SIGNED,criteria_sha256=data.sha(RELEASE),oracle_sha256=data.sha(PROOF),
        fit_sha256=data.sha(RUN/'fit.json'),paired_report_sha256=OLD_HASH,geometric_report_sha256=DIAG_HASH,
        source_sha256=io.sources(*SOURCES),rules=dict(blocked_false_accept=0,rgbd_clear_coverage_min=.80,
        rgbd_abs_signed_z_median_max_exclusive_mm=.20,fk_clear_coverage_min=.85,fk_p50_max_exclusive_m=.0012,
        accepted_outlier_rate_max_exclusive=.05,fk_sigma_max_px={v:limits[v]['32']['angular_priors_only']
            ['max_sigma_px']['p90']['1.5'] for v in data.VIEWS})))


def verify_registration():
    reg = io.read(REG)
    if reg['amendment_sha256']!=SIGNED or reg['source_sha256']!=io.sources(*SOURCES):
        raise ValueError('inference implementation changed')
    for path,key in ((RELEASE,'criteria_sha256'),(PROOF,'oracle_sha256'),(RUN/'fit.json','fit_sha256'),(OLD,'paired_report_sha256'),
                     (DIAG,'geometric_report_sha256')):
        data.checked(path,reg[key])
    return reg


def heldout_episodes():
    return [dict(index=i,folder=folder,reference=ref,frames=frames) for i,folder,_,ref,frames,_ in cohort()]


def calibrate(nets,receipts,eps,fit):
    oracle = io.read(PROOF)['frames']
    visibility = {(v,r['index'],r['sha256']):r['visibility'] for v,rs in oracle.items() for r in rs}
    by_id = {(r['view'],r['index']):r for r in receipts if r['role']=='held_out'}
    if len(by_id)!=32:
        raise ValueError('incomplete held-out receipt set')
    values,counts = defaultdict(list),defaultdict(lambda:np.zeros(3,np.int64))
    for ep in eps:
        i = ep['index']
        if i not in EPISODES or i in TRAIN:
            raise ValueError('not a held-out episode')
        for view in data.VIEWS:
            r = by_id[view,i]
            if r['file']!=f'ep{i:05d}_{view}.npz' or r['frame_sha256']!=io.fingerprint(ep['frames']):
                raise ValueError('unpaired keypoint cache')
            with np.load(data.checked(CACHE/r['file'],r['sha256']),allow_pickle=False) as cache:
                rgb,z = cache['rgb'],cache['z']
                predictions = [(j,{s:detect(nets[view],rgb[j],z[j] if s=='stream_rgbd' else None)[1:]
                                    for s in data.STREAMS}) for j,row in enumerate(ep['frames'])
                               if visibility[view,i,row['sha256']]=='coarse_clear']
                xy,ok = cache['xy'],cache['ok']
            for j,streams in predictions:
                for stream,(uv,seen) in streams.items():
                    common = seen&ok[j]
                    key = view+'_'+stream
                    values[key].append((uv[common]-xy[j,common]).astype(float))
                    counts[key] += np.array([seen.sum(),ok[j].sum(),common.sum()])
    summary = {}
    for k in DOMAINS:
        if len(values[k])!=253:
            raise ValueError('wrong calibration cohort')
        err = np.concatenate(values[k])
        sigma = float(np.sqrt(err.var(0).mean())) if len(err)>1 else None
        summary[k] = dict(sigma_coord_px=sigma if sigma and np.isfinite(sigma) else None,
                          clear_frames=len(values[k]),detected=int(counts[k][0]),label_visible=int(counts[k][1]),
                          matched=int(counts[k][2]),radial_px=dist(np.linalg.norm(err,axis=1)),
                          mean_signed_uv_px=err.mean(0).tolist() if len(err) else None)
    io.write(SIGMA,dict(registration_sha256=data.sha(REG),weights=fit['weights'],domains=summary,
        method='Pooled sqrt((var(du)+var(dv))/2), centred by axis; only detected AND label-visible points on '
        '253 clear held-out exposures, no gradient or threshold selection. Fit and calibration episodes disjoint.'))
    return summary


def solve(net,reader,sensor,rec,p,stream,sigma):
    intr,rgb = sensor[p+'intrinsics'],sensor[p+'rgb']
    crop,k = data.native_crop(intr)
    if stream=='stream_rgbd':
        _,depth,_ = data.make_stream_rgbd(rgb,sensor[p+'depth'],intr,rec['sigma_m'],rec['rgbd_seed'])
        obs = detect(net,rgb[crop],depth[crop])
        return reader.estimate(obs,k,intr[3],rgbd=(rgb,depth,intr))
    if stream!='stream_rgb_fk':
        raise ValueError('unknown stream')
    obs = detect(net,rgb[crop],None)
    if sigma is None:
        return dict(accepted=False,reason='no_frozen_optical_sigma')
    cam,t = sensor[p+'cam_R'],sensor[p+'cam_t']
    tcp = sensor['sensor_fk_tcp_M'].copy()
    tcp[:3,:3],tcp[:3,3] = cam.T@tcp[:3,:3],cam.T@(tcp[:3,3]-t)
    return reader.estimate(obs,k,intr[3],prior=(tcp,float(sensor['sensor_fk_jaw_rad']),cam.T),sigma=sigma)


def evaluate(eps,nets,reader,sigmas):
    rows = defaultdict(list)
    for ep in eps:
        for j,rec in enumerate(ep['frames']):
            with np.load(data.checked(ep['folder']/rec['name'],rec['sha256']),allow_pickle=False) as a:
                for view,p in zip(data.VIEWS,('','hd_')):
                    shared = {p+k:a[p+k] for k in ('intrinsics','rgb')}
                    preds = {}
                    for stream in data.STREAMS:
                        key = view+'_'+stream
                        allowed = ((p+'depth',) if stream=='stream_rgbd' else
                                   (p+'cam_R',p+'cam_t','sensor_fk_tcp_M','sensor_fk_jaw_rad'))
                        preds[key] = solve(nets[view],reader,{**shared,**{k:a[k] for k in allowed}},rec,p,
                                           stream,sigmas[key]['sigma_coord_px'])
                    tcp,vis = scorer_visibility(a,p)
                    for key,res in preds.items():
                        rows[key].append(scored(res,tcp,vis,ep,j,rec))
        print('scored episode',ep['index'],flush=True)
    return rows


def groups(rows):
    return {k:dict(**assess(rs),axes_signed_mm=axes(rs),coverage_all=sum(r['accepted'] for r in rs)/len(rs))
            for k,rs in rows.items()}


def checks(whole,sigmas,rules):
    out = {}
    for k in DOMAINS:
        g = whole[k]
        good = (g['frames'],g['clear'],g['blocked'],g['blocked_rejected'],g['blocked_false_accept'])==(271,253,18,18,0)
        e = g['clear_tcp']
        tests = dict(blocked=good,outliers=e['n']>0 and e['outlier_gt_2mm_rate']<rules['accepted_outlier_rate_max_exclusive'])
        if k.endswith('rgbd'):
            dz = g['axes_signed_mm']['Z']['p50']
            tests.update(coverage=g['clear_coverage']>=rules['rgbd_clear_coverage_min'],
                signed_z=dz is not None and abs(dz)<rules['rgbd_abs_signed_z_median_max_exclusive_mm'])
        else:
            sigma = sigmas[k]['sigma_coord_px']
            tests.update(coverage=g['clear_coverage']>=rules['fk_clear_coverage_min'],
                p50=e['p50_m'] is not None and e['p50_m']<rules['fk_p50_max_exclusive_m'],
                sigma=sigma is not None and 0<sigma<=rules['fk_sigma_max_px'][k.split('_')[0]])
        out[k] = tests
    return out


def passed(result):
    return set(result)==set(DOMAINS) and all(all(t.values()) for t in result.values())


def comparison(rows):
    old = io.read(data.checked(OLD,OLD_HASH))
    comp = {}
    for k in DOMAINS:
        comp[k] = {}
        for version,name in (('v31','baseline_frames'),('v32','frames')):
            prior = {(r['index'],r['frame']):r for r in old[name][k]}
            pairs = [(prior[r['index'],r['frame']],r) for r in rows[k]]
            if len(prior)!=271 or len(pairs)!=271 or any(a['visibility']!=b['visibility'] for a,b in pairs):
                raise ValueError('comparison is not paired')
            common = [(a,b) for a,b in pairs if a['accepted'] and b['accepted'] and a['visibility']=='coarse_clear']
            comp[k][version] = dict(baseline=old[version][k],common_clear_accepted=len(common),
                common_old_tcp_mm=dist([a['error_m']*1000 for a,b in common]),
                common_new_tcp_mm=dist([b['error_m']*1000 for a,b in common]))
    return comp


def preflight():
    bind()
    nets,fit,receipts,support = models()
    register()
    reg = verify_registration()
    eps = heldout_episodes()
    sigmas = calibrate(nets,receipts,eps,fit)
    reader = Reader(io.cutter(CACHE.parent),support['features'])
    rows = evaluate(eps,nets,reader,sigmas)
    whole = groups(rows)
    result = checks(whole,sigmas,reg['rules'])
    io.write(PRE,dict(registration_sha256=data.sha(REG),sigma_sha256=data.sha(SIGMA),weights=fit['weights'],
        all=whole,loaded=groups({k:[r for r in rs if r['loaded']] for k,rs in rows.items()}),sigma=sigmas,
        comparison=comparison(rows),checks=result,release_dcal=passed(result),frames=rows))
    io.write(FREEZE,dict(status='RELEASE_D_CAL_ONCE' if passed(result) else 'BLOCKED_AT_D_TRAIN',
        preflight_sha256=data.sha(PRE),registration_sha256=data.sha(REG),weights=fit['weights'],release_holdout=False))
    print('D_cal release',passed(result),result,flush=True)


def authorize():
    decision = io.read(FREEZE)
    report = io.read(data.checked(PRE,decision['preflight_sha256']))
    reg = verify_registration()
    calibration = io.read(data.checked(SIGMA,report['sigma_sha256']))
    fit = io.read(RUN/'fit.json')
    result = checks(report['all'],calibration['domains'],reg['rules'])
    if (decision['status']!='RELEASE_D_CAL_ONCE' or not passed(result) or result!=report['checks'] or
        not report['release_dcal'] or not all(q['registration_sha256']==data.sha(REG) for q in (decision,report,calibration)) or
        not all(q['weights']==fit['weights'] for q in (decision,report,calibration))):
        raise PermissionError('D_cal locked: all preflight criteria required')
    return calibration['domains']


def dcal():
    sigmas = authorize()
    bind('D_cal')
    nets,fit,_,support = models()
    reader = Reader(io.cutter(CACHE.parent),support['features'])
    DEST.mkdir(exist_ok=False)
    io.write(DEST/'registration.json',dict(freeze_sha256=data.sha(FREEZE),weights=fit['weights'],scope='once, frozen inference'))
    rows = evaluate(data.split_manifest('D_cal'),nets,reader,sigmas)
    whole = groups(rows)
    if any((g['frames'],g['blocked'])!=(670,27) for g in whole.values()):
        raise ValueError('unregistered D_cal population')
    io.write(DEST/'evaluation.json',dict(registration_sha256=data.sha(DEST/'registration.json'),
        all=whole,loaded=groups({k:[r for r in rs if r['loaded']] for k,rs in rows.items()}),frames=rows,
        all_27_rejected={k:g['blocked_rejected']==27 for k,g in whole.items()},release_holdout=False))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split',required=True,choices=['D_train','D_cal'])
    split = parser.parse_args().split
    torch.set_num_threads(2)
    preflight() if split=='D_train' else dcal()


if __name__=='__main__':
    main()
