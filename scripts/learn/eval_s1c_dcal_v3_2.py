"""One read-only conditional D_cal run. No optimizer updates, dataset search or fallback candidate."""
from collections import defaultdict

import numpy as np
import torch

from eval_s1c_dcal_v2 import assess
from markerless_tool_pose_v3_1 import DetectorV3_1
from markerless_tool_pose_v3_2 import Reader
from raster_v3_1 import RUN
from s1c_oracle_probe_v3 import scorer_visibility
from s1c_support_v3_1 import require_oracle
import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import io, data

CRITERIA = RUN/'solver_criteria_v3_2.json'
REG = RUN/'solver_diag_registration_v3_2.json'
DIAG = RUN/'solver_diag_v3_2.json'
FREEZE = RUN/'solver_freeze_v3_2.json'
DEST = io.ROOT/'s1c_eval_dcal_v3_2'
WEIGHT = 'd7b32ec4b86b37e872cee4ab97a452c73f3c703fe9ced70ad9f75357c27784b1'
BASELINE = '1f26647698b067bdc20a689b84455a7bf0dd1c8ebfe6bbb7f0816bd5dc15fadb'
DOMAINS = tuple(v+'_'+s for v in data.VIEWS for s in data.STREAMS)


def load():
    require_oracle()
    fit = io.read(data.checked(RUN/'fit.json','9d2a132ab5da56bf139441a4492c566b308028d11ecaba5fdef8263fcdf28d09'))
    reg = io.read(data.checked(RUN/'registration.json',fit['registration_sha256']))
    err.check(reg)
    support = io.read(data.checked(RUN/'label_support_v3_1.json',reg['support_sha256']))
    weights = torch.load(data.checked(fit['checkpoint'],WEIGHT),map_location='cpu',weights_only=True)
    if weights['registration_sha256']!=fit['registration_sha256'] or fit['sha256']!=WEIGHT:
        raise ValueError('unbound detector')
    model = DetectorV3_1(len(support['features'])).cuda().eval().requires_grad_(False)
    model.load_state_dict(weights['model'])
    return model,support


def infer(a,rec,p,model,reader,ablation=False):
    intr,rgb = a[p+'intrinsics'],a[p+'rgb']
    crop,k = data.native_crop(intr)
    outputs,pred = {},{}
    for stream in data.STREAMS:
        if stream=='stream_rgbd':
            _,z,_ = data.make_stream_rgbd(rgb,a[p+'depth'],intr,rec['sigma_m'],rec['rgbd_seed'])
            channels = data.image_channels(rgb[crop],z[crop])
            args = dict(rgbd=(rgb,z,intr))
        else:
            cam,t = a[p+'cam_R'],a[p+'cam_t']
            tcp = a['sensor_fk_tcp_M'].copy()
            tcp[:3,:3],tcp[:3,3] = cam.T@tcp[:3,:3],cam.T@(tcp[:3,3]-t)
            args = dict(prior=(tcp,float(a['sensor_fk_jaw_rad']),cam.T))
            channels = data.image_channels(rgb[crop],None)
        outputs[stream] = model(torch.from_numpy(channels)[None].cuda())
        pred[stream] = reader.estimate(outputs[stream],k,intr[3],**args)
        if ablation and stream=='stream_rgb_fk':
            pred['flat_box'] = reader.estimate(outputs[stream],k,intr[3],**args,flat_box=True)
    return pred,outputs


def scored(res,tcp,vis,ep,i,r):
    d = (np.asarray(res['tcp_m'])-tcp) if res['accepted'] else None
    return dict(res,index=ep['index'],frame=r['name'],loaded=i>=ep['reference'],visibility=vis,
                error_m=float(np.linalg.norm(d)) if d is not None else None,
                delta_cam_m=d.tolist() if d is not None else None)


def decision(new,old):
    result = {}
    for domain in DOMAINS:
        n,o = new[domain],old[domain]
        a,b = n['clear_tcp']['outlier_gt_2mm_rate'],o['clear_tcp']['outlier_gt_2mm_rate']
        coverage = n['clear_coverage']-o['clear_coverage']
        safety = (n['frames'],n['clear'],n['blocked'],n['blocked_rejected'],n['blocked_false_accept'])==(271,253,18,18,0)
        good = a is not None and b is not None and (
            (coverage>=.10 and a-b<=.02) if domain.endswith('rgbd') else
            ((b-a>=.05 or a<.05) and coverage>=-.02))
        result[domain] = dict(safety=safety,improved=bool(good),clear_coverage_change=coverage,
                              accepted_outlier_rate_change=a-b if a is not None and b is not None else None)
    return result


@torch.inference_mode()
def main():
    # No D_cal manifest, frame or directory is opened until the replay and its source freeze are checked.
    freeze = io.read(FREEZE)
    diag = io.read(data.checked(DIAG,freeze['diag_sha256']))
    reg = io.read(data.checked(REG,diag['registration_sha256']))
    err.check(reg)
    data.checked(CRITERIA,reg['criteria_sha256'])
    baseline = io.read(data.checked(RUN/'replay_check_v3_1.json',BASELINE))
    passed = decision(diag['v32'],baseline['all'])
    if (not diag['passed'] or freeze['checkpoint_sha256']!=WEIGHT or reg['checkpoint_sha256']!=WEIGHT or
            freeze['source_sha256']!=reg['source_sha256'] or passed!=diag['decision'] or
            not all(d['safety'] and d['improved'] for d in passed.values())):
        raise PermissionError('no D_cal release for this candidate')
    err.bind('D_cal')
    model,support = load()
    DEST.mkdir(exist_ok=False)
    io.write(DEST/'registration.json',dict(amendment_sha256=err.SIGNED,freeze_sha256=data.sha(FREEZE),
             checkpoint_sha256=WEIGHT,scope='all 40 episodes; all/loaded; frozen inference only'))
    eps = data.split_manifest('D_cal')
    reader = Reader(io.cutter(eps[0]['folder'].parents[2]),support)
    rows = defaultdict(list)
    for ep in eps:
        for i,r in enumerate(ep['frames']):
            with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                for v,p in zip(data.VIEWS,('','hd_')):
                    pred,_ = infer(a,r,p,model,reader)
                    tcp,vis = scorer_visibility(a,p)
                    for stream,res in pred.items():
                        rows[v+'_'+stream].append(scored(res,tcp,vis,ep,i,r))
        print('frozen D_cal',ep['index'],flush=True)
    whole,loaded = {},{}
    for k,rs in rows.items():
        whole[k],loaded[k] = assess(rs),assess([r for r in rs if r['loaded']])
        io.write(DEST/(k+'.json'),dict(all=whole[k],loaded=loaded[k],frames=rs))
    io.write(DEST/'evaluation.json',dict(registration_sha256=data.sha(DEST/'registration.json'),
        all=whole,loaded=loaded,blocked_27_rejected_per_domain={k:
          (s['frames'],s['clear'],s['blocked'],s['blocked_rejected'])==(670,643,27,27) for k,s in whole.items()},
        release_holdout=False))


if __name__=='__main__':
    main()
