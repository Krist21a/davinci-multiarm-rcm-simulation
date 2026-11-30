"""Frozen detector replay and a separate preflight-gated D_cal scoring invocation."""
import argparse
from collections import defaultdict

import numpy as np
import torch

from eval_s1c_dcal_v2 import assess
from markerless_tool_pose_v3_1 import DetectorV3_1, Reader
from raster_v3_1 import RUN
from s1c_oracle_probe_v3 import replay, scorer_visibility
from s1c_support_v3_1 import require_oracle
import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import io, data

DEST = io.ROOT/'s1c_eval_dcal_v3_1'


@torch.inference_mode()
def evaluate(split):
    err.bind(split)
    require_oracle()
    fit = io.read(RUN/'fit.json')
    reg = io.read(data.checked(RUN/'registration.json',fit['registration_sha256']))
    err.check(reg)
    support = io.read(data.checked(RUN/'label_support_v3_1.json',reg['support_sha256']))
    weights = torch.load(data.checked(fit['checkpoint'],fit['sha256']),map_location='cpu',weights_only=True)
    if (not support['passed'] or len(fit['epochs'])!=6 or weights['registration_sha256']!=fit['registration_sha256']
          or any(set(e['counts'].values())!={reg['pairs_per_epoch_per_domain']} or len(e['counts'])!=4 for e in fit['epochs'])):
        raise ValueError('unqualified candidate')
    pre = split=='D_train'
    if pre:
        episodes = replay()
    else:
        path = RUN/'replay_check_v3_1.json'
        proof = io.read(path)
        if (not proof['passed'] or proof['checkpoint_sha256']!=fit['sha256'] or len(proof['all'])!=4 or
           any(r['frames']!=271 or r['clear']!=253 or r['blocked_rejected']!=18 or r['blocked_false_accept']!=0
               for r in proof['all'].values())):
            raise ValueError('D_cal remains locked for this candidate')
        DEST.mkdir(exist_ok=False)
        io.write(DEST/'registration.json',dict(amendment_sha256=err.SIGNED,checkpoint_sha256=fit['sha256'],
             replay_sha256=data.sha(path),fit_registration_sha256=fit['registration_sha256'],split=split,
             scope='All 40 episodes; score all frames and I0-to-end; freeze at D_cal without threshold search.'))
        episodes = data.split_manifest('D_cal')
    model = DetectorV3_1(len(support['features'])).cuda().eval().requires_grad_(False)
    model.load_state_dict(weights['model'])
    reader = Reader(io.cutter(episodes[0]['folder'].parents[2]),support)
    records = defaultdict(list)
    for ep in episodes:
        for i,r in enumerate(ep['frames']):
            with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                for view,p in zip(data.VIEWS,('','hd_')):
                    intr = a[p+'intrinsics']
                    crop,k = data.native_crop(intr)
                    rgb,depth,_ = data.make_stream_rgbd(a[p+'rgb'],a[p+'depth'],intr,r['sigma_m'],r['rgbd_seed'])
                    predictions = {}
                    for stream in data.STREAMS:
                        stereo = stream=='stream_rgbd'
                        x = data.image_channels(rgb[crop],depth[crop] if stereo else None)
                        out = model(torch.from_numpy(x)[None].cuda())
                        if stereo:
                            kwargs = dict(rgbd=(rgb,depth,intr))
                        else:
                            rc,tc = a[p+'cam_R'],a[p+'cam_t']
                            prior = a['sensor_fk_tcp_M'].copy()
                            prior[:3,:3],prior[:3,3] = rc.T@prior[:3,:3],(prior[:3,3]-tc)@rc
                            kwargs = dict(prior=(prior,float(a['sensor_fk_jaw_rad'])))
                        predictions[stream] = reader.estimate(out,k,intr[3],**kwargs)
                    tcp,status = scorer_visibility(a,p)
                    for stream,res in predictions.items():
                        error = float(np.linalg.norm(res['tcp_m']-tcp)) if res['accepted'] else None
                        records[view+'_'+stream].append(dict(res,index=ep['index'],frame=r['name'],loaded=i>=ep['reference'],
                                                             visibility=status,error_m=error))
        print('scored',split,ep['index'],flush=True)
    all_rows = {k:assess(rs) for k,rs in records.items()}
    loaded = {k:assess([r for r in rs if r['loaded']]) for k,rs in records.items()}
    expected = (271,253,18) if pre else (670,643,27)
    passed = len(all_rows)==4 and all((d['frames'],d['clear'],d['blocked_rejected'])==expected and
                                       not d['blocked_false_accept'] for d in all_rows.values())
    if pre:
        io.write(RUN/'replay_check_v3_1.json',dict(passed=passed,checkpoint_sha256=fit['sha256'],
                                                  all=all_rows,loaded=loaded,frames=records))
        if not passed:
            raise ValueError('mandatory detector occlusion preflight failed')
    else:
        for k,rs in records.items():
            io.write(DEST/(k+'.json'),dict(summary=all_rows[k],loaded=loaded[k],frames=rs))
        io.write(DEST/'evaluation.json',dict(registration_sha256=data.sha(DEST/'registration.json'),all=all_rows,
                                            loaded=loaded,g1_development=passed,holdout_release=False))
    print(split,all_rows,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--split',choices=('D_train','D_cal'),required=True)
    evaluate(p.parse_args().split)
