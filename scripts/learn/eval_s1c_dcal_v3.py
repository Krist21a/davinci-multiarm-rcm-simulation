"""Truth and perturbed truth stay in the scorer. D_cal is inaccessible before the three replay gates."""
import argparse
from collections import defaultdict

import numpy as np
import torch

from eval_s1c_dcal_v2 import assess
from markerless_tool_pose_v3 import DetectorV3, estimate
from s1c_oracle_probe_v3 import probe, replay, scorer_visibility, summarize
from s1c_support_v3 import RUN
import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import data, io

DEST = io.ROOT/'s1c_eval_dcal_v3'


@torch.inference_mode()
def evaluate(split):
    err.bind(split)
    fit = io.read(RUN/'fit.json')
    reg = io.read(data.checked(RUN/'registration.json',fit['registration_sha256']))
    err.check(reg)
    support = io.read(data.checked(RUN/'label_support_v3.json',reg['support_sha256']))
    ck = torch.load(data.checked(fit['checkpoint'],fit['sha256']),weights_only=True,map_location='cpu')
    if not support['passed'] or len(fit['epochs'])!=6 or ck['registration_sha256']!=fit['registration_sha256']:
        raise ValueError('unbound detector')
    pre = split=='D_train'
    if pre:
        eps = replay()
    else:
        file = RUN/'replay_check.json'
        proof = io.read(file)
        if (not proof['passed'] or proof['checkpoint_sha256']!=fit['sha256'] or len(proof['domains'])!=4 or
                any(d['frames']!=271 or d['clear']!=253 or d['blocked_rejected']!=18 or d['blocked_false_accept']
                    for d in proof['domains'].values()) or
                not all(proof['probes'][v]['surface_preconditions'] for v in data.VIEWS)):
            raise ValueError('failed replay; D_cal inaccessible')
        DEST.mkdir(exist_ok=False)
        io.write(DEST/'registration.json',dict(split='D_cal',amendment_sha256=err.SIGNED,
                 preflight_sha256=data.sha(file),checkpoint_sha256=fit['sha256'],optimizer=None))
        eps = data.split_manifest('D_cal')
    model = DetectorV3(len(support['features'])).cuda().eval().requires_grad_(False)
    model.load_state_dict(ck['model'])
    cad = io.cutter(eps[0]['folder'].parents[2])
    records,checks = defaultdict(list),defaultdict(list)
    for ep in eps:
        for i,r in enumerate(ep['frames']):
            with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                for view,prefix in zip(data.VIEWS,('','hd_')):
                    intr = a[prefix+'intrinsics']
                    crop,k = data.native_crop(intr)
                    rgb,depth,_ = data.make_stream_rgbd(a[prefix+'rgb'],a[prefix+'depth'],intr,r['sigma_m'],r['rgbd_seed'])
                    result = {}
                    for s in data.STREAMS:
                        stereo = s=='stream_rgbd'
                        x = data.image_channels(rgb[crop],depth[crop] if stereo else None)
                        out = model(torch.from_numpy(x)[None].cuda())
                        if stereo:
                            predicted_mask = out[0][0].detach().cpu().numpy()>0
                            kwargs = dict(rgbd=(rgb,depth,intr))
                        else:
                            rc,tc = a[prefix+'cam_R'],a[prefix+'cam_t']
                            bad = a['sensor_fk_tcp_M'].copy()
                            bad[:3,:3],bad[:3,3] = rc.T@bad[:3,:3],(bad[:3,3]-tc)@rc
                            kwargs = dict(prior=(bad,float(a['sensor_fk_jaw_rad'])))
                        result[s] = estimate(out,cad,support,k,intr[3],**kwargs)
                    tcp,vis = scorer_visibility(a,prefix)
                    meta = dict(index=ep['index'],frame=r['name'],loaded=i>=ep['reference'],visibility=vis)
                    if pre:
                        checks[view].append(dict(meta,sigma_m=r['sigma_m'],
                             **probe(a,prefix,k,depth[crop],cad,predicted_mask)))
                    for s,out in result.items():
                        error = float(np.linalg.norm(out['tcp_m']-tcp)) if out['accepted'] else None
                        records[view+'_'+s].append(dict(meta,**out,error_m=error))
        print('scored',split,ep['index'],flush=True)
    domains = {key:assess(rs) for key,rs in records.items()}
    if pre:
        probes = {v:summarize(checks[v]) for v in data.VIEWS}
        passed = (len(domains)==4 and all(d['surface_preconditions'] for d in probes.values()) and
                  all(r['frames']==271 and r['clear']==253 and r['blocked_rejected']==18 and
                      not r['blocked_false_accept'] for r in domains.values()))
        io.write(RUN/'replay_check.json',dict(passed=passed,checkpoint_sha256=fit['sha256'],probes=probes,
                 domains=domains,probe_frames=checks,frames=records))
        if not passed:
            raise ValueError('Erratum B preflight did not qualify')
    else:
        loaded = {key:assess([r for r in rs if r['loaded']]) for key,rs in records.items()}
        for key,rs in records.items():
            io.write(DEST/(key+'.json'),dict(summary=domains[key],loaded=loaded[key],frames=rs))
        io.write(DEST/'evaluation.json',dict(registration_sha256=data.sha(DEST/'registration.json'),domains=domains,
                 loaded=loaded,g1_on_dcal=all(d['frames']==670 and d['blocked_rejected']==27 and
                 not d['blocked_false_accept'] for d in domains.values()),holdout_release=False))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--split',choices=('D_train','D_cal'),required=True)
    evaluate(p.parse_args().split)
