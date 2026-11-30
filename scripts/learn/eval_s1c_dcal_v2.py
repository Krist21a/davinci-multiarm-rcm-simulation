"""Read-only 420179 scorer. Truth labels are used only after both optical predictions return."""
import argparse
from collections import Counter, defaultdict

import numpy as np
import torch

import audit_keypoints
from markerless_tool_reader_v2 import DetectorV2, estimate
from s1c_support_v2 import RUN
import stage1_amendment_io as io
from stage1_amendment_io import data

OUT = io.ROOT/'s1c_eval_dcal_v2'
PREFLIGHT = RUN/'replay_check.json'


def assess(rows):
    clear = [r for r in rows if r['visibility']=='coarse_clear']
    blocked = [r for r in rows if r['visibility']=='depth_blocked']
    error = [r['error_m'] for r in clear if r['accepted']]
    def summarize(xs):
        return dict(n=len(xs),p50_m=float(np.median(xs)) if xs else None,
                    p90_m=float(np.percentile(xs,90)) if xs else None,
                    outlier_gt_2mm_count=sum(x>.002 for x in xs),
                    outlier_gt_2mm_rate=sum(x>.002 for x in xs)/len(xs) if xs else None)
    return dict(frames=len(rows),clear=len(clear),clear_accepted=len(error),clear_coverage=len(error)/len(clear) if clear else None,
                blocked=len(blocked),blocked_rejected=sum(not r['accepted'] for r in blocked),
                blocked_false_accept=sum(r['accepted'] for r in blocked),clear_tcp=summarize(error),
                all_accepted_tcp=summarize([r['error_m'] for r in rows if r['accepted']]),
                visibility_counts=dict(Counter(r['visibility'] for r in rows)),
                reasons=dict(Counter(r['reason'] for r in rows)))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split',choices=('D_train','D_cal'),required=True)
    split = p.parse_args().split
    io.bind(split)
    fit = io.read(RUN/'fit.json')
    reg = io.read(data.checked(RUN/'registration.json',fit['registration_sha256']))
    io.verify_sources(reg)
    support = io.read(data.checked(RUN/'label_support_v2.json',reg['support_sha256']))
    if not support['passed'] or len(fit['epochs'])!=6:
        raise ValueError('incomplete model')
    pre = split=='D_train'
    if not pre:
        proof = io.read(PREFLIGHT)
        if (not proof['passed'] or proof['checkpoint_sha256']!=fit['sha256'] or len(proof['domains'])!=4 or
           any(d['blocked_false_accept']!=0 or d['blocked_rejected']!=18 or d['clear']!=253 or d['frames']!=271
               for d in proof['domains'].values())):
            raise ValueError('D_train occlusion gate blocked; refusing D_cal')
        OUT.mkdir(exist_ok=False)
        io.write(OUT/'registration.json',dict(amendment_sha256=io.SIGNED,preflight_sha256=data.sha(PREFLIGHT),
              checkpoint_sha256=fit['sha256'],frames='Every D_cal exposure; separate loaded cohort.',
              split='D_cal',optimizer=None))
    eps = data.split_manifest(split)
    storage = eps[0]['folder'].parents[2]
    cad = io.cutter(storage)
    model = DetectorV2(len(support['features'])).cuda().eval().requires_grad_(False)
    state = torch.load(data.checked(fit['checkpoint'],fit['sha256']),map_location='cpu',weights_only=True)
    if state['registration_sha256']!=fit['registration_sha256']:
        raise ValueError('wrong checkpoint')
    model.load_state_dict(state['model'])
    selreg = io.read(data.checked(RUN/'selection_registration.json',support['registration_sha256']))
    if pre:
        eps = [eps[i] for i in selreg['indices']]
        replay = io.read(data.checked(io.ROOT/'s1c_replay_v1/replay.json',selreg['replay_sha256']))
    domains = defaultdict(list)
    for ep in eps:
        if pre:
            checked = io.read(data.checked(io.ROOT/f"s1c_replay_v1/ep{ep['index']:05d}_verified.json",
                                           replay['verified'][str(ep['index'])]))
            if [r['frame_sha256'] for r in checked['frames']]!=[r['sha256'] for r in ep['frames']]:
                raise ValueError('unpaired replay')
        for i,r in enumerate(ep['frames']):
            with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                for prefix,v in zip(('','hd_'),data.VIEWS):
                    native,intr = a[prefix+'rgb'],a[prefix+'intrinsics']
                    crop,k = data.native_crop(intr)
                    # Input adapter only. The estimators never receive the raw depth used by the scorer.
                    _,z,_ = data.make_stream_rgbd(native,a[prefix+'depth'],intr,r['sigma_m'],r['rgbd_seed'])
                    Rc,tc = a[prefix+'cam_R'],a[prefix+'cam_t']
                    noisy = a['sensor_fk_tcp_M'].copy()
                    noisy[:3,:3],noisy[:3,3] = Rc.T@noisy[:3,:3],(noisy[:3,3]-tc)@Rc
                    predicted = {}
                    for s in data.STREAMS:
                        stereo = s=='stream_rgbd'
                        x = data.image_channels(native[crop],z[crop] if stereo else None)
                        out = model(torch.from_numpy(x)[None].cuda())
                        kwargs = dict(rgbd=(native,z,intr)) if stereo else dict(prior=(noisy,float(a['sensor_fk_jaw_rad'])))
                        predicted[s] = estimate(out,cad,support['selected'],k,intr[3],**kwargs)
                    tcp = (a['label_tcp_M'][:3,3]-tc)@Rc
                    _,label = audit_keypoints.point_status(tcp,a[prefix+'depth'],intr)
                    for s,res in predicted.items():
                        err = float(np.linalg.norm(res['tcp_m']-tcp)) if res['accepted'] else None
                        domains[v+'_'+s].append(dict(res,index=ep['index'],frame=r['name'],loaded=i>=ep['reference'],
                                                    guide_band_m=ep['guide_band_m'],visibility=label,error_m=err))
        print('scored',split,ep['index'],flush=True)
    summary = {s:assess(rs) for s,rs in domains.items()}
    if pre:
        passed = all(d['frames']==271 and d['blocked_rejected']==18 and d['blocked_false_accept']==0 and d['clear']==253
                     for d in summary.values()) and len(summary)==4
        io.write(PREFLIGHT,dict(checkpoint_sha256=fit['sha256'],passed=passed,domains=summary))
        if not passed:
            raise ValueError('mandatory occlusion preflight failed')
    else:
        for s,rs in domains.items():
            io.write(OUT/(s+'.json'),dict(summary=summary[s],loaded=assess([r for r in rs if r['loaded']]),frames=rs))
        io.write(OUT/'evaluation.json',dict(registration_sha256=data.sha(OUT/'registration.json'),domains=summary,
                                            holdout_release=False))
    print(summary,flush=True)


if __name__=='__main__':
    main()
