"""Six complete epochs on each D_train camera/stream; requires independently sealed support."""
from collections import Counter

import numpy as np
import torch

from markerless_tool_pose_v3 import DetectorV3
from s1c_features_v1 import objective
from s1c_oracle_probe_v3 import RULE
from s1c_support_v3 import RUN
import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import data, io
from train_slit_lip_tracker_v2 import channels


def main():
    err.bind('D_train')
    support = io.read(RUN/'label_support_v3.json')
    reg0 = io.read(data.checked(RUN/'selection_registration.json',support['registration_sha256']))
    err.check(reg0)
    if not support['passed'] or not 3<=len(support['yaw_vertices'])<=4:
        raise ValueError('insufficient distinct supported yaw features; training prohibited')
    eps = data.split_manifest('D_train')
    storage = eps[0]['folder'].parents[2]/'_s1c_detector_v3'
    receipts = io.read(data.checked(RUN/'cache.json',support['cache_sha256']))['receipts']
    files = {}
    for r in receipts:
        i,v = r['index'],r['view']
        if (not 0<=i<320 or v not in data.VIEWS or r['file']!=f'ep{i:05d}_{v}.npz' or (i,v) in files or
                r['frame_sha256']!=io.fingerprint(eps[i]['frames']) or r['frames']!=len(eps[i]['frames'])):
            raise ValueError('foreign or incomplete training episode')
        files[i,v] = data.checked(storage/r['file'],r['sha256'])
    if len(files)!=640:
        raise ValueError('incomplete training data')
    reg = RUN/'registration.json'
    io.write(reg,dict(amendment_sha256=err.SIGNED,split='D_train',seed=419,epochs=6,
             support_sha256=data.sha(RUN/'label_support_v3.json'),indices=list(range(320)),features=support['features'],
             optimizer='AdamW .0003, weight decay .01, clip=1',batch=4,
             stream_rgb_fk='RGB + zero channel; only corrupted FK used in MAP solver, never rendered from truth',
             stream_rgbd='RGB + 4*decoded depth; no FK. Reprojection plus per-overlap rendered z minus measured z in mm.',
             preconditions=RULE,release='Predicted-mask replay must pass both surface probes and zero accepted blocked '
             'in all four domains before D_cal. Report D_cal once, no fitting, no automatic holdout release.',
             source_sha256=io.sources('train_s1c_features_v3.py','eval_s1c_dcal_v3.py','s1c_oracle_probe_v3.py',
                    'markerless_tool_pose_v3.py','../vision/tcp_occlusion_gate_v1_2.py','s1c_support_v3.py',
                    'stage1_errata_v1_2.py','s1c_features_v1.py','markerless_tool_reader_v2.py','s1c_support_v2.py')))
    columns = [support['columns'].index(k) for k in support['features']]
    torch.manual_seed(419)
    torch.set_num_threads(2)
    gen = np.random.default_rng(419)
    model = DetectorV3(len(columns)).cuda().train()
    opt = torch.optim.AdamW(model.parameters(),lr=.0003)
    keys = list(files)
    expected = sum(len(ep['frames']) for ep in eps)
    history = []
    for epoch in range(1,7):
        counts,ls = Counter(),Counter()
        for j in gen.permutation(len(keys)):
            i,v = keys[j]
            with np.load(files[i,v],allow_pickle=False) as a:
                rgb,z,mask,xy,ok = [torch.from_numpy(x).cuda() for x in
                      (a['rgb'],a['z'],a['mask'],a['xy'][:,columns],a['ok'][:,columns])]
            for s in gen.permutation(data.STREAMS):
                x = channels(rgb,z if s=='stream_rgbd' else torch.zeros_like(z))
                key = v+'_'+s
                for ids in np.array_split(gen.permutation(len(z)),(len(z)+3)//4):
                    b = torch.as_tensor(ids,device='cuda')
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        out = model(x[b])
                    loss = objective(out,xy[b],ok[b],mask[b])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    counts[key] += len(b)
                    ls[key] += loss.item()*len(b)
        if len(counts)!=4 or set(counts.values())!={expected}:
            raise ValueError('incomplete full epoch')
        rec = dict(epoch=epoch,counts=counts,loss={k:ls[k]/n for k,n in counts.items()})
        history.append(rec)
        io.write(RUN/f'epoch_{epoch:02d}.json',rec)
        print(rec,flush=True)
    path = storage/'detector_v3.pt'
    with path.open('xb') as f:
        torch.save(dict(model=model.state_dict(),registration_sha256=data.sha(reg)),f)
    io.write(RUN/'fit.json',dict(checkpoint=path.as_posix(),sha256=data.sha(path),epochs=history,
                                 registration_sha256=data.sha(reg)))


if __name__=='__main__':
    main()
