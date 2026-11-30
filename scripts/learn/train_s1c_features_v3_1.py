"""Six balanced passes over the fixed training cache, with the detector frozen before replay."""
from collections import Counter

import numpy as np
import torch

from markerless_tool_pose_v3_1 import DetectorV3_1
from raster_v3_1 import RUN, STORE
from s1c_features_v1 import objective
from s1c_support_v3_1 import require_oracle
import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import data, io
from train_slit_lip_tracker_v2 import channels


def main():
    err.bind('D_train')
    require_oracle()
    support = io.read(RUN/'label_support_v3_1.json')
    spec = io.read(data.checked(RUN/'support_registration.json',support['registration_sha256']))
    err.check(spec)
    if not support['passed'] or not 9<=len(support['features'])<=11:
        raise ValueError('insufficient CAD support')
    eps = data.split_manifest('D_train')
    receipts = io.read(data.checked(RUN/'cache_v3_1.json',support['cache_sha256']))['receipts']
    files = {}
    count = Counter()
    indices = {}
    for r in receipts:
        i,v = r['index'],r['view']
        if (not 0<=i<320 or v not in data.VIEWS or r['file']!=f'ep{i:05d}_{v}.npz' or (i,v) in files or
                r['frame_sha256']!=io.fingerprint(eps[i]['frames']) or not
                set(range(eps[i]['reference'],len(eps[i]['frames']))).issubset(r['include']) or
                indices.setdefault(i,r['include'])!=r['include']):
            raise ValueError('foreign or unbalanced cache')
        files[i,v] = data.checked(STORE/r['file'],r['sha256'])
        count[v] += len(r['include'])
    if len(files)!=640 or count['main']!=count['hd']:
        raise ValueError('incomplete cache')
    reg = RUN/'registration.json'
    io.write(reg,dict(amendment_sha256=err.SIGNED,epochs=6,seed=431,split='D_train',indices=list(range(320)),
        support_sha256=data.sha(RUN/'label_support_v3_1.json'),oracle_sha256=spec['oracle_sha256'],
        features=support['features'],pairs_per_epoch_per_domain=count['main'],batch=4,
        solver='7-DOF bounded soft_l1 TRF; jaw-only corrected CAD; unmodified v1.2 gates; no FK on stereo; '
        'monocular zero fourth channel with only corrupted FK MAP prior. No early stopping or D_cal updates.',
        preflight='All four domains must reject all 18 explicit negatives on exactly 271 verified D_train exposures '
        'before D_cal. Report all and loaded cohorts. Do not release D_val/H1.',
        source_sha256=io.sources('train_s1c_features_v3_1.py','eval_s1c_dcal_v3_1.py','markerless_tool_pose_v3_1.py',
          'raster_v3_1.py','raster_v3_1.cpp','s1c_support_v3_1.py','s1c_oracle_probe_v3_1.py',
          's1c_features_v1.py','markerless_tool_reader_v2.py','stage1_errata_v1_2.py','../vision/tcp_occlusion_gate_v1_2.py')))
    cols = [support['columns'].index(name) for name in support['features']]
    torch.manual_seed(431)
    torch.set_num_threads(2)
    gen = np.random.default_rng(431)
    model = DetectorV3_1(len(cols)).cuda().train()
    opt = torch.optim.AdamW(model.parameters(),lr=.0003)
    keys = list(files)
    history = []
    for epoch in range(1,7):
        counts,ls = Counter(),Counter()
        for idx in gen.permutation(len(keys)):
            i,v = keys[idx]
            with np.load(files[i,v],allow_pickle=False) as a:
                if a['frame_indices'].tolist()!=indices[i]:
                    raise ValueError('unpaired inputs')
                rgb,z,mask,xy,ok = [torch.from_numpy(x).cuda() for x in
                      (a['rgb'],a['z'],a['mask'],a['xy'][:,cols],a['ok'][:,cols])]
            for stream in gen.permutation(data.STREAMS):
                key = v+'_'+stream
                x = channels(rgb,z if stream=='stream_rgbd' else torch.zeros_like(z))
                for ids in np.array_split(gen.permutation(len(x)),(len(x)+3)//4):
                    batch = torch.as_tensor(ids,device='cuda')
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        out = model(x[batch])
                    loss = objective(out,xy[batch],ok[batch],mask[batch])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    counts[key] += len(ids)
                    ls[key] += loss.item()*len(ids)
        if len(counts)!=4 or set(counts.values())!={count['main']}:
            raise ValueError('incomplete epoch')
        rec = dict(epoch=epoch,counts=counts,loss={k:x/counts[k] for k,x in ls.items()})
        history.append(rec)
        io.write(RUN/f'epoch_{epoch:02d}.json',rec)
        print('full epoch:',rec,flush=True)
    path = STORE/'detector_v3_1.pt'
    with path.open('xb') as f:
        torch.save(dict(model=model.state_dict(),registration_sha256=data.sha(reg)),f)
    io.write(RUN/'fit.json',dict(epochs=history,checkpoint=path.as_posix(),sha256=data.sha(path),
                                 registration_sha256=data.sha(reg)))


if __name__=='__main__':
    main()
