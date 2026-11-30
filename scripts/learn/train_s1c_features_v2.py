"""Train only the immutable, D_train-supported 420179 feature selection."""
import argparse
from collections import Counter

import numpy as np
import torch

from markerless_tool_reader_v2 import DetectorV2
from s1c_features_v1 import objective
from s1c_support_v2 import RUN
import stage1_amendment_io as io
from stage1_amendment_io import data
from train_s1c_features_v1 import sensors


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split',choices=('D_train',),default='D_train')
    io.bind(p.parse_args().split)
    support = io.read(RUN/'label_support_v2.json')
    selection = io.read(data.checked(RUN/'selection_registration.json',support['registration_sha256']))
    io.verify_sources(selection)
    if not support['passed'] or not 1<=len(support['selected'])<=2:
        raise ValueError('CAD feature support not qualified')
    eps = data.split_manifest('D_train')
    storage = eps[0]['folder'].parents[2]/'_s1c_detector_v2'
    reg = RUN/'registration.json'
    io.write(reg,dict(split='D_train',amendment_sha256=io.SIGNED,parent_sha256=io.PARENT,
          support_sha256=data.sha(RUN/'label_support_v2.json'),epochs=6,seed=418,lr=.0003,batch=4,
          features=support['features'],fit='bounded 9-DOF soft_l1 TRF, 7 tool pose/jaw and two wrist nuisance angles; '
          'shaft tangents at 12.6 mm from P, r=4.2 mm verified URDF. Full observed Jacobian rank required; no clean FK.',
          rgbd='PnP initialized by eroded jaw-mask median Z. TCP/tip patch on full native decoded sensor. '
          '>=10 overlap pixels, RMS<=0.5 mm, IoU>=0.50, all signed v1.1 vetoes.',
          eval='All frames, supported-positive and depth_blocked scorers after inference. '
          'Each domain must have 0/18 accepted depth_blocked in verified training replay before D_cal.',
          source_sha256=io.sources('train_s1c_features_v2.py','eval_s1c_dcal_v2.py','markerless_tool_reader_v2.py',
            '../vision/tcp_occlusion_gate_v1_1.py','s1c_support_v2.py','s1c_features_v1.py','train_s1c_features_v1.py',
            'stage1_amendment_io.py','markerless_stage1_data.py','render_twin_unprinted.py','audit_keypoints.py',
            '../task/visibility.py','slit_lip_track_net_v2.py','../../models/davinci_foot_docking.urdf')))
    cols = [support['columns'].index(n) for n in support['features']]
    bundles = {}
    for r in support['receipts']:
        i,v = r['index'],r['view']
        if i not in selection['indices'] or v not in data.VIEWS or r['file']!=f'ep{i:05d}_{v}.npz':
            raise ValueError('foreign detector training data')
        with np.load(data.checked(storage/r['file'],r['sha256']),allow_pickle=False) as a:
            bundles[i,v] = a['rgb'],a['z'],a['points'][:,cols],a['ok'][:,cols],a['mask']
    if len(bundles)!=2*len(selection['indices']):
        raise ValueError('incomplete camera set')
    torch.manual_seed(418)
    torch.set_num_threads(2)
    model = DetectorV2(len(cols)).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0003)
    gen = np.random.default_rng(418)
    plan = [(i,v,s) for i,v in bundles for s in data.STREAMS]
    history = []
    for epoch in range(1,7):
        counts,sums = Counter(),Counter()
        for j in gen.permutation(len(plan)):
            i,v,s = plan[j]
            rgb,z,pts,ok,mask = bundles[i,v]
            key = v+'_'+s
            for ids in np.array_split(gen.permutation(len(z)),(len(z)+3)//4):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred = model(sensors(rgb,z,s,ids))
                loss = objective(pred,*(torch.from_numpy(a[ids]).cuda() for a in (pts,ok,mask)))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                counts[key] += len(ids)
                sums[key] += loss.item()*len(ids)
        history.append(dict(epoch=epoch,counts=dict(counts),loss={k:sums[k]/n for k,n in counts.items()}))
        print('detector',history[-1],flush=True)
    ck = storage/'detector.pt'
    with ck.open('xb') as f:
        torch.save(dict(model=model.state_dict(),registration_sha256=data.sha(reg)),f)
    io.write(RUN/'fit.json',dict(epochs=history,checkpoint=ck.as_posix(),sha256=data.sha(ck),
                                 registration_sha256=data.sha(reg)))


if __name__=='__main__':
    main()
