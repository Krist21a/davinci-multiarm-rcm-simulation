"""Fit the cutter feature detector on verified D_train replay supervision, not on evaluation splits."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

import markerless_stage1_data as data
from cache_s1b_v2 import CAD_SHA, HERE, write
from replay_s1c_train_labels import OUT as REPLAY
from s1c_features_v1 import MIN_IOU, NAMES, ToolDetector, objective, pose_from_detection, supervision

RUN = data.ROOT.parent/'s1c_detector_v1'
EPOCHS = 6
BATCH = 4
SEED = 417


def prepare(episodes,replay,storage,cad):
    sets = {}
    for key,digest in replay['verified'].items():
        ep = episodes[int(key)]
        tag = f'ep{int(key):05d}'
        rec = json.loads(data.checked(REPLAY/(tag+'_verified.json'),digest).read_bytes())
        folder = storage/'_s1c_replay_v1'/tag
        with np.load(data.checked(folder/'shaft_mesh.npz',rec['mesh_sha256']),allow_pickle=False) as mesh:
            shaft = mesh['v']
        for view,prefix in zip(data.VIEWS,('','hd_'),strict=True):
            rows = []
            for old,extra in zip(ep['frames'][ep['reference']:],rec['frames'][ep['reference']:],strict=True):
                if extra['frame_sha256']!=old['sha256']:
                    raise ValueError('sidecar not bound to this exposure')
                with np.load(data.checked(ep['folder']/old['name'],old['sha256']),allow_pickle=False) as a, \
                     np.load(data.checked(folder/extra['name'],extra['sha256']),allow_pickle=False) as label:
                    rgb,z,k,_ = data.sensor_crop(a,old,view,'stream_rgbd')
                    xy,vis,mask = supervision(a,label,shaft,cad,prefix)
                    R,t = a[prefix+'cam_R'],a[prefix+'cam_t']
                    bad_fk = a['sensor_fk_tcp_M'].copy()
                    bad_fk[:3,:3] = R.T@bad_fk[:3,:3]
                    bad_fk[:3,3] = (bad_fk[:3,3]-t)@R
                    rows.append((rgb,z,k,xy,vis,mask,bad_fk,float(a['sensor_fk_jaw_rad'])))
            sets[int(key),view] = tuple(np.stack(v) for v in zip(*rows,strict=True))
    return sets


def sensors(rgb,z,stream,batch):
    color = torch.from_numpy(rgb[batch]).cuda().permute(0,3,1,2)/255
    depth = torch.from_numpy(z[batch]).cuda() if stream=='stream_rgbd' else torch.zeros_like(color[:,0])
    return torch.cat((color,4*depth[:,None]),1)


@torch.inference_mode()
def exercise(model,sets,cad):
    # Training-set interface check, not held-out accuracy or calibration.
    tally = {}
    for view in data.VIEWS:
        for stream in data.STREAMS:
            reasons = Counter()
            for (i,v),bundle in sets.items():
                if v!=view:
                    continue
                rgb,z,k,_,_,_,fk,jaw = bundle
                for j in (0,len(k)-1):
                    output = model(sensors(rgb,z,stream,[j]))
                    if stream=='stream_rgb_fk':
                        result = pose_from_detection(output,cad,k[j],.3,prior=(fk[j],jaw[j]))
                    else:
                        result = pose_from_detection(output,cad,k[j],.3,depth=z[j])
                    reasons[result['reason']] += 1
            tally[f'{view}_{stream}'] = dict(reasons)
    return tally


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',default='D_train')
    if p.parse_args().split!='D_train':
        p.error('detector training only supports D_train')
    episodes = data.split_manifest('D_train')
    storage = episodes[0]['folder'].parents[2]
    store = storage/'_s1c_detector_v1'
    replay = json.loads((REPLAY/'replay.json').read_bytes())
    spec = json.loads((REPLAY/'registration.json').read_bytes())
    if (not replay['ports_free'] or replay['registration_sha256']!=data.sha(REPLAY/'registration.json')
            or set(map(int,replay['verified']))!=set(spec['indices']) or len(spec['indices'])!=16):
        raise ValueError('missing verified paired replay')
    if RUN.exists() or store.exists():
        raise FileExistsError('preserving detector evidence')
    RUN.mkdir()
    store.mkdir()
    reg = RUN/'registration.json'
    write(reg,dict(split='D_train',indices=spec['indices'],scope='420179 D_train development fit only',
          replay_sha256=data.sha(REPLAY/'replay.json'),cad_sha256=CAD_SHA,features=NAMES,seed=SEED,batch=BATCH,
          epochs_per_domain=EPOCHS,optimizer='AdamW lr=.0003',silhouette_iou_min=MIN_IOU,
          depth_rms_max_m=.0005,original_depth_gate='complete 9x9 patch, central 3x3 strictly >3 mm nearer',
          source_sha256={n:data.sha(HERE/n) for n in ('train_s1c_features_v1.py','s1c_features_v1.py',
          '../vision/markerless_tool_pose.py','cache_s1b_v2.py','slit_lip_track_net_v2.py','markerless_stage1_data.py')}))
    with np.load(data.checked(storage/'s1_stage1_cad_v1.npz',CAD_SHA),allow_pickle=False) as archive:
        cad = {n[7:]:archive[n] for n in archive.files if n.startswith('420179_')}
    sets = prepare(episodes,replay,storage,cad)
    stats = {view:sum((a[4].sum(0) for (_,v),a in sets.items() if v==view)).tolist() for view in data.VIEWS}
    unsupported = {v:[n for n,c in zip(NAMES,counts) if c==0] for v,counts in stats.items()}
    write(RUN/'label_support.json',dict(features=NAMES,visible_counts=stats,unsupported=unsupported))
    if any(sum(c>0 for c in counts[3:])<4 for counts in stats.values()):
        raise ValueError('fewer than four CAD correspondences have positive examples')
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = ToolDetector().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0003)
    records = []
    for number in range(1,EPOCHS+1):
        queue = [(i,view,stream) for i,view in sets for stream in data.STREAMS]
        sums,counts = Counter(),Counter()
        for idx in rng.permutation(len(queue)):
            i,view,stream = queue[idx]
            rgb,z,k,points,visible,mask,_,_ = sets[i,view]
            domain = view+'_'+stream
            for ids in np.array_split(rng.permutation(len(k)),(len(k)+BATCH-1)//BATCH):
                x = sensors(rgb,z,stream,ids)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    output = model(x)
                loss = objective(output,*(torch.from_numpy(a[ids]).cuda() for a in (points,visible,mask)))
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite detector loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                sums[domain] += loss.item()*len(ids)
                counts[domain] += len(ids)
        records.append(dict(epoch=number,counts=dict(counts),train_losses={d:s/counts[d] for d,s in sums.items()}))
        print('S1-C',records[-1],flush=True)
    model.eval()
    pt = store/'detector.pt'
    with pt.open('xb') as f:
        torch.save(dict(registration_sha256=data.sha(reg),model=model.state_dict()),f)
    write(RUN/'fit.json',dict(checkpoint=pt.as_posix(),sha256=data.sha(pt),epochs=records,
          registration_sha256=data.sha(reg),unsupported=unsupported,
          training_interface_check=exercise(model,sets,cad),protocol_acceptance=False))


if __name__=='__main__':
    main()
