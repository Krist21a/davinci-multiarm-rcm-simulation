"""Read only first/current RGB and noisy depth in the isolated slit worker. No certificates."""
import json
from pathlib import Path
import sys

import numpy as np


def record(reader,decoded,depth,k,observe,witness,first):
    geometry,loc = observe(reader.read_geometry,decoded,depth,k,work=False,prior=None)
    xy,vis,_,_,off,mask,_,_ = decoded
    offset = off+np.array([384,224])
    coordinates = xy+offset
    visible = vis[3:].reshape(6,2).all(1)
    paired = reader.geometry.optical.paired_banks(mask,loc['pts'],loc['r'])
    track = (loc['cycle'] <= 1.5).all(1)
    valid = loc['valid']
    lifted = [v.tolist() if good else None for v,good in zip(loc['lifted'],valid,strict=True)]
    why = None
    if first:
        why = witness(loc)['stage']
    return dict(banks=coordinates[3:].reshape(6,2,2).tolist(),lips=coordinates[:2].tolist(),
                apex=coordinates[2].tolist(),visible=vis[:3].tolist(),seen=visible.tolist(),
                cycle_ok=track.tolist(),paired=paired.tolist(),valid=valid.tolist(),lifted=lifted,
                reason=geometry['reason'],intact=bool(geometry['uncut']),entry=why,
                geometry_mm=None if geometry['mm'] is None else float(geometry['mm']))


def worker():
    import torch
    import s2q2_optics_v1 as opt
    from s2q2_pipe_v1 import receive
    from s2q3_refdiag_tap_v1 import observe
    from s2q3_refdiag_worker_v1 import witness
    opt.assets.install_numeric_shims()
    sys.path.insert(0,str(opt.assets.REPO/'scripts/vision'))
    opt.install_audit(opt.assets.BUNDLE,dict(slit=opt.MODEL))
    import s2u3b1_slit_reader_v5_1 as reader
    from s2u3b_slit_net_v5 import SlitLipTrackNetV5
    reader.strict_slit_math()
    net = SlitLipTrackNetV5('hd')
    net.load_state_dict(torch.load(opt.assets.checked(opt.MODEL,opt.PIN),map_location='cpu',
                                  weights_only=True)['model'])
    net = net.requires_grad_(False).cuda().to(memory_format=torch.channels_last).eval()
    print(json.dumps(dict(ready=True)),flush=True)
    with torch.inference_mode():
        while (msg:=receive(sys.stdin.buffer)) is not None:
            focal,(ref,now) = msg
            k = np.array([focal,focal,255.5,255.5],np.float32)
            token,p = reader.forward(net,[(None,*ref,k)])
            before = record(reader,next(reader.decode(p)),ref[1],k,observe,witness,True)
            # Observational pixel locations only. The worker cannot issue or commit a reference.
            _,q = reader.forward(net,[(token,*now,k)])
            after = record(reader,next(reader.decode(q)),now[1],k,observe,witness,False)
            print(json.dumps([before,after],allow_nan=False),flush=True)


if __name__ == '__main__':
    worker()
