"""Read frozen station support and visibility scores from the original two optical packets."""
import json
import sys

import numpy as np
import phase4_wide_landmarks as old


def record(reader,prediction,depth,k,observe,witness,first):
    decoded = next(reader.decode(prediction))
    xy,vis,_,off0,off,mask,fwd,bwd = decoded
    row = old.record(reader,decoded,depth,k,observe,witness,first)
    peaks = prediction['heat'][0].float().flatten(1).amax(1).cpu().numpy()
    logits = prediction['visibility'][0].float().cpu().numpy()
    assert peaks.shape==logits.shape==(15,) and np.isfinite([peaks,logits]).all()
    assert np.array_equal(vis,(peaks>0.)&(logits>0.))
    points = xy[3:].reshape(6,2,2)
    back = reader._sample(bwd,points)
    delta = reader._sample(fwd,points+back+(off-off0))+back
    cycle = np.linalg.norm(delta,axis=-1)
    assert np.array_equal((cycle<=1.5).all(1),row['cycle_ok'])
    z = depth[off[1]:off[1]+len(mask),off[0]:off[0]+len(mask)]
    aperture = z[mask==1]
    return dict(row,heat=peaks.tolist(),visibility=logits.tolist(),
                cycle=[[float(x) if np.isfinite(x) else None for x in pair] for pair in cycle],
                opening=int(aperture.size),far=int((aperture>.17).sum()),
                near=int(((aperture>0.)&(aperture<=.17)).sum()))


def main():
    import torch
    import s2q2_optics_v1 as opt
    from s2q2_pipe_v1 import receive
    from s2q3_refdiag_tap_v1 import observe
    from s2q3_refdiag_worker_v1 import witness
    assert __debug__ and sys.flags.dont_write_bytecode
    opt.assets.install_numeric_shims()
    sys.path.insert(0,str(opt.assets.REPO/'scripts/vision'))
    opt.install_audit(opt.assets.BUNDLE,dict(slit=opt.MODEL))
    import s2u3b1_slit_reader_v5_1 as reader
    from s2u3b_slit_net_v5 import SlitLipTrackNetV5
    reader.strict_slit_math()
    net = SlitLipTrackNetV5('hd')
    payload = torch.load(opt.assets.checked(opt.MODEL,opt.PIN),map_location='cpu',weights_only=True)
    assert payload['view']=='hd'
    net.load_state_dict(payload['model'],strict=True)
    net = net.requires_grad_(False).cuda().to(memory_format=torch.channels_last).eval()
    print(json.dumps(dict(ready=True)),flush=True)
    with torch.inference_mode():
        while (packet:=receive(sys.stdin.buffer)) is not None:
            focal,(ref,now) = packet
            k = np.array([focal,focal,255.5,255.5],np.float32)
            token,p = reader.forward(net,[(None,*ref,k)])
            before = record(reader,p,ref[1],k,observe,witness,True)
            _,q = reader.forward(net,[(token,*now,k)])
            after = record(reader,q,now[1],k,observe,witness,False)
            print(json.dumps([before,after],allow_nan=False),flush=True)


if __name__=='__main__':
    main()
