"""Trace the published wide reader's reference rays from one sealed noisy input."""
import json
import sys
import numpy as np


def record(reader,decoded,depth,k,observe,witness):
    geom,loc = observe(reader.read_geometry,decoded,depth,k,work=False,prior=None)
    observed = witness(loc)
    info = dict(reason=geom['reason'],accepted=bool(geom['uncut']),offset=list(map(int,loc['off'])),
                path=[],witness=observed['stage'])
    if not geom['uncut'] and observed['stage']!='centerline':
        return info
    assert loc['valid'][:3].all() and all(loc['memo'][i,i+1] for i in (0,1))
    uv,centres,K = loc['uv'],loc['centres'],loc['K']
    for i in (0,1):
        length = np.linalg.norm(uv[i+1]-uv[i])
        f = np.linspace(0,1,1+max(2,int(np.ceil(length))))[:,None]
        q = centres[i]*(1-f)+centres[i+1]*f
        image = K[2:]-K[:2]*q[:,:2]/q[:,2,None]
        pixel = np.rint(image).astype(int)
        for j,((x,y),point) in enumerate(zip(pixel,image,strict=True)):
            label = int(loc['mask'][y,x])
            measured,expected = float(loc['depth'][y,x]),float(q[j,2])
            allowed = label in (0,2,3) and abs(measured-expected)<=.002
            info['path'].append(dict(segment=i,step=j,xy=point.tolist(),pixel=[int(x),int(y)],
                                     length=float(length),label=label,measured=measured,
                                     expected=expected,allowed=allowed))
    assert all(r['allowed'] for r in info['path'])==info['accepted']
    return info


def main():
    import torch
    import s2q2_optics_v1 as optics
    from s2q2_pipe_v1 import receive
    from s2q3_refdiag_tap_v1 import observe
    from s2q3_refdiag_worker_v1 import witness
    optics.assets.install_numeric_shims()
    sys.path.insert(0,str(optics.assets.REPO/'scripts/vision'))
    optics.install_audit(optics.assets.BUNDLE,dict(slit=optics.MODEL))
    import s2u3b1_slit_reader_v5_1 as reader
    from s2u3b_slit_net_v5 import SlitLipTrackNetV5
    reader.strict_slit_math()
    net = SlitLipTrackNetV5('hd')
    net.load_state_dict(torch.load(optics.assets.checked(optics.MODEL,optics.PIN),map_location='cpu',
                                   weights_only=True)['model'])
    net = net.requires_grad_(False).cuda().to(memory_format=torch.channels_last).eval()
    print(json.dumps(dict(ready=True)),flush=True)
    with torch.inference_mode():
        while (msg:=receive(sys.stdin.buffer)) is not None:
            focal,images = msg
            k = np.array([focal,focal,255.5,255.5],np.float32)
            results = []
            for rgb,z in images:
                _,p = reader.forward(net,[(None,rgb,z,k)])
                results.append(record(reader,next(reader.decode(p)),z,k,observe,witness))
            print(json.dumps(results,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
