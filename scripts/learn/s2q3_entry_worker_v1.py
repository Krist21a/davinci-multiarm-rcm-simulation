"""Report the existing first-station predicates, not an alternative optical read."""
import json
import sys

import numpy as np
import torch

import s2q2_optics_v1 as opt
from s2q2_pipe_v1 import receive


def inspect(reader,planes,decoded,z,k):
    banks={};out=[]
    def trace(frame,event,arg):
        if frame.f_code is reader.read_geometry.__code__:
            if event=='return':out.append(dict(frame.f_locals))
            return trace
        if frame.f_code is not planes._station_depth.__code__:return None
        parent=frame.f_back
        if parent.f_code is not planes.planes_with_quality.__code__ or parent.f_locals['i']!=0:return None
        if event=='return':
            l=frame.f_locals;b=int(parent.f_locals['bank'])
            assert b not in banks
            n=len(l['d']);keep=l.get('keep');near=l.get('near')
            stage=('passed' if arg is not None else 'insufficient_pixels' if n<5 else 'first_fit' if keep is None
                else 'second_fit' if l.get('fit') is None else 'fit_quality')
            banks[b]=dict(n=n,near=None if near is None else int(near.sum()),
                keep=None if keep is None else int(keep.sum()),stage=stage)
        return trace
    assert sys.gettrace() is None
    try:
        sys.settrace(trace);g=reader.read_geometry(decoded,z,k,work=False,prior=None)
    finally:sys.settrace(None)
    l,=out;xy,vis,_h,_off0,off,mask,_fwd,_bwd=decoded;p=l['pts'][0]
    seen=vis[3:5];cycle=l['cycle'][0];r=l['r']
    near=[bool(reader.geometry.optical.old.near_mask(mask==bank+2,point,r)) for bank,point in enumerate(p)]
    entered=bool(seen.all() and (cycle<=1.5).all() and all(near))
    assert set(banks)==({0,1} if entered else set())
    assert bool(l['valid'][0])==(entered and all(x['stage']=='passed' for x in banks.values()))
    return dict(uncut=bool(g['uncut']),reason=g['reason'],valid0=bool(l['valid'][0]),
        seen=seen.tolist(),cycle=cycle.tolist(),near=near,plane=[banks.get(b) for b in (0,1)],
        xy_hd=(p+off+[384,224]).tolist())


def main():
    opt.assets.install_numeric_shims();sys.path.insert(0,str(opt.assets.REPO/'scripts/vision'))
    opt.install_audit(opt.assets.BUNDLE,{'slit':opt.MODEL})
    import s2u3b1_planes as planes
    import s2u3b1_slit_reader_v5_1 as r
    from s2u3b_slit_net_v5 import SlitLipTrackNetV5
    r.strict_slit_math();net=SlitLipTrackNetV5('hd')
    net.load_state_dict(torch.load(opt.assets.checked(opt.MODEL,opt.PIN),map_location='cpu',weights_only=True)['model'])
    net=net.requires_grad_(False).cuda().to(memory_format=torch.channels_last).eval()
    print(json.dumps(dict(ready=True)),flush=True)
    with torch.inference_mode():
        while (packet:=receive(sys.stdin.buffer)) is not None:
            f,(ref,duplicate)=packet;assert all(np.array_equal(a,b) for a,b in zip(ref,duplicate,strict=True))
            k=np.array([f,f,255.5,255.5],np.float32)
            _,p=r.forward(net,[(None,*ref,k)])
            print(json.dumps(inspect(r,planes,next(r.decode(p)),ref[1],k),allow_nan=False),flush=True)


if __name__=='__main__':main()
