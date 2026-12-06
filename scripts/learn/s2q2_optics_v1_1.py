"""Q2.1 optical worker: current and prior REVIEW localized against the same uncut token."""
import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

import s2q2_optics_v1 as old
from s2o1_local_pipe_v1_5 import receive


def main():
    assert __debug__ and sys.flags.dont_write_bytecode
    old.assets.install_numeric_shims();sys.path.insert(0,str(old.assets.REPO/'scripts/vision'))
    old.install_audit(old.assets.BUNDLE,{'slit':old.MODEL})
    import s2u3b1_slit_reader_v5_1 as reader
    from s2u3b_slit_net_v5 import SlitLipTrackNetV5
    assert not any(any(t in n for t in ('sim_world','ground_truth','supervision','s2q1_','s2q2_run')) for n in sys.modules)
    reader.strict_slit_math();net=SlitLipTrackNetV5('hd')
    net.load_state_dict(torch.load(old.assets.checked(old.MODEL,old.PIN),map_location='cpu',weights_only=True)['model'],strict=True)
    net=net.requires_grad_(False).cuda().to(memory_format=torch.channels_last).eval()
    tap=[];net.up2.register_forward_hook(lambda _m,_i,o:tap.append(o))
    print(json.dumps({'ready':True}),flush=True)
    with torch.inference_mode():
        while True:
            data=receive(sys.stdin.buffer)
            if data is None:break
            focal,(uncut,before,now)=data
            assert abs(focal-640/np.tan(np.deg2rad(35)))<1e-6
            for im,z in (uncut,before,now):assert np.isfinite(z).all() and (z>=0).all()
            k=np.array([focal,focal,255.5,255.5],np.float32)
            start=time.perf_counter_ns()
            token=torch.from_numpy(old.assets.image_channels(*uncut))[None].cuda().contiguous(memory_format=torch.channels_last)
            def forward(model,items):
                assert len(items)==1 and items[0][0] is None
                return reader.forward(model,[(token,*items[0][1:])])
            wrapper=SimpleNamespace(forward=forward,decode=reader.decode,_aperture=reader._aperture)
            b,reason=old.describe(now,k,wrapper,net,tap);single_end=time.perf_counter_ns()
            x=b[0] if b is not None else None;v=None;reason2=reason
            if b is not None:
                a,missing=old.describe(before,k,wrapper,net,tap)
                if a is None:reason2='previous:'+missing
                else:v=old.paired(before,now,a,b)
            elapsed=time.perf_counter_ns()
            print(json.dumps(dict(features=[old.packed(x),old.packed(v)],reasons=[reason,reason2],
                compute_ms=[(single_end-start)/1e6,(elapsed-start)/1e6]),allow_nan=False,separators=(',',':')),flush=True)


if __name__=='__main__':main()
