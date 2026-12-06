"""Reference-only intervention on the frozen Q2 localizer. No labels or scores."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import torch

import s2q2_optics_v1 as old
from s2o1_local_pipe_v1_5 import receive


def read_with(net,reader,ref,img,k,tap):
    token=(None if ref is None else
           torch.from_numpy(old.assets.image_channels(*ref))[None].cuda().contiguous(memory_format=torch.channels_last))
    def forward(model,items):
        assert len(items)==1 and items[0][0] is None
        return reader.forward(model,[(token,*items[0][1:])])
    wrapped=SimpleNamespace(forward=forward,decode=reader.decode,_aperture=reader._aperture)
    return old.describe(img,k,wrapped,net,tap)


def main():
    assert __debug__ and sys.flags.dont_write_bytecode
    old.assets.install_numeric_shims();sys.path.insert(0,str(old.assets.REPO/'scripts/vision'))
    old.install_audit(old.assets.BUNDLE,{'slit':old.MODEL})
    import s2u3b1_slit_reader_v5_1 as reader
    from s2u3b_slit_net_v5 import SlitLipTrackNetV5
    assert not any(any(t in n for t in ('sim_world','supervision','ground_truth','s2q1_','s2q2_run')) for n in sys.modules)
    reader.strict_slit_math();net=SlitLipTrackNetV5('hd')
    net.load_state_dict(torch.load(old.assets.checked(old.MODEL,old.PIN),map_location='cpu',weights_only=True)['model'],strict=True)
    net=net.requires_grad_(False).cuda().to(memory_format=torch.channels_last).eval()
    tap=[];net.up2.register_forward_hook(lambda _m,_i,o:tap.append(o))
    print(json.dumps({'ready':True}),flush=True)
    with torch.inference_mode():
        while True:
            data=receive(sys.stdin.buffer)
            if data is None:break
            f,(uncut,prev,now)=data;assert abs(f-640/np.tan(np.deg2rad(35)))<1e-6
            k=np.array([f,f,255.5,255.5],np.float32);result={}
            for key,ref,img in (('self_current',None,now),('previous_current',prev,now),('uncut_current',uncut,now),
                                ('current_previous',now,prev),('uncut_previous',uncut,prev)):
                value,reason=read_with(net,reader,ref,img,k,tap)
                result[key]=reason;assert (value is None)==(reason is not None)
            print(json.dumps(result),flush=True)


if __name__=='__main__':main()
