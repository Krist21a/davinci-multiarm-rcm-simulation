"""Isolated frozen slit network, stdin pixels only. Never returns certificates or motion."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import s2c_optical_assets_v1 as assets
from s2c_online_perception_v1 import install_audit
from s2o1_local_pipe_v1_5 import receive
from s2o1_local_regions_v1_5 import measure


MODEL=Path('F:/davinci_m5_learn/markerless_stage2_models_v1/u3b/slit_v5_hd.pt')
PIN='e5c9667fca05f788a09df59a4006850818f973bf10ace7e9a103c410df32216a'


def main():
    assert __debug__ and sys.flags.dont_write_bytecode
    assets.install_numeric_shims()
    sys.path.insert(0,str(assets.REPO/'scripts/vision'))
    install_audit(assets.BUNDLE,{'slit':MODEL})
    import s2u3b1_slit_reader_v5_1 as reader
    from s2u3b_slit_net_v5 import SlitLipTrackNetV5
    assert not any(any(t in n for t in ('sim_world','s2o1_probe','s2o1_boundary','supervision','ground_truth')) for n in sys.modules)
    reader.strict_slit_math();payload=torch.load(assets.checked(MODEL,PIN),map_location='cpu',weights_only=True)
    assert payload['view']=='hd' and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    net=SlitLipTrackNetV5('hd');net.load_state_dict(payload['model'],strict=True)
    net=net.cuda().to(memory_format=torch.channels_last).eval()
    print(json.dumps({'ready':True}),flush=True)
    with torch.inference_mode():
        while True:
            packet=receive(sys.stdin.buffer)
            if packet is None:break
            focal,(uncut,before,now)=packet
            assert abs(focal-640/np.tan(np.deg2rad(35)))<1e-6
            k=np.array([focal,focal,255.5,255.5],dtype=np.float32)
            token=torch.from_numpy(assets.image_channels(*uncut))[None].cuda().contiguous(memory_format=torch.channels_last)
            def decode(img):
                _,out=reader.forward(net,[(token,*img,k)])
                return next(reader.decode(out))
            result=measure(before,now,decode(before),decode(now),k,reader._aperture,reader.geometry.optical.paired_banks)
            print(json.dumps(result,separators=(',',':'),allow_nan=False),flush=True)


if __name__=='__main__':main()
