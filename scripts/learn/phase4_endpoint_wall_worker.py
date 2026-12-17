"""Detached single-pair wall localization for archive images, including refused references."""
import json
import sys
from unittest.mock import patch

import numpy as np
import phase4_bank_frontier_worker as study


def main():
    from phase4_vertical_tie_worker import aligned
    import torch
    import s2q2_optics_v1 as opt
    from s2q2_pipe_v1 import receive
    from s2q3_refdiag_tap_v1 import observe
    assert __debug__ and sys.flags.dont_write_bytecode
    opt.assets.install_numeric_shims()
    sys.path.insert(0,str(opt.assets.REPO/'scripts/vision'))
    opt.install_audit(opt.assets.BUNDLE,dict(slit=opt.MODEL))
    import s2u3b1_slit_reader_v5_1 as reader
    import s2u3b1_scale as scale
    from s2u3b_slit_net_v5 import SlitLipTrackNetV5
    bundle = json.loads(opt.assets.checked(opt.assets.BUNDLE,opt.assets.BUNDLE_SHA256).read_bytes())
    assert bundle['q_single']==3.105427690933453
    reader.strict_slit_math()
    model = SlitLipTrackNetV5('hd')
    payload = torch.load(opt.assets.checked(opt.MODEL,opt.PIN),map_location='cpu',weights_only=True)
    assert payload['view']=='hd'
    model.load_state_dict(payload['model'],strict=True)
    model = model.requires_grad_(False).cuda().to(memory_format=torch.channels_last).eval()
    print(json.dumps(dict(ready=True)),flush=True)
    import s2u3b_slit_net_v5 as net
    grid,track = study.grid,study.track
    with (torch.inference_mode(),patch.object(track,'select',aligned),
          patch.object(track.optics,'response',grid.response)):
        while (packet:=receive(sys.stdin.buffer)) is not None:
            focal,(ref,now) = packet
            args = (np.array([focal,focal,255.5,255.5],np.float32),reader,model,scale,bundle)
            token,before = study.observed(observe,net,'native',ref,grid.stride.REFERENCE,None,args)
            # No commitment. Measure the second image even if a live run could never start.
            _,after = study.observed(observe,net,grid.PHASE,now,study.SETTING,token,args)
            print(json.dumps(dict(before=before,after=after),separators=(',',':'),allow_nan=False),flush=True)


if __name__=='__main__':
    main()
