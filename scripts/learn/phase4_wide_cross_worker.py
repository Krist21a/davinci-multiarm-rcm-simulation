"""Isolated development sweep. The only common inputs are focal, RGB and noisy depth."""
import json
import sys

import numpy as np
import phase4_wide_reference_worker as optics

RANGES = (180,190,195,200,205,210,215,220,225,230,235,240,245,250,260,270,280,290,300)
REFS = tuple((i/100,j/1000) for j in RANGES for i in range(38,85))
MEASURE = tuple(dict.fromkeys([(i/100,j/1000) for j in (200,205) for i in range(38,56)]
                 +[(i/100,j/1000) for j in (180,190,195,210,215,220,240,300)
                   for i in (40,43,45,48,50,51,52,55,60)]))


def shared(history):
    if len(history)!=4 or any(len(r)!=len(REFS) for r in history):
        raise ValueError('incomplete reference evidence')
    return [s for i,s in enumerate(REFS) if all(r[i]['status']=='UNCUT' for r in history)]


def main():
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
    history = []
    with torch.inference_mode():
        while (packet:=receive(sys.stdin.buffer)) is not None:
            focal,(ref,now) = packet
            args = (np.array([focal,focal,255.5,255.5],np.float32),reader,model,scale,observe,bundle)
            if len(history)<4:
                rows = [optics.read(ref,s,None,*args)[1] for s in REFS]
                history.append(rows)
            else:
                rows = []
                for s in shared(history):
                    token,before = optics.read(ref,s,None,*args)
                    assert before['status']=='UNCUT'
                    after = [optics.read(now,x,token,*args)[1] for x in MEASURE]
                    rows.append(dict(before=before,after=after))
            print(json.dumps(rows,separators=(',',':'),allow_nan=False),flush=True)


if __name__=='__main__':
    main()
