"""Frozen first-stroke diagnostics from only two crops, noisy depths and focal length."""
from hashlib import sha256
import json
import sys

import numpy as np

import phase4_primary_witness as witness


def measure(reader,scale,bundle,p,z,k):
    obs = scale.observation(reader.read_geometry(next(reader.decode(p)),z,k),None)
    cert = scale.issue(obs,bundle['head'],bundle['q_single'])
    return dict(status=cert['status'],reason=cert['reason'],interval=cert['interval'],mm=obs['mm'])


def pair(reader,model,scale,bundle,k,images,gain,far,observe,why):
    lut = np.rint(gain*np.arange(256)).astype(np.uint8)
    token = None
    rows = []
    for color,z in images:
        rgb = lut[color]
        depth = np.where(z<far,z,np.float32(0.))
        first = token is None
        token,p = reader.forward(model,[(token,rgb,depth,k)])
        row = witness.record(reader,p,depth,k,observe,why,first)
        capped = measure(reader,scale,bundle,p,depth,k)
        # Hold network output fixed. Restore measured returns only in the geometry check.
        original = measure(reader,scale,bundle,p,z,k)
        assert capped['mm']==row['geometry_mm'] and row['intact']==(capped['status']=='UNCUT')
        assert far!=.30 or original==capped
        rows.append(dict(row,capped=capped,original=original,
                         crop=sha256(rgb.tobytes()+depth.tobytes()).hexdigest()))
    return dict(setting=[gain,far],rows=rows)


def main():
    import torch
    import s2q2_optics_v1 as opt
    from s2q2_pipe_v1 import receive
    from s2q3_refdiag_tap_v1 import observe
    from s2q3_refdiag_worker_v1 import witness as why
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
    with torch.inference_mode():
        while (packet:=receive(sys.stdin.buffer)) is not None:
            focal,images = packet
            k = np.array([focal,focal,255.5,255.5],np.float32)
            result = [pair(reader,model,scale,bundle,k,images,g,z,observe,why)
                      for z in (.30,.20,.18,.15) for g in (.60,.43,.50,.70,.80,1.)]
            print(json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
