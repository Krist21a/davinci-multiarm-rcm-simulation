"""Single-pair optical measurements with independent gain and depth cutoff, no motion or commits."""
from hashlib import sha256
import json
import sys

import numpy as np


REFERENCE = (.60,.30)
FACTORS = tuple((g,z) for g in (.60,.50,.43) for z in (.30,.20))
PROBES = ((.43,.20),(.50,.20))
RANGES = (180,190,195,200,205,210,215,220,230,240,260,280,300)
GRID = tuple((i/100,j/1000) for j in RANGES for i in range(38,79))
CONDITIONS = tuple(dict.fromkeys((REFERENCE,*GRID,*PROBES)))


def response(rgb,z,setting):
    gain,limit = setting
    assert rgb.shape==(512,512,3) and rgb.dtype==np.uint8 and z.shape==(512,512) and z.dtype==np.float32
    assert np.isfinite(z).all() and 0.<=z.min()<=z.max()<.30 and z.max()>0.
    table = np.rint(gain*np.arange(256)).astype(np.uint8).tobytes()
    return np.frombuffer(rgb.tobytes().translate(table),np.uint8).reshape(rgb.shape),np.where(z<limit,z,np.float32(0.))


def conditions(ref):
    return CONDITIONS if ref==REFERENCE else PROBES


def read(frame,setting,token,k,reader,model,scale,observe,bundle):
    rgb,depth = response(*frame,setting)
    new,p = reader.forward(model,[(token,rgb,depth,k)])
    decoded = next(reader.decode(p))
    geom,loc = observe(reader.read_geometry,decoded,depth,k)
    obs = scale.observation(geom,None)
    cert = scale.issue(obs,bundle['head'],bundle['q_single'])
    _,vis,_,_,_,mask,_,_ = decoded
    gates = (vis[3:].reshape(6,2).all(1),(loc['cycle']<=1.5).all(1),
             reader.geometry.optical.paired_banks(mask,loc['pts'],loc['r']),
             np.isfinite(loc['lifted']).all((1,2)))
    assert np.array_equal(loc['valid'],np.logical_and.reduce(gates))
    flags = [''.join('1' if b else '0' for b in bits) for bits in (*gates,loc['valid'])]
    return new,dict(setting=list(setting),digest=sha256(rgb.tobytes()+depth.tobytes()).hexdigest(),
                    status=cert['status'],reason=cert['reason'],mm=obs['mm'],interval=cert['interval'],flags=flags)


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
    with torch.inference_mode():
        while (packet:=receive(sys.stdin.buffer)) is not None:
            focal,(ref,now) = packet
            args = (np.array([focal,focal,255.5,255.5],np.float32),reader,model,scale,observe,bundle)
            records = []
            for setting in FACTORS:
                # A detached reference tensor contains only this one exposure. Every forward
                # below uses this exact tensor, never the result of a preceding measurement.
                token,before = read(ref,setting,None,*args)
                after = [read(now,x,token,*args)[1] for x in conditions(setting)]
                records.append(dict(before=before,after=after))
            print(json.dumps(records,allow_nan=False,separators=(',',':')),flush=True)


if __name__=='__main__':
    main()
