"""Image-only diagnosis of the original wide network. No history, control or case metadata."""
import json
import sys
from time import perf_counter_ns

import numpy as np

import phase4_primary_witness as witness


def readout(reader,model,scale,bundle,k,token,image,adapt,observe,why,input_depth):
    start = perf_counter_ns()
    rgb,z = image
    measured = input_depth(z) if adapt else z
    first = token is None
    token,p = reader.forward(model,[(token,rgb,measured,k)])
    # Foreground, depth support, aperture and measurement all see EVERY original return.
    row = witness.record(reader,p,z,k,observe,why,first)
    decoded = next(reader.decode(p))
    geometry = reader.read_geometry(decoded,z,k)
    obs = scale.observation(geometry,None)
    cert = scale.issue(obs,bundle['head'],bundle['q_single'])
    assert row['geometry_mm']==obs['mm'] and row['intact']==(cert['status']=='UNCUT')
    _,_,_,_,off,mask,_,_ = decoded
    x,y = off
    tile = np.s_[y:y+len(mask),x:x+len(mask)]
    hole = mask==1
    bank = (mask==2)|(mask==3)
    depth = z[tile]
    color = rgb[tile]
    assert int(hole.sum())==row['opening']
    pixels = dict(aperture=row['opening'],far=row['far'],near=row['near'],
                  missing=int((depth[hole]==0.).sum()),input_missing=int((measured[tile][hole]==0.).sum()),
                  bank=int(bank.sum()),bank_missing=int((depth[bank]==0.).sum()),
                  bank_rgb=np.median(color[bank],axis=0).tolist() if bank.any() else None,
                  tile_missing=float(np.mean(depth==0.)),input_tile_missing=float(np.mean(measured[tile]==0.)))
    return token,dict(status=cert['status'],reason=cert['reason'],mm=obs['mm'],interval=cert['interval'],
                      heat=row['heat'][:3],visible=row['visible'],valid=row['valid'],pixels=pixels,
                      ms=(perf_counter_ns()-start)*1.e-6)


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
    from phase4_wide_edges import input_depth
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
            result = {}
            for mode in ('native','edge'):
                rows = result[mode] = []
                token = None
                for image in images:
                    token,row = readout(reader,model,scale,bundle,k,token,image,mode=='edge',observe,why,input_depth)
                    rows.append(row)
            print(json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
