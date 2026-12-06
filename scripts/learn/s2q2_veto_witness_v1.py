"""Observe the existing aperture function's operands; never change its return value."""
import json
import sys

import numpy as np
import torch

import s2q2_optics_v1 as old
from s2q2_pipe_v1 import receive


def witness(reader,decoded,z,k):
    xy,vis,_,_,off,mask,_,_=decoded
    ox,oy=off;depth=z[oy:oy+128,ox:ox+128];local_k=k.copy();local_k[2:]-=off
    result={'banks':[]}
    aperture=reader._aperture;bank=reader.geometry.bank_level
    def coordinates(uv):return (uv+off).astype(int).tolist()
    def trace(frame,event,arg):
        if event=='call' and frame.f_code in (aperture.__code__,bank.__code__):return trace
        if event=='return':
            v=frame.f_locals
            if frame.f_code is bank.__code__ and arg is not None:
                result['banks'].append(dict(level=float(arg),xy=coordinates(v['loc'])))
            if frame.f_code is aperture.__code__ and 'ds' in v:
                result.update(local=coordinates(v['local']),levels=v['levels'],
                    veto=coordinates(v['local'][np.isfinite(v['ds'])&(v['ds']>0)&(v['ds']<=max(v['levels'])+.002)]))
        return trace
    assert sys.gettrace() is None
    try:
        sys.settrace(trace)
        _,reason=aperture((xy,vis),np.where(mask==5,6,mask),depth,local_k)
    finally:sys.settrace(None)
    result.update(reason=reason,tip=(xy[:2].mean(0)+off).tolist(),apex=(xy[2]+off).tolist())
    assert 'veto' in result and len(result['banks'])==2 and bool(result['veto'])==(reason=='flush_or_foreground_veto')
    return result


def main():
    assert __debug__ and sys.flags.dont_write_bytecode
    old.assets.install_numeric_shims();sys.path.insert(0,str(old.assets.REPO/'scripts/vision'))
    old.install_audit(old.assets.BUNDLE,{'slit':old.MODEL})
    import s2u3b1_slit_reader_v5_1 as reader
    from s2u3b_slit_net_v5 import SlitLipTrackNetV5
    reader.strict_slit_math()
    net=SlitLipTrackNetV5('hd')
    net.load_state_dict(torch.load(old.assets.checked(old.MODEL,old.PIN),map_location='cpu',weights_only=True)['model'],strict=True)
    net=net.requires_grad_(False).cuda().to(memory_format=torch.channels_last).eval()
    print(json.dumps({'ready':True}),flush=True)
    with torch.inference_mode():
        while True:
            data=receive(sys.stdin.buffer)
            if data is None:break
            f,(uncut,now)=data;assert abs(f-640/np.tan(np.deg2rad(35)))<1e-6
            k=np.array([f,f,255.5,255.5],np.float32)
            token=torch.from_numpy(old.assets.image_channels(*uncut))[None].cuda().contiguous(memory_format=torch.channels_last)
            _,out=reader.forward(net,[(token,*now,k)])
            print(json.dumps(witness(reader,next(reader.decode(out)),now[1],k),allow_nan=False,separators=(',',':')),flush=True)


if __name__=='__main__':main()
