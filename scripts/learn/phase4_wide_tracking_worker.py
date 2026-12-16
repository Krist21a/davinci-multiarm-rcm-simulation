"""Detached optical experiment. Change only the two tile origins of the frozen network in memory."""
import json
import sys
from unittest.mock import patch

import numpy as np
from phase4_wide_cross_worker import optics,MEASURE

REFS = ((.60,.30),(.63,.28),(.73,.27))
MODES = ('native','reference','current')


def select(value,mode):
    assert value.shape==(2,2)
    if mode=='reference':
        return value[[0,0]]
    if mode=='current':
        return value[[1,1]]
    raise ValueError('unknown anchoring')


def observed(call,net,mode,frame,s,token,args):
    saved = []
    def observe(method,decoded,depth,k):
        result,loc = call(method,decoded,depth,k)
        a,b = decoded[3],decoded[4]
        assert decoded[5].shape==(128,128)
        p = loc['pts']+loc['back']+(b-a)
        inside = ((p>=0.)&(p<=127.)).all(2)
        good = (loc['cycle']<=1.5)
        assert np.array_equal(inside,np.isfinite(loc['cycle']))
        saved.append(dict(origins=[a.tolist(),b.tolist()],outside=int((~inside).sum()),
                          consistent=int(good.sum())))
        return result,loc
    def read():
        k,reader,model,scale,bundle = args
        return optics.read(frame,s,token,k,reader,model,scale,observe,bundle)
    initial = net.origin
    if mode=='native':
        x,event = read()
    else:
        assert token is not None
        def anchored(logits,size):
            assert size==128
            return select(initial(logits,size),mode)
        with patch.object(net,'origin',anchored):
            x,event = read()
    assert net.origin is initial and len(saved)==1
    return x,dict(event=event,**saved[0])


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
    import s2u3b_slit_net_v5 as net
    with torch.inference_mode():
        while (packet:=receive(sys.stdin.buffer)) is not None:
            focal,(ref,now) = packet
            args = (np.array([focal,focal,255.5,255.5],np.float32),reader,model,scale,bundle)
            records = []
            for s in REFS:
                token,before = observed(observe,net,'native',ref,s,None,args)
                assert before['event']['status']=='UNCUT'
                after = [{m:observed(observe,net,m,now,x,token,args)[1] for m in MODES}
                         for x in MEASURE]
                records.append(dict(before=before,after=after))
            print(json.dumps(records,separators=(',',':'),allow_nan=False),flush=True)


if __name__=='__main__':
    main()
