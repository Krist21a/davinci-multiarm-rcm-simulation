"""Five-warmup isolated optical worker for the simulation-only S2-B/M6a v2 runner."""
import hashlib
import json
import math
import sys

import s2b_m6a_online_observer as frozen


def load_worker(epoch):
    import numpy as np
    import torch
    from s2u3a_outboard_net_v2 import OutboardTrackerV2
    reference,measure,decide=frozen.optical_bindings()
    digest=hashlib.sha256(frozen.CHECKPOINT.read_bytes()).hexdigest()
    if digest!=frozen.CHECKPOINT_SHA256:
        raise RuntimeError('pinned HD checkpoint sha256 mismatch')
    payload=torch.load(frozen.CHECKPOINT,map_location='cpu',weights_only=True)
    if payload.get('view')!='hd' or tuple(payload.get('rows',()))!=(4,5,6,7):
        raise RuntimeError('pinned HD checkpoint metadata mismatch')
    torch.set_num_threads(2)
    net=OutboardTrackerV2('hd')
    net.load_state_dict(payload['model'],strict=True)
    net=net.cuda().to(memory_format=torch.channels_last).eval()
    def infer(x,k,token):
        with torch.inference_mode():
            cur=torch.from_numpy(x)[None].cuda().contiguous(memory_format=torch.channels_last)
            kk=torch.from_numpy(k)[None].cuda()
            ref=cur if token is None else token
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=net(ref,cur,kk)
            end.record()
            end.synchronize()
            return out,start.elapsed_time(end),ref
    observer=frozen.Observer(infer,reference,measure,decide,epoch=epoch)
    return observer,torch


def prewarm(observer, torch):
    import numpy as np
    x=np.zeros((4,512,512),dtype=np.float32);f=640/math.tan(math.radians(35));k=np.array([f,f,255.5,255.5],dtype=np.float32)
    for _ in range(5):observer.infer(x,k,None)
    torch.cuda.synchronize()
    assert observer.reference is None and observer.token is None and not observer.reference_attempted and observer.last_tick==-1
    return 5


def serve(observer,name,warmups):
    import numpy as np
    from multiprocessing import shared_memory
    shm=shared_memory.SharedMemory(name=name)
    try:
        rgb=np.ndarray((frozen.NATIVE_H,frozen.NATIVE_W,3),dtype=np.uint8,buffer=shm.buf)
        z=np.ndarray((frozen.NATIVE_H,frozen.NATIVE_W),dtype=np.float32,buffer=shm.buf,offset=rgb.nbytes)
        print(json.dumps({'ready':True,'sha256':frozen.CHECKPOINT_SHA256,'epoch':observer.active_epoch,'synthetic_warmups':warmups},separators=(',',':')),flush=True)
        for line in sys.stdin:
            try:
                obj=json.loads(line)
            except Exception:
                print(json.dumps(frozen.schema_failure(),separators=(',',':')),flush=True)
                continue
            if not frozen.valid_request(obj):
                print(json.dumps(frozen.schema_failure(),separators=(',',':')),flush=True)
                continue
            if obj['op']=='ref':
                ans=observer.set_reference(rgb,z,obj['K'],obj['epoch'],obj['tick'])
            else:
                ans=observer.read(rgb,z,obj['K'],obj['epoch'],obj['tick'])
            print(json.dumps(ans,separators=(',',':')),flush=True)
    finally:
        shm.close()


def main(argv):
    if len(argv)!=3:
        return 2
    frozen.install_audit()
    observer,torch=load_worker(int(argv[2]))
    warmups=prewarm(observer,torch)
    serve(observer,argv[1],warmups)
    return 0


if __name__=='__main__':
    raise SystemExit(main(sys.argv))
